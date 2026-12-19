"""Reuse unchanged SSD Target inputs across verification rounds."""

from __future__ import annotations

import copy
import logging
from collections import Counter
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax._src.lib import xla_client as _xc
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P

from sgl_jax.srt.layers.attention.flashattention_backend import FlashAttention
from sgl_jax.srt.layers.attention.native_backend import NativeAttention
from sgl_jax.srt.model_executor.forward_batch_info import ForwardMode
from sgl_jax.srt.speculative import standalone_timing as timing
from sgl_jax.srt.speculative.draft_extend_fused import (
    _make_forward_batch,
    _prepare_device_array,
    _prepare_logits_metadata,
)
from sgl_jax.srt.utils.common_utils import pad_to_bucket

logger = logging.getLogger(__name__)


def _get_or_pack_static_weights(worker, *, min_leaves: int = 64, min_group: int = 4):
    """Stack identical-shape per-layer weights into 1 array per weight type.

    Reduces PJRT execute_sharded buffer count by ~10x (e.g. Qwen3-32B: 707 -> 14
    weight arrays; Qwen3-0.6B: 311 -> 14), cutting per-step Host dispatch from
    ~1.2 ms down to ~0.2 ms with zero extra runtime compute (XLA constant slices).
    Cached once on ``worker.model_runner`` and shared across Target/Overlap steps.
    """
    runner = worker.model_runner
    cached = getattr(runner, "_ssd_packed_static_weights", None)
    if cached is not None:
        return cached
    leaves = tuple(runner.model_state_leaves)
    if len(leaves) < min_leaves:
        res = (leaves, None)
        runner._ssd_packed_static_weights = res
        return res
    try:
        groups: dict[tuple, list[int]] = {}
        for idx, leaf in enumerate(leaves):
            if (
                isinstance(leaf, _xc.ArrayImpl)
                and isinstance(leaf.sharding, NamedSharding)
                and leaf.ndim >= 1
                and not leaf.sharding.mesh.empty
            ):
                key = (leaf.shape, leaf.dtype, leaf.sharding)
                groups.setdefault(key, []).append(idx)
        packed_list: list = []
        unpack_plan: list[tuple[int, int | None] | None] = [None] * len(leaves)
        stacked_count = 0
        for (_shape, _dtype, sharding), idxs in groups.items():
            if len(idxs) >= min_group:
                mesh = sharding.mesh
                out_sharding = NamedSharding(mesh, P(None, *sharding.spec))
                with jax.set_mesh(mesh):
                    stacked = jax.jit(
                        lambda arrs: jnp.stack(arrs, axis=0), out_shardings=out_sharding
                    )([leaves[i] for i in idxs])
                p_idx = len(packed_list)
                packed_list.append(stacked)
                for s_idx, orig_idx in enumerate(idxs):
                    unpack_plan[orig_idx] = (p_idx, s_idx)
                stacked_count += len(idxs)
        if stacked_count == 0:
            res = (leaves, None)
            runner._ssd_packed_static_weights = res
            return res
        for idx, leaf in enumerate(leaves):
            if unpack_plan[idx] is None:
                p_idx = len(packed_list)
                packed_list.append(leaf)
                unpack_plan[idx] = (p_idx, None)
        packed_tuple = tuple(packed_list)
        plan_tuple = tuple(unpack_plan)
        logger.info(
            "SSD static weight stacking: %d leaves -> %d packed arrays (%d stacked)",
            len(leaves),
            len(packed_tuple),
            stacked_count,
        )
        res = (packed_tuple, plan_tuple)
        runner._ssd_packed_static_weights = res
        return res
    except Exception as exc:
        logger.warning("SSD static weight stacking skipped (fallback to unstacked): %s", exc)
        res = (leaves, None)
        runner._ssd_packed_static_weights = res
        return res


class _AotStep:
    """Dispatch a standalone step via AotDispatcher to avoid per-arg pjit overhead."""

    def __init__(
        self,
        jit_fn,
        worker,
        name: str,
        *,
        compiler_options_fn=None,
        model_leaves=None,
    ):
        from sgl_jax.srt.model_executor.aot_dispatch import AotDispatcher

        runner = worker.model_runner
        leaves = tuple(runner.model_state_leaves) if model_leaves is None else tuple(model_leaves)
        self._jit_fn = jit_fn
        self.dispatcher = AotDispatcher(
            jit_fn,
            stable_call_args=(runner._model_def, runner._model_state_def, leaves),
            stable_flat_args=(runner._model_def, leaves),
            name=name,
            compiler_options_fn=compiler_options_fn,
            always_enable=True,
        )

    def _cache_size(self) -> int:
        return self.dispatcher._cache_size()

    def __call__(self, model_def, model_state_def, model_leaves, *dynamic):
        return self.dispatcher(*dynamic)


class VerifyMetadataCache:
    """Keep one immutable Host snapshot and device array per metadata field.

    Compare values, not mutable batch identity: accepted lengths, page contents,
    row order and request-slot reuse can all change without changing shapes.
    Forward, attention and logits metadata share the same length arrays.
    """

    def __init__(self):
        self.arrays = {}
        self.templates = {}
        self.stats = Counter()
        self._data_shardings = {}
        self._arange_cache = {}
        self._fast_put_meta = {}

    def _data_sharding(self, mesh):
        sharding = self._data_shardings.get(mesh)
        if sharding is None:
            sharding = self._data_shardings[mesh] = NamedSharding(mesh, P("data"))
        return sharding

    def upload(self, value, sharding, name=None, *, owned=False, skip_dedup=False):
        if value is None:
            return None
        if name is None or isinstance(value, jax.Array):
            return _prepare_device_array(value, sharding, name)
        if name in ("attention.seq_lens", "logits.extend_seq_lens"):
            name = "forward." + name.split(".", 1)[1]
        host = value if owned else np.asarray(value)
        if not skip_dedup:
            previous = self.arrays.get(name)
            if previous is not None:
                snapshot, old_sharding, device = previous
                if (
                    old_sharding == sharding
                    and snapshot.dtype == host.dtype
                    and np.array_equal(snapshot, host)
                ):
                    self.stats["reused_arrays"] += 1
                    return device
        snapshot = host if owned else np.array(host, copy=True, order="C")
        snapshot.flags.writeable = False
        fast = self._fast_put_meta.get(name)
        if (
            fast is not None
            and fast[0] == snapshot.shape
            and fast[1] == snapshot.dtype
            and fast[2] == sharding
        ):
            _, _, _, aval, devs, n_devs = fast
            device = _xc.batched_device_put(aval, sharding, [snapshot] * n_devs, devs)
        else:
            # This path is limited to one host owning the entire mesh. Let PJRT
            # distribute the single immutable Host buffer, instead of building an
            # identical callback buffer separately for each local TP device.
            device = jax.device_put(snapshot, sharding)
            if (
                isinstance(sharding, NamedSharding)
                and len(sharding.mesh.local_devices) == sharding.mesh.size
                and sharding.mesh.shape.get("data", 1) == 1
                and sharding.spec in (P("data"), P())
            ):
                devs = list(sharding.mesh.local_devices)
                self._fast_put_meta[name] = (
                    snapshot.shape,
                    snapshot.dtype,
                    sharding,
                    device.aval,
                    devs,
                    len(devs),
                )
        self.arrays[name] = (snapshot, sharding, device)
        self.stats["uploaded_arrays"] += 1
        self.stats["uploaded_bytes"] += snapshot.nbytes
        return device

    def _upload_attention(self, values, sharding):
        names = (
            "cu_q_lens",
            "cu_kv_lens",
            "page_indices",
            "swa_page_indices",
            "seq_lens",
            "distribution",
        )
        return tuple(
            self.upload(value, sharding, "attention." + name)
            for name, value in zip(names, values, strict=True)
        )

    @partial(jax.profiler.annotate_function, name="standalone/ssd/target/prepare_cached_metadata")
    def prepare(self, worker, batch):
        runner = worker.model_runner
        backend = runner.attn_backend
        if isinstance(backend, FlashAttention):
            metadata = backend.get_forward_metadata(batch, upload=self._upload_attention)
        else:
            metadata = backend.get_forward_metadata(batch)

        inputs = copy.copy(batch)
        if isinstance(backend, FlashAttention):
            # FlashAttention consumes the compact page table above. Its model
            # forward never reads the token-sized Host cache_loc array.
            inputs.cache_loc = None
        forward = _make_forward_batch(inputs, runner, prepare_array=self.upload)
        forward.attn_backend = copy.copy(backend)
        forward.attn_backend.forward_metadata = metadata
        logits = _prepare_logits_metadata(
            inputs, worker.mesh, include_accept_lens=False, prepare_array=self.upload
        )
        prepared = copy.copy(batch)
        prepared.forward_batch = forward
        return prepared, metadata, logits

    @partial(jax.profiler.annotate_function, name="standalone/ssd/target/pack_metadata")
    def prepare_packed(self, worker, batch):
        """Upload changing integer inputs together; unpack inside the model JIT.

        The template holds only shapes/static model options. Every mutable
        token, row, length, slot and page field is replaced inside the JIT.
        """
        n = len(batch.input_ids)
        bs = len(batch.seq_lens)
        cache_len = len(batch.cache_loc)
        key = (batch.forward_mode, n, bs, cache_len)
        template = self.templates.get(key)
        if template is None:
            template = self.templates[key] = self.prepare(worker, batch)
        prepared, metadata, logits = template
        page_size = worker.model_runner.attn_backend.page_size
        decode = batch.forward_mode.is_decode()
        pages_len = (cache_len + page_size - 1) // page_size
        logits_len = 0 if decode else len(batch.logits_indices)
        total = 3 * n + 4 * bs + logits_len + pages_len
        buf = np.empty(total, dtype=np.int32)
        buf[0:n] = batch.input_ids
        buf[n : 2 * n] = batch.positions
        buf[2 * n : 3 * n] = batch.out_cache_loc
        offset = 3 * n
        buf[offset : offset + bs] = batch.seq_lens
        offset += bs
        buf[offset : offset + bs] = batch.req_pool_indices
        offset += bs
        if batch.extend_prefix_lens is None:
            buf[offset : offset + bs] = 0
        else:
            buf[offset : offset + bs] = batch.extend_prefix_lens
        offset += bs
        if batch.extend_seq_lens is None:
            buf[offset : offset + bs] = 0
        else:
            buf[offset : offset + bs] = batch.extend_seq_lens
        offset += bs
        if not decode:
            buf[offset : offset + logits_len] = batch.logits_indices
            offset += logits_len
        np.floor_divide(batch.cache_loc[::page_size], page_size, out=buf[offset:])
        packed = self.upload(
            buf, self._data_sharding(worker.mesh), "packed_verify", owned=True, skip_dedup=True
        )
        return prepared, metadata, logits, packed

    @partial(jax.profiler.annotate_function, name="standalone/ssd/target/pack_metadata_direct")
    def prepare_packed_target_direct(
        self,
        worker,
        rows,
        starts,
        widths,
        inputs,
        slots,
        verify_buckets,
        *,
        extra_page_id: int | None = None,
    ):
        """Fill the packed Target verify buffer directly on a warm template.

        Skips ModelWorkerBatch construction and the token-sized cache_loc array
        once the shape template exists in self.templates. Returns None on first
        use of a shape so the caller populates the template through the regular
        batch builder.
        """
        pool, allocator = worker.get_memory_pool()
        token_buckets, bs_buckets, cache_buckets = worker.get_precompile_paddings()
        decode = bool(np.all(widths == 1))
        count = int(widths.sum())
        bs, bucket = pad_to_bucket(len(rows), bs_buckets)
        n = bs if decode else pad_to_bucket(count, verify_buckets or token_buckets)[0]
        cache_len = cache_buckets[bucket]
        mode = ForwardMode.DECODE if decode else ForwardMode.EXTEND
        template = self.templates.get((mode, n, bs, cache_len))
        if template is None:
            return None
        prepared, metadata, logits = template
        page_size = worker.model_runner.attn_backend.page_size
        pages_len = (cache_len + page_size - 1) // page_size
        logits_len = 0 if decode else n
        total = 3 * n + 4 * bs + logits_len + pages_len
        buf = np.zeros(total, dtype=np.int32)
        num_rows = len(rows)
        ends = starts + widths
        if num_rows == 1:
            row_tokens = inputs[0]
            w = len(row_tokens)
            buf[:w] = row_tokens
            s0 = int(starts[0])
            buf[n : n + w] = np.arange(s0, s0 + w, dtype=np.int32)
        else:
            pos = 0
            for row_tokens, start, end in zip(inputs, starts, ends, strict=True):
                w = len(row_tokens)
                buf[pos : pos + w] = row_tokens
                buf[n + pos : n + pos + w] = np.arange(int(start), int(end), dtype=np.int32)
                pos += w
        buf[2 * n : 3 * n] = -1
        buf[2 * n : 2 * n + len(slots)] = slots
        offset = 3 * n
        buf[offset : offset + num_rows] = ends
        offset += bs
        buf[offset : offset + num_rows] = rows
        offset += bs
        if not decode:
            buf[offset : offset + num_rows] = starts
        offset += bs
        if not decode:
            buf[offset : offset + num_rows] = widths
        offset += bs
        if not decode:
            ar = self._arange_cache.get(n)
            if ar is None:
                ar = self._arange_cache[n] = np.arange(n, dtype=np.int32)
            buf[offset : offset + n] = ar
            offset += n
        req_to_token = pool.req_to_token
        for row, end in zip(rows, ends, strict=True):
            page_starts = req_to_token[int(row), : int(end) : page_size]
            npages = len(page_starts)
            np.floor_divide(page_starts, page_size, out=buf[offset : offset + npages])
            offset += npages
        if extra_page_id is not None and offset < total:
            buf[offset] = int(extra_page_id)
            offset += 1
        packed = self.upload(
            buf, self._data_sharding(worker.mesh), "packed_verify", owned=True, skip_dedup=True
        )
        return prepared, metadata, logits, packed


def can_use_packed_verify(worker) -> bool:
    """Return True when packed verification is supported on worker."""
    runner = getattr(worker, "model_runner", None)
    return (
        runner is not None
        and hasattr(runner, "memory_pools")
        and getattr(runner.server_args, "dp_size", 1) == 1
        and not getattr(runner.server_args, "enable_lora", False)
        and type(runner.attn_backend) is FlashAttention
        and getattr(runner.attn_backend, "swa_index_mapping", None) is None
        and len(worker.mesh.local_devices) == worker.mesh.size
    )


def prepare_cached_verify(worker, batch, *, packed=False):
    """Preserve the ordinary model-worker path for unsupported configurations."""
    runner = getattr(worker, "model_runner", None)
    if (
        runner is None
        or batch.dp_size != 1
        or batch.spec_info_padded is not None
        or batch.return_logprob
        or batch.return_output_logprob_only
        or getattr(runner.server_args, "enable_lora", False)
        or type(runner.attn_backend) not in (FlashAttention, NativeAttention)
        or len(worker.mesh.local_devices) != worker.mesh.size
    ):
        return batch, {}
    cache = getattr(worker, "_standalone_verify_metadata_cache", None)
    if cache is None:
        cache = worker._standalone_verify_metadata_cache = VerifyMetadataCache()
    if (
        packed
        and type(runner.attn_backend) is FlashAttention
        and getattr(runner.attn_backend, "swa_index_mapping", None) is None
    ):
        prepared, attention, logits, packed_inputs = cache.prepare_packed(worker, batch)
        return prepared, {
            "forward_metadata": attention,
            "logits_metadata": logits,
            "packed_inputs": packed_inputs,
        }
    prepared, attention, logits = cache.prepare(worker, batch)
    return prepared, {"forward_metadata": attention, "logits_metadata": logits}


def predict_fused_verify(worker, batch, logits_metadata, packed_inputs=None):
    """Submit a single forward/selection executable and return its token future."""
    from sgl_jax.srt.speculative.draft_extend_fused import _build_standalone_target_step

    runner = worker.model_runner
    if not hasattr(worker, "_ssd_target_step"):
        packed_leaves, unpack_plan = _get_or_pack_static_weights(worker)
        worker._ssd_target_step = _AotStep(
            _build_standalone_target_step(unpack_plan=unpack_plan),
            worker,
            "ssd-target-step",
            model_leaves=packed_leaves,
        )
    step = worker._ssd_target_step
    with jax.set_mesh(worker.mesh), timing.span("target.jit_dispatch"):
        if packed_inputs is not None and hasattr(step.dispatcher, "call_packed_target"):
            predictions, updates = step.dispatcher.call_packed_target(
                batch.forward_batch,
                runner.memory_pools,
                logits_metadata,
                packed_inputs,
            )
        else:
            predictions, updates = step.dispatcher(
                batch.forward_batch,
                runner.memory_pools,
                logits_metadata,
                packed_inputs,
            )
    misses = step.dispatcher.last_call_missed
    with timing.span("target.install_kv"):
        runner.memory_pools.replace_all(updates)
    with timing.span("target.prefetch_predictions"):
        predictions.copy_to_host_async()
    return predictions, misses


def prepare_overlap_branch_table_batch(
    worker,
    prev_candidates_list: list[list[int] | tuple[int, ...]],
    branches_list: list[dict[tuple[int, int], tuple[int, ...]]],
    draft_tokens: int,
    slot_tables: list[np.ndarray],
):
    """Pack Round N candidates + Round N+1 multi-recovery branch & slot tables for 1+ reqs."""
    width = draft_tokens + 1
    max_branches = max(16, width)
    slot_len = 2 * width - 1
    cands_offset = width + 2 * max_branches
    slot_offset = cands_offset + max_branches * draft_tokens
    row_stride = slot_offset + slot_len
    num_reqs = len(prev_candidates_list)
    table = np.full(num_reqs * row_stride, -1, dtype=np.int32)
    selected_per_req: list[dict[tuple[int, int], tuple[int, ...]]] = []
    for r in range(num_reqs):
        assert len(slot_tables[r]) == slot_len
        base = r * row_stride
        table[base : base + draft_tokens] = prev_candidates_list[r]
        selected_branches: dict[tuple[int, int], tuple[int, ...]] = {}
        slot_idx = 0
        ordered = sorted(branches_list[r].items(), key=lambda kv: kv[0][0])
        seen_acc: set[int] = set()
        primary: list[tuple[tuple[int, int], tuple[int, ...]]] = []
        extra: list[tuple[tuple[int, int], tuple[int, ...]]] = []
        for (acc_len, recovery), cands in ordered:
            if not (0 <= acc_len < width and len(cands) >= draft_tokens):
                continue
            if acc_len not in seen_acc:
                seen_acc.add(acc_len)
                primary.append(((acc_len, int(recovery)), cands))
            else:
                extra.append(((acc_len, int(recovery)), cands))
        for (acc_len, recovery), cands in (*primary, *extra):
            if slot_idx >= max_branches:
                break
            key = (acc_len, recovery)
            if key in selected_branches:
                continue
            cands_t = tuple(int(t) for t in cands[:draft_tokens])
            selected_branches[key] = cands_t
            table[base + width + slot_idx] = acc_len
            table[base + width + max_branches + slot_idx] = recovery
            start = base + cands_offset + slot_idx * draft_tokens
            table[start : start + draft_tokens] = cands_t
            slot_idx += 1
        table[base + slot_offset : base + slot_offset + slot_len] = slot_tables[r]
        selected_per_req.append(selected_branches)
    cache = getattr(worker, "_standalone_verify_metadata_cache", None)
    if cache is None:
        cache = worker._standalone_verify_metadata_cache = VerifyMetadataCache()
    table_dev = cache.upload(
        table,
        cache._data_sharding(worker.mesh),
        f"overlap_branch_table_b{num_reqs}",
        owned=True,
        skip_dedup=True,
    )
    return table_dev, selected_per_req


def prepare_overlap_branch_table(
    worker,
    prev_candidates: list[int] | tuple[int, ...],
    branches: dict[tuple[int, int], tuple[int, ...]],
    draft_tokens: int,
    slot_table: np.ndarray,
):
    """Pack Round N candidates + Round N+1 multi-recovery branch & physical slot table."""
    table_dev, selected_per_req = prepare_overlap_branch_table_batch(
        worker, [prev_candidates], [branches], draft_tokens, [slot_table]
    )
    return table_dev, selected_per_req[0]


def predict_fused_verify_overlap(
    worker,
    batch,
    logits_metadata,
    packed_base,
    prev_predictions,
    branch_table,
    *,
    width: int,
    num_reqs: int = 1,
):
    """Submit a speculative Overlap-1 Target verify step while Round N is in flight."""
    from sgl_jax.srt.speculative.draft_extend_fused import (
        _build_standalone_target_overlap_step,
    )

    runner = worker.model_runner
    steps = getattr(worker, "_ssd_target_overlap_steps", None)
    if steps is None:
        steps = worker._ssd_target_overlap_steps = {}
    step_key = (width, num_reqs)
    step = steps.get(step_key)
    if step is None:
        packed_leaves, unpack_plan = _get_or_pack_static_weights(worker)
        step = steps[step_key] = _AotStep(
            _build_standalone_target_overlap_step(width, unpack_plan=unpack_plan),
            worker,
            f"ssd-target-overlap-w{width}-b{num_reqs}",
            model_leaves=packed_leaves,
        )
    with jax.set_mesh(worker.mesh), timing.span("target.overlap_jit_dispatch"):
        if hasattr(step.dispatcher, "call_packed_target_overlap"):
            predictions, updates = step.dispatcher.call_packed_target_overlap(
                batch.forward_batch,
                runner.memory_pools,
                logits_metadata,
                packed_base,
                prev_predictions,
                branch_table,
            )
        else:
            predictions, updates = step.dispatcher(
                batch.forward_batch,
                runner.memory_pools,
                logits_metadata,
                packed_base,
                prev_predictions,
                branch_table,
            )
    misses = step.dispatcher.last_call_missed
    with timing.span("target.overlap_install_kv"):
        runner.memory_pools.replace_all(updates)
    with timing.span("target.overlap_prefetch_predictions"):
        predictions.copy_to_host_async()
    return predictions, misses
