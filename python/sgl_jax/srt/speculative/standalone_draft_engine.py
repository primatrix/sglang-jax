"""Draft model execution and SSD branch advancement in the Draft process."""

from __future__ import annotations

import copy
import logging
import threading
import time
from collections import Counter
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from itertools import islice
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P

from sgl_jax.srt.hf_transformers_utils import get_tokenizer
from sgl_jax.srt.managers.schedule_batch import ModelWorkerBatch
from sgl_jax.srt.managers.tp_worker import ModelWorker
from sgl_jax.srt.model_executor.forward_batch_info import CaptureHiddenMode, ForwardMode
from sgl_jax.srt.speculative import standalone_timing as timing
from sgl_jax.srt.speculative.standalone_draft_kv import DraftKV
from sgl_jax.srt.speculative.standalone_draft_state import (
    DraftNode,
    DraftRequest,
    DraftStream,
    first_released_slot,
)
from sgl_jax.srt.utils.common_utils import pad_to_bucket
from sgl_jax.srt.utils.mesh_utils import create_device_mesh

if TYPE_CHECKING:
    from sgl_jax.srt.server_args import ServerArgs

logger = logging.getLogger(__name__)

type RequestKey = Hashable
type DraftSelection = tuple[RequestKey, DraftRequest, DraftNode, int, int]
type PublishCallback = Callable[[Any, int, Sequence[int], bool, bool], None]


def _pad(
    values: Sequence[int] | np.ndarray,
    size: int,
    fill: int = 0,
) -> np.ndarray:
    result = np.full(size, fill, dtype=np.int32)
    result[: len(values)] = values
    return result


def _allocate(pool, allocator, rows, starts, widths):
    from sgl_jax.srt.mem_cache.allocator import PagedTokenToKVPoolAllocator

    count = int(widths.sum())
    if count == 0:
        return np.empty(0, dtype=np.int32)
    ends = starts + widths
    page_size = allocator.page_size
    if (
        type(allocator) is PagedTokenToKVPoolAllocator
        and page_size > 1
        and np.all(starts > 0)
        and np.all((starts - 1) // page_size == (ends - 1) // page_size)
    ):
        slots = np.empty(count, dtype=np.int32)
        offset = 0
        req_to_token = pool.req_to_token
        for row, start, end, width in zip(rows, starts, ends, widths, strict=True):
            w = int(width)
            if w:
                r = int(row)
                s = int(start)
                base = int(req_to_token[r, s - 1]) + 1
                row_slots = np.arange(base, base + w, dtype=np.int32)
                pool.write((r, slice(s, int(end))), row_slots)
                slots[offset : offset + w] = row_slots
                offset += w
        return slots
    if page_size == 1:
        slots = allocator.alloc(count)
    else:
        last = [
            int(pool.req_to_token[row, start - 1]) if start else -1
            for row, start in zip(rows, starts, strict=True)
        ]
        slots = allocator.alloc_extend(starts.tolist(), ends.tolist(), last, count)
    if slots is not None:
        offset = 0
        for row, start, end, width in zip(rows, starts, ends, widths, strict=True):
            pool.write((int(row), slice(start, end)), slots[offset : offset + width])
            offset += width
    return slots


def _trim(pool, allocator, row, keep, end):
    slots = pool.req_to_token[row]
    release_from = first_released_slot(keep, allocator.page_size)
    if release_from < end:
        allocator.free(slots[release_from:end].copy())
    slots[keep:end] = 0


@partial(jax.profiler.annotate_function, name="standalone/host/prepare_model_batch")
def _worker_batch(
    worker,
    bid,
    rows,
    starts,
    tokens,
    slots,
    *,
    decode=False,
    verify_buckets=None,
    allocated_ends=None,
    skip_cache_loc: bool = False,
):
    pool, allocator = worker.get_memory_pool()
    token_buckets, bs_buckets, cache_buckets = worker.get_precompile_paddings()
    widths = np.array([len(ids) for ids in tokens], dtype=np.int32)
    ends = starts + widths
    count = int(widths.sum())
    batch_size, bucket = pad_to_bucket(len(rows), bs_buckets)
    if decode:
        num_tokens = batch_size
        logits_indices = None
    else:
        num_tokens, _ = pad_to_bucket(count, verify_buckets or token_buckets)
        if verify_buckets is None:
            # Draft extend has one row shape per token bucket, independent of
            # the live cohort. Usually this is the maximum execution batch;
            # tiny token buckets use a smaller bucket to avoid padding logits
            # and page metadata all the way to that maximum.
            batch_size, bucket = pad_to_bucket(min(num_tokens, bs_buckets[-1]), bs_buckets)
        logits_indices = (
            np.arange(num_tokens, dtype=np.int32)
            if verify_buckets
            else _pad(np.cumsum(widths) - 1, batch_size)
        )

    if skip_cache_loc:
        cache_loc = np.empty(0, dtype=np.int32)
    else:
        cache_loc = np.zeros(cache_buckets[bucket], dtype=np.int32)
        page_size = allocator.page_size
        offset = 0
        for row, end in zip(rows, ends if allocated_ends is None else allocated_ends, strict=True):
            page_starts = pool.req_to_token[row, :end:page_size]
            size = len(page_starts) * page_size
            cache_loc[offset : offset + size : page_size] = page_starts
            offset += size

    if decode:
        input_ids = _pad(np.array([ids[0] for ids in tokens], dtype=np.int32), num_tokens)
        positions = _pad(starts, num_tokens)
    else:
        input_ids = _pad(np.concatenate(tokens), num_tokens)
        positions = _pad(
            np.concatenate(
                [np.arange(start, end) for start, end in zip(starts, ends, strict=True)]
            ),
            num_tokens,
        )

    return ModelWorkerBatch(
        bid=bid,
        forward_mode=ForwardMode.DECODE if decode else ForwardMode.EXTEND,
        input_ids=input_ids,
        real_input_ids_len=count,
        seq_lens=_pad(ends, batch_size),
        out_cache_loc=_pad(slots, num_tokens, -1),
        req_pool_indices=_pad(rows, batch_size),
        # Draft and verify forwards request logits directly and skip sampling.
        sampling_info=None,  # type: ignore[arg-type]
        positions=positions,
        cache_loc=cache_loc,
        return_logprob=False,
        return_output_logprob_only=False,
        top_logprobs_nums=None,
        token_ids_logprobs=None,
        extend_seq_lens=None if decode else _pad(widths, batch_size),
        extend_prefix_lens=None if decode else _pad(starts, batch_size),
        extend_logprob_start_lens=None,
        extend_input_logprob_token_ids=None,
        logits_indices=logits_indices,
        real_bs=len(rows),
        real_bs_per_dp=[len(rows)],
        logits_indices_selector=np.arange(len(rows), dtype=np.int32),
        per_dp_bs_size=batch_size,
        capture_hidden_mode=CaptureHiddenMode.NULL,
    )


@partial(jax.jit, static_argnames=("mesh", "count"))
@jax.named_scope("standalone/draft/rank_candidates")
def _draft_topk(logits, mesh, count):
    """Exchange only local winners across vocabulary shards."""

    # Both gathers give every TP rank identical values and global token IDs.
    @partial(
        jax.shard_map,
        mesh=mesh,
        in_specs=P("data", "tensor"),
        out_specs=P("data", None),
        check_vma=False,
    )
    def select(local_logits):
        values, ids = jax.lax.top_k(local_logits, min(count, local_logits.shape[-1]))
        ids += jax.lax.axis_index("tensor") * local_logits.shape[-1]
        values = jax.lax.all_gather(values, "tensor", axis=1, tiled=True)
        ids = jax.lax.all_gather(ids, "tensor", axis=1, tiled=True)
        _, winners = jax.lax.top_k(values, count)
        return jnp.take_along_axis(ids, winners, axis=1)

    return select(logits)


@partial(jax.profiler.annotate_function, name="standalone/host/submit_model")
def _predict_async(worker, batch, top_k=1, *, cache_metadata=False):
    options = {}
    if cache_metadata:
        from sgl_jax.srt.speculative.standalone_verify import (
            predict_fused_verify,
            prepare_cached_verify,
        )

        fused = top_k == 1 and hasattr(getattr(worker, "model_runner", None), "memory_pools")
        with timing.span("target.prepare_metadata"):
            batch, options = prepare_cached_verify(worker, batch, packed=fused)
        if options and fused:
            return predict_fused_verify(
                worker, batch, options["logits_metadata"], options.get("packed_inputs")
            )
    with jax.set_mesh(worker.mesh):
        logits, _, misses = worker.forward_batch_generation(batch, skip_sample=True, **options)
        if top_k == 1:
            ids = jnp.argmax(logits.next_token_logits, axis=-1)
        else:
            top_k = min(top_k, logits.next_token_logits.shape[-1])
            ids = _draft_topk(logits.next_token_logits, worker.mesh, top_k)
    ids.copy_to_host_async()
    return ids, misses


def _predict(worker, batch, top_k=1, *, cache_metadata=False):
    with timing.span("model.submit", batch_id=batch.bid):
        ids, misses = _predict_async(worker, batch, top_k, cache_metadata=cache_metadata)
    with (
        jax.profiler.TraceAnnotation("standalone/host/collect_predictions"),
        timing.span("model.collect", batch_id=batch.bid),
    ):
        return np.asarray(jax.device_get(ids)), misses


@dataclass
class _DraftStepContext:
    work: ModelWorkerBatch
    forward: Any
    logits: Any
    ranked: jax.Array
    next_decode: tuple[jax.Array, jax.Array, jax.Array] | jax.Array | None


@jax.jit
@jax.named_scope("standalone/ssd/draft/compact_tokens")
def _gather_draft_ranked(ranked, source_rows):
    """Compact a device future without adding source shapes to the model JIT."""
    sharding = jax.typeof(ranked).sharding
    selected = ranked.at[jnp.maximum(source_rows, 0)].get(out_sharding=sharding)
    return jnp.where(source_rows[:, None] >= 0, selected, 0)


_DRAFT_TOPK = 6


@partial(jax.profiler.annotate_function, name="standalone/draft/precompile_compaction")
def _precompile_draft_compaction(worker) -> int:
    """Warm only tiny token gathers; full-model signatures stay bucket-local."""
    _, buckets, _ = worker.get_precompile_paddings()
    variants = 0
    for source in buckets:
        ranked = jax.device_put(
            np.zeros((source, _DRAFT_TOPK), np.int32), NamedSharding(worker.mesh, P("data", None))
        )
        for destination in buckets:
            if destination > source:
                break
            rows = np.arange(destination, dtype=np.int32)
            jax.block_until_ready(_gather_draft_ranked(ranked, rows))
            variants += 1
    return variants


@partial(jax.profiler.annotate_function, name="standalone/ssd/draft/submit_step")
def _predict_step_async(
    worker, batch, previous_ranked=None, page_copy_pairs=None, direct_packed=None
):
    """Dispatch one Draft forward, optionally consuming a device token/metadata future."""
    from sgl_jax.srt.layers.attention.flashattention_backend import FlashAttention
    from sgl_jax.srt.speculative.draft_extend_fused import (
        _make_forward_batch,
        _prepare_logits_metadata,
    )
    from sgl_jax.srt.speculative.standalone_verify import prepare_cached_verify

    runner = worker.model_runner
    context = getattr(worker, "_ssd_step_context", None)
    reuse = (
        context is not None
        and previous_ranked is context.ranked
        and page_copy_pairs is None
        and context.next_decode is not None
        and batch.forward_mode.is_decode()
        and batch.cache_loc is context.work.cache_loc
        and batch.req_pool_indices is context.work.req_pool_indices
    )
    if reuse and isinstance(context.next_decode, jax.Array):
        worker._ssd_metadata_reuses = getattr(worker, "_ssd_metadata_reuses", 0) + 1
        return _dispatch_draft_step(
            worker, batch, context.forward, context.logits, previous_ranked, context.next_decode
        )
    if direct_packed is not None:
        prepared, _, logits_metadata, packed_inputs = direct_packed
        worker._ssd_packed_steps = getattr(worker, "_ssd_packed_steps", 0) + 1
        return _dispatch_draft_step(
            worker,
            batch,
            prepared.forward_batch,
            logits_metadata,
            previous_ranked,
            packed_inputs,
            page_copy_pairs=page_copy_pairs,
        )
    if type(runner.attn_backend) is FlashAttention:
        with timing.span("draft.prepare_packed_metadata"):
            prepared, options = prepare_cached_verify(worker, batch, packed=True)
        if "packed_inputs" in options:
            worker._ssd_packed_steps = getattr(worker, "_ssd_packed_steps", 0) + 1
            if page_copy_pairs is not None:
                return _dispatch_draft_step(
                    worker,
                    batch,
                    prepared.forward_batch,
                    options["logits_metadata"],
                    previous_ranked,
                    options["packed_inputs"],
                    page_copy_pairs=page_copy_pairs,
                )
            return _dispatch_draft_step(
                worker,
                batch,
                prepared.forward_batch,
                options["logits_metadata"],
                previous_ranked,
                options["packed_inputs"],
            )
    if reuse:
        with jax.profiler.TraceAnnotation("standalone/ssd/draft/reuse_decode_metadata"):
            forward = copy.copy(context.forward)
            forward.seq_lens, forward.positions, forward.out_cache_loc = context.next_decode
            metadata = context.logits
            worker._ssd_metadata_reuses = getattr(worker, "_ssd_metadata_reuses", 0) + 1
    else:
        with jax.profiler.TraceAnnotation("standalone/ssd/draft/rebuild_metadata"):
            prepare_metadata = (
                getattr(runner.attn_backend, "get_eagle_base_metadata", None)
                or runner.attn_backend.get_forward_metadata
            )
            runner.attn_backend.forward_metadata = prepare_metadata(batch)
            forward = _make_forward_batch(batch, runner)
            forward.attn_backend = copy.copy(runner.attn_backend)
            metadata = _prepare_logits_metadata(batch, worker.mesh, include_accept_lens=False)
            worker._ssd_metadata_rebuilds = getattr(worker, "_ssd_metadata_rebuilds", 0) + 1
    if page_copy_pairs is not None:
        return _dispatch_draft_step(
            worker, batch, forward, metadata, previous_ranked, page_copy_pairs=page_copy_pairs
        )
    return _dispatch_draft_step(worker, batch, forward, metadata, previous_ranked)


def _dispatch_draft_step(
    worker, batch, forward, metadata, previous_ranked, packed_inputs=None, page_copy_pairs=None
):
    from sgl_jax.srt.model_executor.aot_dispatch import (
        decode_no_sc_gather_compiler_options_fn,
    )
    from sgl_jax.srt.speculative.draft_extend_fused import (
        _build_standalone_draft_step,
        _prepare_device_array,
    )
    from sgl_jax.srt.speculative.standalone_verify import _AotStep

    runner = worker.model_runner
    if batch.forward_mode.is_decode() and previous_ranked is None:
        zeros = np.zeros_like(batch.input_ids)
        previous_ranked = _prepare_device_array(
            np.stack([batch.input_ids] + [zeros] * (_DRAFT_TOPK - 1), axis=1),
            NamedSharding(worker.mesh, P("data", None)),
        )
    if not hasattr(worker, "_ssd_step"):
        step = _build_standalone_draft_step(
            lambda logits: _draft_topk(logits, worker.mesh, _DRAFT_TOPK)
        )
        worker._ssd_step = _AotStep(
            step,
            worker,
            "ssd-draft-step",
            compiler_options_fn=decode_no_sc_gather_compiler_options_fn(),
        )
    step = worker._ssd_step
    with jax.set_mesh(worker.mesh), timing.span("draft.jit_dispatch"):
        if (
            packed_inputs is not None
            and batch.forward_mode.is_decode()
            and hasattr(step.dispatcher, "call_packed_draft_step")
        ):
            ranked, updates, next_decode = step.dispatcher.call_packed_draft_step(
                forward,
                runner.memory_pools,
                metadata,
                previous_ranked,
                packed_inputs,
                page_copy_pairs,
            )
        else:
            ranked, updates, next_decode = step.dispatcher(
                forward,
                runner.memory_pools,
                metadata,
                previous_ranked,
                packed_inputs,
                page_copy_pairs,
            )
    misses = step.dispatcher.last_call_missed
    runner.memory_pools.replace_all(updates)
    worker._ssd_step_context = _DraftStepContext(batch, forward, metadata, ranked, next_decode)
    ranked.copy_to_host_async()
    return ranked, misses


_DEFAULT_PREDICT_STEP_ASYNC = _predict_step_async


def _dispatch_draft_multistep(
    worker,
    direct_packed,
    *,
    num_steps: int,
    page_copy_pairs=None,
):
    """Dispatch a fused K-step Draft megakernel (page copy + K decode steps in ONE JIT)."""
    from sgl_jax.srt.model_executor.aot_dispatch import (
        decode_no_sc_gather_compiler_options_fn,
    )
    from sgl_jax.srt.speculative.draft_extend_fused import (
        _build_standalone_draft_multistep,
    )
    from sgl_jax.srt.speculative.standalone_verify import _AotStep

    runner = worker.model_runner
    prepared, _, logits_metadata, packed_inputs = direct_packed
    steps = getattr(worker, "_ssd_multistep_steps", None)
    if steps is None:
        steps = worker._ssd_multistep_steps = {}
    step = steps.get(num_steps)
    if step is None:
        step = steps[num_steps] = _AotStep(
            _build_standalone_draft_multistep(
                lambda logits: _draft_topk(logits, worker.mesh, _DRAFT_TOPK),
                num_steps,
            ),
            worker,
            f"ssd-draft-multistep-{num_steps}",
            compiler_options_fn=decode_no_sc_gather_compiler_options_fn(),
        )
    with jax.set_mesh(worker.mesh), timing.span("draft.multistep_jit_dispatch"):
        ranked_all, updates = step.dispatcher(
            prepared.forward_batch,
            runner.memory_pools,
            logits_metadata,
            packed_inputs,
            page_copy_pairs,
        )
    misses = step.dispatcher.last_call_missed
    runner.memory_pools.replace_all(updates)
    worker._ssd_step_context = None
    ranked_all.copy_to_host_async()
    return ranked_all, misses


def _limit_draft_execution_batch(worker, max_rows: int) -> None:
    """Restrict executable buckets without shrinking request/KV pool ownership.

    Retired ancestors can retain KV while only active/outcome nodes execute.
    Apply once after worker initialization and before its first compilation.
    """
    manager = worker.compilation_manager
    max_rows = min(max_rows, manager.max_padded_batch_size)
    worker.max_padded_batch_size = manager.max_padded_batch_size = max_rows
    manager.bs_buckets = [size for size in manager.bs_buckets if size < max_rows] + [max_rows]
    manager.cache_loc_buckets = manager._compute_cache_loc_buckets()


@partial(
    jax.jit,
    donate_argnums=(0,),
    static_argnames=(
        "sources_are_sorted",
        "destinations_are_sorted",
        "sources_unique",
        "destinations_unique",
    ),
)
@jax.named_scope("standalone/ssd/kv/copy_private_pages")
def _copy_draft_pages_impl(
    buffers,
    sources,
    destinations,
    *,
    sources_are_sorted: bool,
    destinations_are_sorted: bool,
    sources_unique: bool,
    destinations_unique: bool,
):
    """Batch private-tail copies across layers, retaining the KV sharding."""
    return [
        buffer.at[destinations].set(
            buffer.at[sources].get(
                out_sharding=NamedSharding(
                    jax.typeof(buffer).sharding.mesh,
                    P(None, *jax.typeof(buffer).sharding.spec[1:]),
                ),
                indices_are_sorted=sources_are_sorted,
                unique_indices=sources_unique,
            ),
            out_sharding=jax.typeof(buffer).sharding,
            indices_are_sorted=destinations_are_sorted,
            unique_indices=destinations_unique,
        )
        for buffer in buffers
    ]


def _copy_draft_pages(buffers, sources, destinations):
    """Dispatch the copy with safe scatter fast-path promises."""
    sources = np.asarray(sources)
    destinations = np.asarray(destinations)
    sources_are_sorted = bool(np.all(sources[:-1] <= sources[1:]))
    destinations_are_sorted = bool(np.all(destinations[:-1] <= destinations[1:]))
    sources_unique = len(np.unique(sources)) == len(sources)
    destinations_unique = len(np.unique(destinations)) == len(destinations)
    return _copy_draft_pages_impl(
        buffers,
        sources,
        destinations,
        sources_are_sorted=sources_are_sorted,
        destinations_are_sorted=destinations_are_sorted,
        sources_unique=sources_unique,
        destinations_unique=destinations_unique,
    )


@dataclass
class _PreparedDraft:
    selected: list[DraftSelection]
    work: ModelWorkerBatch
    starts: np.ndarray
    source_indices: np.ndarray

    @property
    def nodes(self) -> list[DraftNode]:
        return [item[2] for item in self.selected]

    def cancel(self, kv: DraftKV) -> None:
        kv.cancel(self.nodes, self.starts, np.ones(len(self.selected), dtype=np.int32))


class _DraftEngine:
    mode: str

    def __init__(
        self,
        args: ServerArgs,
        target_vocab: Mapping[str, int],
        target_architectures: Sequence[str],
        target_vocab_size: int,
        publish: PublishCallback | None = None,
        publish_branch: Callable | None = None,
    ) -> None:
        self.capacity = args.speculative_standalone_buffer_tokens
        self.draft_tokens = args.speculative_num_draft_tokens - 1
        self.dp_peers = max(1, int(getattr(args, "_ssd_dp_peers", 1)))
        lengths = args.speculative_ssd_branch_accept_lengths
        self.branch_accept_lengths = tuple(
            range(self.draft_tokens + 1) if lengths is None else lengths
        )
        self.requests: dict[RequestKey, DraftRequest] = {}
        self.stats: Counter[str] = Counter()
        self.condition = threading.Condition()
        self.stopping = False
        self.publish = publish or (lambda *_args: None)
        self.publish_branch = publish_branch or (lambda *_args: None)

        draft_device_indexes = args.speculative_draft_device_indexes
        if not draft_device_indexes:
            raise ValueError("STANDALONE requires Draft device indexes")
        draft_model_path = args.speculative_draft_model_path
        if not draft_model_path:
            raise ValueError("STANDALONE requires a Draft model path")

        mesh = create_device_mesh(
            [1, len(draft_device_indexes)],
            [1, 1],
            device_indexes=draft_device_indexes,
        )
        if list(target_architectures) != ["Qwen3ForCausalLM"]:
            raise ValueError("STANDALONE currently supports Qwen3ForCausalLM")
        draft_tokenizer: Any = get_tokenizer(
            draft_model_path,
            tokenizer_revision=args.speculative_draft_model_revision,
            trust_remote_code=args.trust_remote_code,
            tokenizer_backend=args.tokenizer_backend,
        )
        if target_vocab != draft_tokenizer.get_vocab():
            raise ValueError("STANDALONE requires the same target and draft token-ID mapping")

        draft_args = copy.copy(args)
        draft_args.model_path = draft_model_path
        draft_args.revision = args.speculative_draft_model_revision
        draft_args.device_indexes = draft_device_indexes
        draft_args.tp_size = len(draft_device_indexes)
        draft_args.max_running_requests = (args.max_running_requests or 32) * (
            self.draft_tokens + 2 if self.mode == "ssd" else 1
        )
        draft_args.speculative_algorithm = None
        draft_args.quantization = None
        draft_args.skip_tokenizer_init = True
        model_started = time.perf_counter()
        logger.info("STANDALONE Draft initializing model and KV pools")
        with jax.set_mesh(mesh):
            self.draft = ModelWorker(draft_args, mesh)
        logger.info(
            "STANDALONE Draft model and KV pools ready in %.2fs",
            time.perf_counter() - model_started,
        )
        if (
            self.draft.model_config.hf_config.architectures != ["Qwen3ForCausalLM"]
            or self.draft.model_config.vocab_size != target_vocab_size
        ):
            raise ValueError("STANDALONE requires a Qwen3 draft with the target vocabulary size")
        self.draft_pool, self.draft_allocator = self.draft.get_memory_pool()
        self.pending_page_copies: list[tuple[int, int]] = []
        self.draft_kv = DraftKV(
            self.draft_pool,
            self.draft_allocator,
            self._queue_page_copy,
        )
        if self.mode == "ssd":
            branch_count = (
                len(self.branch_accept_lengths)
                if self.branch_accept_lengths is not None
                else self.draft_tokens + 1
            )
            _limit_draft_execution_batch(
                self.draft, (args.max_running_requests or 32) * (1 + branch_count)
            )
        token_buckets, bs_buckets, _ = self.draft.get_precompile_paddings()
        self.draft_batch_limit = bs_buckets[-1]
        self.draft_token_limit = token_buckets[-1]
        self.prefill_chunk = min(512, token_buckets[-1])
        if not args.disable_precompile:
            self._precompile_draft()
        logger.info(
            "STANDALONE target devices=%s, draft devices=%s",
            sorted(args.device_indexes or []),
            list(mesh.devices.flat),
        )
        self.producer = None
        if self.mode == "ssd":
            self.producer = threading.Thread(
                target=self._produce,
                name="standalone-draft-producer",
                daemon=True,
            )
            self.producer.start()
        logger.info("STANDALONE draft mode=%s", self.mode)

    def _queue_page_copy(self, source: int, destination: int) -> None:
        # Resolve dependencies when a child inherits its parent's queued copy.
        for original, copied in reversed(self.pending_page_copies):
            if source == copied:
                source = original
        self.pending_page_copies.append((source, destination))

    @partial(jax.profiler.annotate_function, name="standalone/draft/precompile_model")
    def _precompile_draft(self) -> None:
        """Warm the skip-sampling path before an asynchronous Target can outrun it."""
        token_buckets, bs_buckets, _ = self.draft.get_precompile_paddings()
        is_ssd = self.mode == "ssd"
        started = time.perf_counter()
        variants = 0
        cache_misses = 0
        logger.info(
            "STANDALONE Draft precompile begins: bs_buckets=%s token_buckets=%s single_step=%s",
            bs_buckets,
            token_buckets,
            is_ssd,
        )
        max_extend_tokens, _ = pad_to_bucket(
            min(token_buckets[-1], bs_buckets[-1] * self.prefill_chunk), token_buckets
        )
        shapes = [(batch_size, None) for batch_size in bs_buckets] + [
            (min(count, bs_buckets[-1]), count)
            for count in token_buckets
            if count <= max_extend_tokens
        ]
        for batch_size, count in shapes:
            shape_started = time.perf_counter()
            logger.info(
                "STANDALONE Draft warming mode=%s bs=%d tokens=%d",
                "decode" if count is None else "extend",
                batch_size,
                batch_size if count is None else count,
            )
            nodes = [DraftNode(DraftStream([], self.capacity)) for _ in range(batch_size)]
            try:
                for node in nodes:
                    if not self.draft_kv.initialize(node):
                        raise RuntimeError("Insufficient Draft rows for precompile")
                total = batch_size if count is None else count
                widths = [total // batch_size + (i < total % batch_size) for i in range(batch_size)]
                inputs = [[0] * width for width in widths]
                slots = self.draft_kv.allocate(nodes, inputs)
                if slots is None:
                    raise RuntimeError("Insufficient Draft KV for precompile")
                work = _worker_batch(
                    self.draft,
                    0,
                    np.array([node.req_pool_idx for node in nodes], dtype=np.int32),
                    np.zeros(batch_size, dtype=np.int32),
                    inputs,
                    slots,
                    decode=count is None,
                )
                if is_ssd:
                    pending, misses = _predict_step_async(self.draft, work)
                    jax.block_until_ready(pending)
                    if hasattr(self.draft, "mesh"):
                        sharding = getattr(self.draft, "_ssd_page_copy_sharding", None)
                        if sharding is None:
                            sharding = self.draft._ssd_page_copy_sharding = NamedSharding(
                                self.draft.mesh, P()
                            )
                        dummy_pairs = jax.device_put(
                            np.zeros((2, batch_size), dtype=np.int32), sharding
                        )
                        pending_copy, copy_misses = _predict_step_async(
                            self.draft, work, page_copy_pairs=dummy_pairs
                        )
                        jax.block_until_ready(pending_copy)
                        misses += copy_misses
                        # Warm fused K-step Draft megakernel for branch cohort buckets (bs=4, 8, 16).
                        if count is None and batch_size in (4, 8, 16):
                            cache = getattr(self.draft, "_standalone_verify_metadata_cache", None)
                            if cache is not None:
                                ms_steps = (
                                    self.draft_tokens + 1
                                    if self.draft_tokens in self.branch_accept_lengths
                                    else self.draft_tokens
                                )
                                direct_ms = cache.prepare_packed_target_direct(
                                    self.draft,
                                    np.array([node.req_pool_idx for node in nodes], dtype=np.int32),
                                    np.zeros(batch_size, dtype=np.int32),
                                    np.ones(batch_size, dtype=np.int32),
                                    inputs,
                                    slots,
                                    None,
                                )
                                if direct_ms is not None:
                                    for pairs_arg in (None, dummy_pairs):
                                        p_ms, ms_misses = _dispatch_draft_multistep(
                                            self.draft,
                                            direct_ms,
                                            num_steps=ms_steps,
                                            page_copy_pairs=pairs_arg,
                                        )
                                        jax.block_until_ready(p_ms)
                                        misses += ms_misses
                else:
                    _, misses = _predict(self.draft, work, top_k=1)
            finally:
                for node in nodes:
                    self.draft_kv.free(node)
            variants += 1
            cache_misses += misses
            logger.info(
                "STANDALONE Draft warmed mode=%s bs=%d tokens=%d in %.2fs; jit_cache_misses=%d",
                "decode" if count is None else "extend",
                batch_size,
                batch_size if count is None else count,
                time.perf_counter() - shape_started,
                misses,
            )
        logger.info(
            "STANDALONE Draft model precompile complete: variants=%d elapsed=%.2fs "
            "jit_cache_misses=%d",
            variants,
            time.perf_counter() - started,
            cache_misses,
        )
        if is_ssd:
            gather_started = time.perf_counter()
            gathers = _precompile_draft_compaction(self.draft)
            logger.info(
                "STANDALONE Draft token-gather precompile: variants=%d elapsed=%.2fs",
                gathers,
                time.perf_counter() - gather_started,
            )

    @partial(jax.profiler.annotate_function, name="standalone/draft/open_request")
    def open(self, request_key: RequestKey, prefix: Sequence[int]) -> None:
        with self.condition:
            if request_key not in self.requests:
                self.requests[request_key] = DraftRequest(
                    DraftNode(DraftStream(list(prefix), self.capacity)),
                    branch_accept_lengths=self.branch_accept_lengths,
                )
                self.condition.notify_all()

    @partial(jax.profiler.annotate_function, name="standalone/ssd/draft/receive_plan")
    def plan(
        self,
        request_key: RequestKey,
        round_id: int,
        candidates: Sequence[int],
    ) -> None:
        with self.condition:
            state = self.requests.get(request_key)
            if state is None or state.round_id != round_id:
                return
            if timing.enabled():
                timing.event("draft.plan_received", **timing.identity(request_key, round_id))
            state.plan(list(candidates))
            # Target supplied the window, but a still-repairing active path must
            # claim the forward budget before branches expand off it. A later
            # producer pass creates the branches once the active is complete.
            if self._ready_for_branch_cohort(state):
                self.stats["branches_created"] += state.prepare_branches(self.capacity)
            else:
                self.stats["branch_expansion_deferred"] += 1
                self.stats["branches_prefetched"] += state.prepare_branches(
                    self.capacity, defer_execution=True
                )
            self.condition.notify_all()

    @partial(jax.profiler.annotate_function, name="standalone/ssd/draft/receive_plan_batch")
    def plan_batch(self, requests: Sequence[tuple[RequestKey, int, Sequence[int]]]) -> None:
        # Do not wake the producer with only a prefix of this Target batch
        # applied. plan() uses the same reentrant condition lock.
        with self.condition:
            for key, round_id, candidates in requests:
                self.plan(key, round_id, candidates)

    def generate(
        self,
        request_key: RequestKey,
        round_id: int,
        count: int,
    ) -> tuple[tuple[int, ...], bool]:
        return self.generate_batch([(request_key, round_id, count)])[0]

    @partial(jax.profiler.annotate_function, name="standalone/serial/draft/generate_batch")
    def generate_batch(
        self, requests: Sequence[tuple[RequestKey, int, int]]
    ) -> list[tuple[tuple[int, ...], bool]]:
        """Advance all serial requests together at each autoregressive depth."""
        with self.condition:
            states = [self.requests.get(key) for key, _round_id, _count in requests]
            states = [
                state if state is not None and state.round_id == round_id else None
                for state, (_key, round_id, _count) in zip(states, requests, strict=True)
            ]
            self._serial_generate_batch(
                [
                    (state, max(0, count - state.active.stream.ahead))
                    for state, (_key, _round_id, count) in zip(states, requests, strict=True)
                    if state is not None
                ]
            )
            return [
                (
                    (tuple(islice(state.active.stream.candidates, count)), state.active.failed)
                    if state is not None
                    else ((), True)
                )
                for state, (_key, _round_id, count) in zip(states, requests, strict=True)
            ]

    @partial(jax.profiler.annotate_function, name="standalone/draft/apply_target_outcome")
    def commit(
        self,
        request_key: RequestKey,
        round_id: int,
        tokens: Sequence[int],
        accepted_length: int | None = None,
        recovery_token: int | None = None,
        finished: bool = False,
        next_candidate_count: int | None = None,
        next_plan_candidates: Sequence[int] | None = None,
    ) -> None:
        if timing.enabled():
            timing.event(
                "draft.outcome_enter",
                **timing.identity(request_key, round_id),
                accepted_length=accepted_length,
                bonus=recovery_token,
            )
        with self.condition:
            publication = self._commit_locked(
                request_key,
                round_id,
                tokens,
                accepted_length,
                recovery_token,
                finished,
                next_candidate_count,
                next_plan_candidates,
            )
            self.condition.notify_all()
        if publication is not None:
            self.publish(*publication, False, False)

    def commit_batch(
        self,
        outcomes: Sequence[
            tuple[
                RequestKey,
                int,
                Sequence[int],
                int | None,
                int | None,
                bool,
                int | None,
                Sequence[int] | None,
            ]
        ],
    ) -> None:
        """Apply a whole Target verify batch of outcomes under one lock & notify."""
        if not outcomes:
            return
        publications = []
        with self.condition:
            for item in outcomes:
                pub = self._commit_locked(*item)
                if pub is not None:
                    publications.append(pub)
            self.condition.notify_all()
        for pub in publications:
            self.publish(*pub, False, False)

    def _commit_locked(
        self,
        request_key: RequestKey,
        round_id: int,
        tokens: Sequence[int],
        accepted_length: int | None = None,
        recovery_token: int | None = None,
        finished: bool = False,
        next_candidate_count: int | None = None,
        next_plan_candidates: Sequence[int] | None = None,
    ):
        publication = None
        state = self.requests.get(request_key)
        if state is None:
            return None
        expected_round = state.round_id + len(state.deferred_outcomes)
        if expected_round != round_id:
            self.stats["stale_outcomes"] += 1
            return None
        tokens_t = tuple(int(token) for token in tokens)
        if (
            not state.deferred_outcomes
            and accepted_length is not None
            and recovery_token is not None
        ):
            state.pending_outcome = (accepted_length, recovery_token)
        direct_branch = (
            self.mode == "ssd"
            and state.inflight_cohorts
            and not state.deferred_outcomes
            and not finished
            and state.pending_outcome is not None
            and state.pending_outcome in state.branches
        )
        if (
            self.mode == "ssd"
            and (state.inflight_cohorts or state.deferred_outcomes)
            and not direct_branch
        ):
            state.deferred_outcomes.append(
                (
                    round_id,
                    tokens_t,
                    accepted_length,
                    recovery_token,
                    finished,
                    next_candidate_count,
                    tuple(next_plan_candidates) if next_plan_candidates is not None else None,
                )
            )
            self.stats["outcomes_fenced"] += 1
            if timing.enabled():
                timing.event("draft.outcome_deferred", **timing.identity(request_key, round_id))
            return None
        tokens_list = list(tokens_t)
        if self.mode == "serial":
            accepted = state.pending_outcome[0] if state.pending_outcome is not None else 0
            keep = len(state.active.stream.committed) + accepted
            self.draft_kv.truncate(state.active, keep)
            state.active.stream.commit(tokens_list)
            state.window = None
            state.pending_outcome = None
            self.stats["serial_commits"] += 1
            if finished:
                self.draft_kv.free(state.active)
                del self.requests[request_key]
            else:
                state.round_id += 1
            return None
        if finished:
            del self.requests[request_key]
        else:
            status = state.commit(tokens_list, preserve_inflight=bool(direct_branch))
            self.stats[status] += 1
            if timing.enabled():
                timing.event(
                    "draft.promote",
                    **timing.identity(request_key, round_id),
                    status=status,
                    node=id(state.active),
                    available=state.active.stream.ahead,
                    accepted_length=accepted_length,
                    bonus=recovery_token,
                )
            state.round_id += 1
            if next_plan_candidates:
                state.plan(list(next_plan_candidates))
            candidate_count = (
                len(state.active.stream.candidates) if not state.active.external_candidates else 0
            )
            required = self.draft_tokens if next_candidate_count is None else next_candidate_count
            if candidate_count:
                publication = (
                    request_key,
                    state.round_id,
                    tuple(islice(state.active.stream.candidates, self.draft_tokens)),
                )
                self.stats["branch_candidate_publications"] += 1
                self.stats["active_candidate_available_on_outcome"] += 1
                if required > 0 and candidate_count >= required:
                    self.stats["active_candidate_ready_on_outcome"] += 1
                elif required > 0:
                    self.stats["active_candidate_partial_on_outcome"] += 1
            if required > 0 and candidate_count < required:
                state.repair_started_at = time.perf_counter()
                self.stats["active_path_repairs"] += 1
        return publication

    @partial(jax.profiler.annotate_function, name="standalone/draft/discard_request")
    def discard(self, request_key: RequestKey) -> None:
        with self.condition:
            state = self.requests.pop(request_key, None)
            if self.mode == "serial" and state is not None:
                self.draft_kv.free(state.active)
            self.condition.notify_all()

    def close(self) -> None:
        with self.condition:
            self.stopping = True
            if self.mode == "serial":
                for state in self.requests.values():
                    self.draft_kv.free(state.active)
                self.requests.clear()
            self.condition.notify_all()
        if self.producer is not None:
            self.producer.join()

    def _serial_generate_batch(self, requests: Sequence[tuple[DraftRequest, int]]) -> None:
        pending = [(state.active, count) for state, count in requests if count > 0]
        while pending:
            remaining = []
            selected = []
            inputs = []
            budget = self.draft_token_limit
            for node, count in pending:
                if node.failed:
                    continue
                prefix = node.stream.committed + list(node.stream.candidates)
                position = len(prefix)
                if position >= self.draft.max_req_len:
                    continue
                if len(selected) >= self.draft_batch_limit or budget == 0:
                    remaining.append((node, count))
                    continue
                if not self.draft_kv.initialize(node):
                    self.stats["draft_row_pressure"] += 1
                    node.failed = True
                    continue
                start = len(node.processed)
                if start >= position:
                    continue
                end = min(position, start + self.prefill_chunk, start + budget)
                selected.append((node, count, end == position))
                inputs.append(prefix[start:end])
                budget -= end - start
            if not selected:
                break
            nodes = [node for node, _count, _last in selected]
            starts = np.array([len(node.processed) for node in nodes], dtype=np.int32)
            widths = [len(ids) for ids in inputs]
            slots = self.draft_kv.reserve(nodes, widths)
            if slots is None:
                raise RuntimeError("Serial Draft KV exhausted")
            try:
                work = _worker_batch(
                    self.draft,
                    0,
                    np.array([node.req_pool_idx for node in nodes], dtype=np.int32),
                    starts,
                    inputs,
                    slots,
                    decode=all(width == 1 for width in widths),
                )
                started = time.perf_counter()
                prediction, misses = _predict(self.draft, work)
                self.stats["draft_forward_us"] += int((time.perf_counter() - started) * 1e6)
                self.stats["draft_compile_misses"] += misses
            except Exception:
                self.draft_kv.cancel(nodes, starts, widths)
                raise
            for (node, count, last), ids, token in zip(
                selected, inputs, prediction[: len(nodes)], strict=True
            ):
                node.processed.extend(ids)
                if last:
                    token = int(token)
                    node.predictions[len(node.processed)] = (token,)
                    node.stream.candidates.append(token)
                    self.stats["draft_published"] += 1
                    count -= 1
                if count:
                    remaining.append((node, count))
            self.stats["draft_forwards"] += 1
            self.stats["draft_rows"] += len(nodes)
            self.stats["draft_max_batch"] = max(self.stats["draft_max_batch"], len(nodes))
            pending = remaining

    def _live_nodes(self) -> set[DraftNode]:
        live: set[DraftNode] = set()
        for state in self.requests.values():
            for node in state.all_nodes():
                ancestor: DraftNode | None = node
                while ancestor is not None and ancestor not in live:
                    live.add(ancestor)
                    ancestor = ancestor.source
        return live

    def _candidate_limit(self, state: DraftRequest, node: DraftNode) -> int:
        if node.prefetched:
            return 0
        # Produce an extra bonus prediction whenever the all-accepted branch is
        # enabled, for both active and outcome branches. Pre-seeding the bonus
        # inside the branch cohort lets a promoted branch launch the next branch
        # cohort immediately without a separate BS=1 restart.
        limit = self.draft_tokens
        window = (
            len(state.window)
            if node is state.active and state.window is not None
            else self.draft_tokens
        )
        lengths = state.branch_accept_lengths
        if lengths is None or window in lengths:
            limit = max(limit, window + 1)
        return min(self.capacity, limit)

    def _ready_for_branch_cohort(self, state: DraftRequest) -> bool:
        """Finish the active bonus seed before launching the outcome branch cohort."""
        if not state.active_ready_for_branches():
            return False
        node, window = state.active, state.window
        if window is None or node.failed:
            return True
        bonus_position = len(node.stream.committed) + len(window)
        needs_bonus = (
            self._candidate_limit(state, node) > len(window)
            and bonus_position <= self.draft.max_req_len
            and tuple(islice(node.stream.candidates, len(window))) == window
            and bonus_position not in node.predictions
        )
        return not needs_bonus

    def _prepare_next_decode(
        self, selected: Sequence[DraftSelection], previous_work: ModelWorkerBatch | None = None
    ) -> _PreparedDraft | None:
        """Prepare only rows whose next input is the pending forward's prediction."""
        continuation = []
        source_indices = []
        with self.condition:
            selected_nodes = {item[2] for item in selected}
            has_branches = any(node is not state.active for _, state, node, *_ in selected)
            if any(
                (has_branches and state.deferred_outcomes)
                or (
                    state.active not in selected_nodes
                    and not state.active.failed
                    and state.active.stream.ahead
                    < (len(state.window) if state.window is not None else self.draft_tokens)
                    and len(state.active.stream.committed) + state.active.stream.ahead - 1
                    < self.draft.max_req_len
                )
                for state in self.requests.values()
            ):
                self.stats["draft_active_priority_yields"] += 1
                return None
            for index, (request_key, state, node, end, position) in enumerate(selected):
                limit = self._candidate_limit(state, node)
                if (
                    not self.stopping
                    and self.requests.get(request_key) is state
                    and node in state.nodes()
                    and end == position
                    and position == len(node.stream.committed) + node.stream.ahead
                    and node.stream.ahead + 1 < limit
                    and end < self.draft.max_req_len
                ):
                    continuation.append((request_key, state, node, end + 1, position + 1))
                    source_indices.append(index)
        if not continuation:
            return None
        nodes = [item[2] for item in continuation]
        starts = np.array([len(node.processed) for node in nodes], dtype=np.int32)
        slots = self.draft_kv.reserve(nodes, [1] * len(nodes))
        if slots is None:
            self.stats["draft_prepare_kv_pressure"] += 1
            return None
        try:
            reuse = (
                previous_work is not None
                and previous_work.forward_mode.is_decode()
                and previous_work.real_bs == len(continuation)
                and len(continuation) == len(selected)
                and np.all(starts % self.draft_allocator.page_size != 0)
            )
            if reuse:
                # Page ownership and row order have not changed. Keep the large
                # cache_loc and immutable row mapping by identity, allowing the
                # submit path to reuse device metadata with no H2D transfers.
                work = copy.copy(previous_work)
                work.seq_lens = _pad(starts + 1, len(previous_work.seq_lens))
                work.positions = _pad(starts, len(previous_work.seq_lens))
                work.out_cache_loc = _pad(slots, len(previous_work.seq_lens), -1)
                self.stats["draft_host_metadata_reuses"] += 1
            else:
                work = _worker_batch(
                    self.draft,
                    0,
                    np.array([node.req_pool_idx for node in nodes], dtype=np.int32),
                    starts,
                    [[0] for _ in nodes],
                    slots,
                    decode=True,
                )
        except Exception:
            self.draft_kv.cancel(nodes, starts, [1] * len(nodes))
            raise
        return _PreparedDraft(continuation, work, starts, np.asarray(source_indices, np.int32))

    def _timing_rows(self, selected):
        if not timing.enabled():
            return []
        with self.condition:
            return [
                dict(
                    timing.identity(key, state.round_id),
                    node=id(node),
                    position=position,
                    prefix_length=len(node.stream.committed),
                    branch=next((k for k, v in state.branches.items() if v is node), None),
                    active=node is state.active,
                )
                for key, state, node, _end, position in selected
            ]

    def _run_multistep_cohort(
        self,
        selected: list[DraftSelection],
        _inputs: Sequence[Sequence[int]],
        direct_packed,
        *,
        num_steps: int,
        page_copy_pairs=None,
        deferred_dead: set[DraftNode] | None = None,
    ) -> None:
        """Run a fused K-step Draft megakernel behind an outcome fence."""
        state_keys = {}
        for request_key, state, *_rest in selected:
            state_keys.setdefault(id(state), (state, request_key))
        tracked = tuple(state_keys.values())
        with self.condition:
            for state, _request_key in tracked:
                state.inflight_cohorts += 1
        try:
            started = time.perf_counter()
            last_collect = getattr(self, "_last_collect_ts", None)
            if last_collect is not None:
                self.stats["draft_restarts"] += 1
                elapsed_us = int((started - last_collect) * 1e6)
                wait_us = getattr(self, "_wait_for_work_since_collect_us", 0)
                self.stats["draft_cohort_elapsed_us"] += elapsed_us
                self.stats["draft_cohort_wait_for_work_us"] += wait_us
                self.stats["draft_cohort_non_wait_us"] += max(0, elapsed_us - wait_us)
                self._wait_for_work_since_collect_us = 0
                self.stats["draft_restart_decode"] += 1
            self.producer_phase = "forward"
            timing_rows = self._timing_rows(selected)
            with timing.span("draft.multistep_submit", rows=timing_rows):
                pending, misses = _dispatch_draft_multistep(
                    self.draft,
                    direct_packed,
                    num_steps=num_steps,
                    page_copy_pairs=page_copy_pairs,
                )
            if deferred_dead:
                release_started = time.perf_counter()
                self.draft_kv.free_many(deferred_dead)
                deferred_dead.clear()
                self.stats["draft_kv_release_us"] += int(
                    (time.perf_counter() - release_started) * 1e6
                )
                self.stats["draft_kv_release_calls"] += 1
            with jax.profiler.TraceAnnotation("standalone/ssd/draft/collect_multistep"):
                self.producer_phase = "collect"
                with timing.span("draft.multistep_collect", rows=timing_rows):
                    predictions = np.asarray(jax.device_get(pending))
            for idx, (_key, _state, node, _end, _pos) in enumerate(selected):
                for step_idx in range(num_steps - 1):
                    node.processed.append(int(predictions[idx, step_idx, 0]))
            self._accept_multistep(selected, predictions, num_steps, misses, started)
            self._last_collect_ts = time.perf_counter()
        finally:
            deferred = []
            with self.condition:
                for state, request_key in tracked:
                    state.inflight_cohorts -= 1
                    if state.inflight_cohorts == 0 and state.deferred_outcomes:
                        while state.deferred_outcomes:
                            deferred.append((state, request_key, state.deferred_outcomes.popleft()))
                    if state.inflight_cohorts == 0:
                        state.retained_nodes.clear()
            for state, request_key, outcome in deferred:
                if self.requests.get(request_key) is state:
                    self.commit(request_key, *outcome)

    def _accept_multistep(
        self, selected, predictions, num_steps: int, misses: int, started: float
    ) -> None:
        with jax.profiler.TraceAnnotation("standalone/ssd/draft/accept_multistep"):
            publications = []
            branch_publications = []
            with self.condition:
                for idx, (request_key, state, node, base_end, base_pos) in enumerate(selected):
                    current = self.requests.get(request_key)
                    if current is not state:
                        self.stats["draft_discarded"] += num_steps
                        continue
                    for step_idx in range(num_steps):
                        tokens = predictions[idx, step_idx]
                        end_s = base_end + step_idx
                        pos_s = base_pos + step_idx
                        node.predictions[end_s] = tuple(int(token) for token in tokens)
                        if node.stream.publish(0, pos_s, int(tokens[0])):
                            self.stats["draft_published"] += 1
                        else:
                            self.stats["draft_discarded"] += 1
                    if node in state.retained_nodes:
                        continue
                    if node not in state.nodes():
                        self.stats["draft_discarded"] += 1
                        if not state.rebase_inflight(node):
                            continue
                        self.stats["draft_rebased_inflight"] += 1
                        node = state.active
                    if node is state.active and not node.external_candidates:
                        if state.repair_started_at is not None:
                            self.stats["active_repair_ready_us"] += int(
                                (time.perf_counter() - state.repair_started_at) * 1e6
                            )
                            self.stats["active_repair_ready_count"] += 1
                            state.repair_started_at = None
                        publications.append(
                            (
                                request_key,
                                state.round_id,
                                tuple(islice(node.stream.candidates, self.draft_tokens)),
                            )
                        )
                    elif node is not state.active:
                        branch_publications.append(
                            (
                                request_key,
                                state.round_id,
                                tuple(node.stream.committed[len(state.active.stream.committed) :]),
                                tuple(islice(node.stream.candidates, self.draft_tokens)),
                            )
                        )
                self.stats["draft_multistep_cohorts"] += 1
                self.stats["draft_forwards"] += num_steps
                self.stats["draft_rows"] += len(selected) * num_steps
                self.stats["draft_max_batch"] = max(self.stats["draft_max_batch"], len(selected))
                self.stats["draft_compile_misses"] += misses
                self.stats["draft_forward_us"] += int((time.perf_counter() - started) * 1e6)
                self.condition.notify_all()
        with jax.profiler.TraceAnnotation("standalone/ssd/draft/publish_candidates"):
            for request_key, round_id, candidates in publications:
                self.publish(request_key, round_id, candidates, False, False)
            for publication in branch_publications:
                self.publish_branch(*publication)
                self.stats["eager_branch_publications"] += 1

    def _run_split_steps(
        self,
        selected: list[DraftSelection],
        work: ModelWorkerBatch,
        page_copy_pairs=None,
        deferred_dead: set[DraftNode] | None = None,
        direct_packed=None,
    ) -> None:
        """Run a Draft cohort behind an outcome fence."""
        state_keys = {}
        for request_key, state, *_rest in selected:
            state_keys.setdefault(id(state), (state, request_key))
        tracked = tuple(state_keys.values())
        with self.condition:
            for state, _request_key in tracked:
                state.inflight_cohorts += 1
        try:
            self._run_split_steps_impl(
                selected,
                work,
                page_copy_pairs=page_copy_pairs,
                deferred_dead=deferred_dead,
                direct_packed=direct_packed,
            )
        finally:
            deferred = []
            with self.condition:
                for state, request_key in tracked:
                    state.inflight_cohorts -= 1
                    if state.inflight_cohorts == 0 and state.deferred_outcomes:
                        while state.deferred_outcomes:
                            deferred.append((state, request_key, state.deferred_outcomes.popleft()))
                    if state.inflight_cohorts == 0:
                        # Futures from the old logical round are fully
                        # collected; the normal ownership sweep can release
                        # the retained KV rows now.
                        state.retained_nodes.clear()
            for state, request_key, outcome in deferred:
                if self.requests.get(request_key) is state:
                    self.commit(request_key, *outcome)

    def _run_split_steps_impl(
        self,
        selected: list[DraftSelection],
        work: ModelWorkerBatch,
        page_copy_pairs=None,
        deferred_dead: set[DraftNode] | None = None,
        direct_packed=None,
    ) -> None:
        """Queue at most one continuation while collecting/publishing the current step.

        Retiring rows are compacted with a small device gather before the next
        model dispatch. Stable rows reuse page metadata until a page boundary.
        Already submitted work keeps its KV until drained, including failures.
        """
        started = time.perf_counter()
        last_collect = getattr(self, "_last_collect_ts", None)
        if last_collect is not None:
            self.stats["draft_restarts"] += 1
            elapsed_us = int((started - last_collect) * 1e6)
            wait_us = getattr(self, "_wait_for_work_since_collect_us", 0)
            self.stats["draft_cohort_elapsed_us"] += elapsed_us
            self.stats["draft_cohort_wait_for_work_us"] += wait_us
            self.stats["draft_cohort_non_wait_us"] += max(0, elapsed_us - wait_us)
            self._wait_for_work_since_collect_us = 0
            if work.forward_mode.is_decode():
                self.stats["draft_restart_decode"] += 1
            else:
                self.stats["draft_restart_extend"] += 1
        self.producer_phase = "forward"
        timing_rows = self._timing_rows(selected)
        with timing.span("draft.submit", rows=timing_rows):
            if page_copy_pairs is not None or direct_packed is not None:
                kwargs = {}
                if page_copy_pairs is not None:
                    kwargs["page_copy_pairs"] = page_copy_pairs
                if direct_packed is not None:
                    kwargs["direct_packed"] = direct_packed
                pending, misses = _predict_step_async(self.draft, work, **kwargs)
            else:
                pending, misses = _predict_step_async(self.draft, work)
        if deferred_dead:
            release_started = time.perf_counter()
            self.draft_kv.free_many(deferred_dead)
            deferred_dead.clear()
            self.stats["draft_kv_release_us"] += int((time.perf_counter() - release_started) * 1e6)
            self.stats["draft_kv_release_calls"] += 1
        for depth in range(self.draft_tokens + 1):
            following = None
            next_pending = None
            try:
                try:
                    with jax.profiler.TraceAnnotation(
                        "standalone/ssd/draft/prepare_next", step=depth
                    ):
                        if depth < self.draft_tokens:
                            following = self._prepare_next_decode(selected, work)
                        if following is not None:
                            with self.condition:
                                valid = not self.stopping and all(
                                    self.requests.get(key) is state
                                    and (node in state.nodes() or node in state.retained_nodes)
                                    and position - 1
                                    == len(node.stream.committed) + node.stream.ahead
                                    for key, state, node, _end, position in following.selected
                                )
                            if not valid:
                                following.cancel(self.draft_kv)
                                following = None
                                self.stats["draft_prepared_discarded"] += 1
                        if following is not None:
                            # Submit before waiting for the current token on Host.
                            # KV futures from the prior call enforce device order.
                            next_started = time.perf_counter()
                            handoff = pending
                            compacted = len(following.selected) != len(selected)
                            resized = len(work.seq_lens) != len(following.work.seq_lens)
                            if compacted or resized:
                                with jax.profiler.TraceAnnotation(
                                    "standalone/ssd/draft/compact_cohort"
                                    if compacted
                                    else "standalone/ssd/draft/resize_token_handoff"
                                ):
                                    source = following.source_indices
                                    destination_size = len(following.work.seq_lens)
                                    # A shrinking cohort often retains a
                                    # contiguous prefix of rows. Slice the
                                    # future directly when padding is not
                                    # needed; this avoids a tiny device gather
                                    # and its dispatch boundary.
                                    contiguous = (
                                        len(source) == destination_size
                                        and len(source) > 0
                                        and jax.default_backend() == "tpu"
                                        and np.all(np.diff(source) == 1)
                                        and isinstance(pending, jax.Array)
                                        and int(source[-1]) < pending.shape[0]
                                    )
                                    if contiguous:
                                        sharding = jax.typeof(pending).sharding
                                        handoff = pending.at[
                                            int(source[0]) : int(source[-1]) + 1
                                        ].get(out_sharding=sharding)
                                        self.stats["draft_handoff_slices"] += 1
                                    else:
                                        rows = _pad(source, destination_size, -1)
                                        handoff = _gather_draft_ranked(pending, rows)
                                self.stats[
                                    (
                                        "draft_cohort_compactions"
                                        if compacted
                                        else "draft_handoff_repaddings"
                                    )
                                ] += 1
                            next_timing_rows = self._timing_rows(following.selected)
                            with timing.span("draft.submit", rows=next_timing_rows):
                                next_pending, next_misses = _predict_step_async(
                                    self.draft, following.work, handoff
                                )
                            for node in following.nodes:
                                # Claim the reserved slot, then fill its input ID
                                # immediately after collecting the preceding step.
                                node.processed.append(0)
                            self.stats["draft_step_handoffs"] += 1
                finally:
                    with jax.profiler.TraceAnnotation(
                        "standalone/ssd/draft/collect_step", step=depth
                    ):
                        self.producer_phase = "collect"
                        with timing.span("draft.collect", rows=timing_rows):
                            predictions = np.asarray(jax.device_get(pending))
                        if next_pending is not None:
                            assert following is not None
                            for node, source in zip(following.nodes, following.source_indices):
                                node.processed[-1] = int(predictions[source, 0])
                self._accept_step(selected, predictions, misses, started)
            except Exception:
                # A queued continuation still owns its KV even if host-side
                # publication/preparation fails. Drain it before the outer loop
                # marks these nodes failed and permits page reclamation.
                if next_pending is not None:
                    jax.block_until_ready(next_pending)
                elif following is not None:
                    following.cancel(self.draft_kv)
                raise
            if next_pending is None:
                # Last step of this cohort drained. Stamp the collect so the
                # next cohort's restart gap is measured against it.
                self._last_collect_ts = time.perf_counter()
                return
            assert following is not None
            timing_rows = next_timing_rows
            selected = following.selected
            work = following.work
            pending, misses, started = next_pending, next_misses, next_started

    def _saguaro_fanout_budget(self) -> dict[int, int] | None:
        """Batch-size-aware Saguaro geometric fan-out capped to keep Draft inside Target's window.

        On Draft TP2, bs=8 finishes in ~4.5 ms and bs=16 in ~7-8 ms, whereas bs=32
        with 32 tail-page copies takes ~25-35 ms and stalls Target. Cap effective
        Draft branch rows at <= 8 for BS <= 2 and <= 16 for BS >= 3:
        - BS=1 (limit >= 8, 3 <= K <= 6): 8 geometric branches (e.g. {0:3,1:2,2:2,3:1}).
        - BS=2 (limit >= 8): all K+1 uniform branches/req (8 rows at K=3).
        - BS=3..4 (limit >= 16): all K+1 uniform branches/req (12-16 rows at K=3).
        - BS=5..8 (limit >= 16): 2 branches/req ({0: 1, K: 1}, 10-16 rows).
        - otherwise: {K: 1}.
        """
        active_reqs = max(1, len(self.requests))
        k = self.draft_tokens
        dp_peers = int(getattr(self, "dp_peers", 1))
        effective_cap = min(self.draft_batch_limit, 16 if (dp_peers >= 2 or active_reqs > 1) else 8)
        if active_reqs == 1 and dp_peers >= 2 and effective_cap >= 16 and k in (3, 4):
            # Under DP2, 1 req/shard corresponds to Target BS=2 (10.5 ms window),
            # where bs=16 (~8.0 ms) fits cleanly and lifts per-req b_hit to ~92.9%
            # (joint BS=2 hit rate ~86.3%, enabling BS=2 Overlap-1).
            if k == 3:
                return {0: 5, 1: 4, 2: 4, 3: 3}
            return {0: 4, 1: 3, 2: 3, 3: 3, 4: 3}
        if active_reqs * 8 <= effective_cap and 3 <= k <= 6:
            if k == 3:
                return {0: 2, 1: 2, 2: 2, 3: 2}
            if k == 4:
                return {0: 2, 1: 2, 2: 1, 3: 1, 4: 2}
            budget = {pos: 1 for pos in range(k + 1)}
            extra = 8 - (k + 1)
            pos = 0
            while extra > 0:
                budget[pos] += 1
                extra -= 1
                pos = (pos + 1) % k
            return budget
        if active_reqs * (k + 1) <= effective_cap:
            return None
        if active_reqs * 2 <= effective_cap:
            return {0: 1, k: 1}
        return {k: 1}

    def _produce(self) -> None:
        owned: set[DraftNode] = set()
        while True:
            with (
                jax.profiler.TraceAnnotation("standalone/ssd/draft/schedule"),
                timing.span("draft.schedule"),
                self.condition,
            ):
                if self.stopping:
                    self.draft_kv.free_many(owned)
                    return
                fanout = self._saguaro_fanout_budget()
                for state in self.requests.values():
                    active = state.active
                    if state.window is None and active.stream.ahead >= self.draft_tokens:
                        state.plan(list(islice(active.stream.candidates, self.draft_tokens)))
                    if self._ready_for_branch_cohort(state):
                        self.stats["branches_created"] += state.prepare_branches(
                            self.capacity, fanout_by_accept=fanout
                        )
                    elif state.window is not None:
                        self.stats["branch_expansion_deferred"] += 1
                        self.stats["branches_prefetched"] += state.prepare_branches(
                            self.capacity, defer_execution=True, fanout_by_accept=fanout
                        )
                live = self._live_nodes()
                dead = owned - live
                deferred_dead: set[DraftNode] | None = None
                if dead:
                    if (
                        len(owned) + self.draft_batch_limit < self.draft_pool.size
                        and self.draft_allocator.available_size()
                        > self.draft_batch_limit * self.draft_allocator.page_size * 4
                    ):
                        deferred_dead = dead
                    else:
                        release_started = time.perf_counter()
                        self.draft_kv.free_many(dead)
                        self.stats["draft_kv_release_us"] += int(
                            (time.perf_counter() - release_started) * 1e6
                        )
                        self.stats["draft_kv_release_calls"] += 1
                owned.intersection_update(live)
                selected: list[DraftSelection] = []
                inputs: list[list[int]] = []
                budget = self.draft_token_limit
                request_nodes = [
                    (key, state, state.schedulable_nodes()) for key, state in self.requests.items()
                ]
                # Active-first repair priority: if any request's active path still
                # needs neural candidates (< draft_tokens), Target is waiting (or
                # about to wait) on it. Run ONLY urgent active nodes (depth=0)
                # without mixing speculative branches + tail-page copies into the
                # repair cohort.
                urgent_active = any(
                    not state.active.failed
                    and not state.active.prefetched
                    and state.active.stream.ahead
                    < (len(state.window) if state.window is not None else self.draft_tokens)
                    and len(state.active.stream.committed) + state.active.stream.ahead - 1
                    < self.draft.max_req_len
                    for state in self.requests.values()
                )
                max_depth = (
                    1
                    if urgent_active
                    else max((len(nodes) for _, _, nodes in request_nodes), default=0)
                )
                for depth in range(max_depth):
                    for request_key, state, nodes in request_nodes:
                        if depth >= len(nodes):
                            continue
                        node = nodes[depth]
                        limit = (
                            self.draft_tokens
                            if urgent_active
                            else self._candidate_limit(state, node)
                        )
                        if node.failed or node.stream.ahead >= limit:
                            continue
                        if len(selected) >= self.draft_batch_limit or budget == 0:
                            break
                        inherit_started = time.perf_counter()
                        initialized = self.draft_kv.initialize(node)
                        if not initialized and deferred_dead:
                            self.draft_kv.free_many(deferred_dead)
                            deferred_dead = None
                            initialized = self.draft_kv.initialize(node)
                        self.stats["draft_prefix_inherit_us"] += int(
                            (time.perf_counter() - inherit_started) * 1e6
                        )
                        if not initialized:
                            self.stats["draft_row_pressure"] += 1
                            continue
                        owned.add(node)
                        prefix = node.stream.committed
                        position = len(prefix) + node.stream.ahead
                        start = len(node.processed)
                        if start >= self.draft.max_req_len or start >= position:
                            continue
                        width = (
                            min(self.prefill_chunk, len(prefix) - start)
                            if start < len(prefix)
                            else 1
                        )
                        end = min(start + width, start + budget, self.draft.max_req_len)
                        inputs.append(
                            prefix[start:end]
                            + list(
                                islice(
                                    node.stream.candidates,
                                    max(0, start - len(prefix)),
                                    max(0, end - len(prefix)),
                                )
                            )
                        )
                        selected.append((request_key, state, node, end, position))
                        budget -= end - start
                for request_key in dict.fromkeys(item[0] for item in selected):
                    self.requests[request_key] = self.requests.pop(request_key)
                if not selected:
                    if deferred_dead:
                        self.draft_kv.free_many(deferred_dead)
                        deferred_dead = None
                    self.producer_phase = "idle"
                    with (
                        jax.profiler.TraceAnnotation("standalone/ssd/draft/wait_for_work"),
                        timing.span("draft.wait_for_work"),
                    ):
                        wait_started = time.perf_counter()
                        self.condition.wait()
                        wait_us = int((time.perf_counter() - wait_started) * 1e6)
                        self.stats["draft_wait_for_work_us"] += wait_us
                        self.stats["draft_wait_for_work_calls"] += 1
                        self._wait_for_work_since_collect_us = (
                            getattr(self, "_wait_for_work_since_collect_us", 0) + wait_us
                        )
                    continue

            nodes = [item[2] for item in selected]
            starts = np.array([len(node.processed) for node in nodes], dtype=np.int32)
            try:
                with (
                    jax.profiler.TraceAnnotation("standalone/ssd/draft/prepare_batch"),
                    timing.span("draft.prepare_batch"),
                ):
                    copies = getattr(self, "pending_page_copies", [])
                    page_copy_pairs = None
                    is_decode = all(len(ids) == 1 for ids in inputs)
                    with (
                        jax.profiler.TraceAnnotation("standalone/ssd/draft/copy_kv"),
                        timing.span("draft.copy_kv"),
                    ):
                        if copies:
                            from jax._src.lib import xla_client as _xc

                            copy_started = time.perf_counter()
                            token_buckets, bs_buckets, _ = self.draft.get_precompile_paddings()
                            if is_decode:
                                draft_bs_bucket, _ = pad_to_bucket(len(nodes), bs_buckets)
                            else:
                                num_tokens, _ = pad_to_bucket(
                                    sum(len(ids) for ids in inputs), token_buckets
                                )
                                draft_bs_bucket, _ = pad_to_bucket(
                                    min(num_tokens, bs_buckets[-1]), bs_buckets
                                )
                            # Pin page_copy_pairs to the Draft bs_bucket (1 shape per
                            # bs_bucket) instead of independent power-of-2 len(copies)
                            # to eliminate O(bs_buckets * copy_buckets) recompilations.
                            bucket = (
                                draft_bs_bucket
                                if len(copies) <= draft_bs_bucket
                                else (1 << (len(copies) - 1).bit_length())
                            )
                            pairs = np.asarray(copies, dtype=np.int32)
                            pairs = pairs[np.argsort(pairs[:, 1], kind="stable")]
                            padded = np.pad(
                                pairs,
                                ((0, bucket - len(pairs)), (0, 0)),
                                constant_values=0,
                            )
                            pairs_host = np.ascontiguousarray(padded.T)
                            sharding = getattr(self.draft, "_ssd_page_copy_sharding", None)
                            if sharding is None:
                                sharding = self.draft._ssd_page_copy_sharding = NamedSharding(
                                    self.draft.mesh, P()
                                )
                            fast_metas = getattr(self.draft, "_ssd_page_copy_put_metas", None)
                            if fast_metas is None:
                                fast_metas = self.draft._ssd_page_copy_put_metas = {}
                            fast_meta = fast_metas.get(pairs_host.shape)
                            if fast_meta is not None:
                                aval, devs, n_devs = fast_meta
                                page_copy_pairs = _xc.batched_device_put(
                                    aval, sharding, [pairs_host] * n_devs, devs
                                )
                            else:
                                page_copy_pairs = jax.device_put(pairs_host, sharding)
                                if len(self.draft.mesh.local_devices) == self.draft.mesh.size:
                                    devs = list(self.draft.mesh.local_devices)
                                    fast_metas[pairs_host.shape] = (
                                        page_copy_pairs.aval,
                                        devs,
                                        len(devs),
                                    )
                            self.stats["draft_copied_tail_pages"] += len(copies)
                            self.stats["draft_private_copy_dispatch_us"] += int(
                                (time.perf_counter() - copy_started) * 1e6
                            )
                            self.stats["draft_private_copy_batches"] += 1
                            copies.clear()
                    reserve_started = time.perf_counter()
                    slots = self.draft_kv.allocate(nodes, inputs)
                    self.stats["draft_kv_reserve_us"] += int(
                        (time.perf_counter() - reserve_started) * 1e6
                    )
                    self.stats["draft_kv_reserve_calls"] += 1
                    if slots is None and deferred_dead:
                        self.draft_kv.free_many(deferred_dead)
                        deferred_dead = None
                        slots = self.draft_kv.allocate(nodes, inputs)
                    if slots is None:
                        raise RuntimeError("Draft KV exhausted")
                    rows = np.array([node.req_pool_idx for node in nodes], dtype=np.int32)
                    direct_packed = None
                    if is_decode:
                        cache = getattr(self.draft, "_standalone_verify_metadata_cache", None)
                        if cache is not None:
                            direct_packed = cache.prepare_packed_target_direct(
                                self.draft,
                                rows,
                                starts,
                                np.ones(len(rows), dtype=np.int32),
                                inputs,
                                slots,
                                None,
                            )
                    work = _worker_batch(
                        self.draft,
                        0,
                        rows,
                        starts,
                        inputs,
                        slots,
                        decode=is_decode,
                        allocated_ends=[len(node.processed) for node in nodes],
                        skip_cache_loc=direct_packed is not None,
                    )
                use_multistep = False
                ms_steps = 0
                if (
                    self.mode == "ssd"
                    and is_decode
                    and direct_packed is not None
                    and not urgent_active
                    and _predict_step_async is _DEFAULT_PREDICT_STEP_ASYNC
                    and self.draft_tokens >= 2
                    and all(
                        node is not state.active and node.stream.ahead == 0 and end == position
                        for _, state, node, end, position in selected
                    )
                ):
                    _, bs_buckets, _ = self.draft.get_precompile_paddings()
                    ms_bucket, _ = pad_to_bucket(len(nodes), bs_buckets)
                    cand_steps = self._candidate_limit(selected[0][1], selected[0][2])
                    page_size = self.draft_allocator.page_size
                    if (
                        ms_bucket in (4, 8, 16)
                        and cand_steps >= 2
                        and page_size > 1
                        and all(
                            self._candidate_limit(st, nd) == cand_steps
                            for _, st, nd, _, _ in selected
                        )
                        and all(
                            int(s) > 0
                            and (int(s) + cand_steps - 1) // page_size == (int(s) - 1) // page_size
                            and int(s) + cand_steps < self.draft.max_req_len
                            for s in starts
                        )
                    ):
                        use_multistep = True
                        ms_steps = cand_steps
                if use_multistep:
                    # Pre-write the remaining contiguous intra-page KV slots for steps 1..ms_steps-1.
                    for idx, (row_i, s_i) in enumerate(zip(rows, starts, strict=True)):
                        slot0 = int(slots[idx])
                        self.draft_pool.write(
                            (int(row_i), slice(int(s_i) + 1, int(s_i) + ms_steps)),
                            np.arange(slot0 + 1, slot0 + ms_steps, dtype=np.int32),
                        )
                    self._run_multistep_cohort(
                        selected,
                        inputs,
                        direct_packed,
                        num_steps=ms_steps,
                        page_copy_pairs=page_copy_pairs,
                        deferred_dead=deferred_dead,
                    )
                else:
                    self._run_split_steps(
                        selected,
                        work,
                        page_copy_pairs=page_copy_pairs,
                        deferred_dead=deferred_dead,
                        direct_packed=direct_packed,
                    )
            except Exception:
                if deferred_dead:
                    self.draft_kv.free_many(deferred_dead)
                logger.exception("SSD draft batch failed")
                with self.condition:
                    for node in nodes:
                        node.failed = True
                    self.stats["draft_failures"] += 1
                    self.condition.notify_all()
                    failed = [
                        (request_key, state.round_id)
                        for request_key, state, node, _end, _position in selected
                        if self.requests.get(request_key) is state and node is state.active
                    ]
                for request_key, round_id in failed:
                    self.publish(request_key, round_id, (), False, True)

    def _accept_step(self, selected, predictions, misses, started) -> None:
        with jax.profiler.TraceAnnotation("standalone/ssd/draft/accept_predictions"):
            publications = []
            branch_publications = []
            with self.condition:
                for (request_key, state, node, end, position), tokens in zip(selected, predictions):
                    current = self.requests.get(request_key)
                    if current is not state:
                        self.stats["draft_discarded"] += 1
                        continue
                    node.predictions[end] = tuple(int(token) for token in tokens)
                    if end == position:
                        if node.stream.publish(0, position, int(tokens[0])):
                            self.stats["draft_published"] += 1
                        else:
                            self.stats["draft_discarded"] += 1
                    if node in state.retained_nodes:
                        # This future belongs to the previous logical round.
                        # Its KV/result must be drained, but it cannot publish
                        # candidates under the new Target round.
                        continue
                    if node not in state.nodes():
                        self.stats["draft_discarded"] += 1
                        if not state.rebase_inflight(node):
                            continue
                        self.stats["draft_rebased_inflight"] += 1
                        node = state.active
                    if end == position and node is state.active and not node.external_candidates:
                        if state.repair_started_at is not None:
                            # The active path produced its first candidate after
                            # the outcome left it empty: outcome-to-ready latency.
                            self.stats["active_repair_ready_us"] += int(
                                (time.perf_counter() - state.repair_started_at) * 1e6
                            )
                            self.stats["active_repair_ready_count"] += 1
                            state.repair_started_at = None
                        publications.append(
                            (
                                request_key,
                                state.round_id,
                                tuple(islice(node.stream.candidates, self.draft_tokens)),
                            )
                        )
                    elif (
                        end == position
                        and node is not state.active
                        and node.stream.ahead <= self.draft_tokens
                    ):
                        branch_publications.append(
                            (
                                request_key,
                                state.round_id,
                                tuple(node.stream.committed[len(state.active.stream.committed) :]),
                                tuple(islice(node.stream.candidates, self.draft_tokens)),
                            )
                        )
                self.stats["draft_forwards"] += 1
                self.stats["draft_rows"] += len(selected)
                self.stats["draft_max_batch"] = max(self.stats["draft_max_batch"], len(selected))
                self.stats["draft_compile_misses"] += misses
                self.stats["draft_forward_us"] += int((time.perf_counter() - started) * 1e6)
                self.condition.notify_all()
        with jax.profiler.TraceAnnotation("standalone/ssd/draft/publish_candidates"):
            for request_key, round_id, candidates in publications:
                self.publish(request_key, round_id, candidates, False, False)
            for publication in branch_publications:
                self.publish_branch(*publication)
                self.stats["eager_branch_publications"] += 1

    def snapshot(self) -> dict[str, Any]:
        with self.condition:
            return {
                "mode": self.mode,
                "producer_phase": getattr(self, "producer_phase", "serial"),
                **self.stats,
                "draft_device_metadata_reuses": getattr(self.draft, "_ssd_metadata_reuses", 0),
                "draft_device_metadata_rebuilds": getattr(self.draft, "_ssd_metadata_rebuilds", 0),
                "draft_packed_steps": getattr(self.draft, "_ssd_packed_steps", 0),
                "active_requests": len(self.requests),
                "queued_candidates": sum(
                    state.active.stream.ahead for state in self.requests.values()
                ),
            }


class SerialDraftEngine(_DraftEngine):
    mode = "serial"


class SSDDraftEngine(_DraftEngine):
    mode = "ssd"
