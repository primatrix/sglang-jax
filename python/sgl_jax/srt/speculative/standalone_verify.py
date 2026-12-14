"""Reuse unchanged SSD Target inputs across verification rounds."""

from __future__ import annotations

import copy
from collections import Counter
from functools import partial

import jax
import numpy as np
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P

from sgl_jax.srt.layers.attention.flashattention_backend import FlashAttention
from sgl_jax.srt.layers.attention.native_backend import NativeAttention
from sgl_jax.srt.speculative import standalone_timing as timing
from sgl_jax.srt.speculative.draft_extend_fused import (
    _make_forward_batch,
    _prepare_device_array,
    _prepare_logits_metadata,
)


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

    def upload(self, value, sharding, name=None):
        if value is None:
            return None
        if name is None or isinstance(value, jax.Array):
            return _prepare_device_array(value, sharding, name)
        if name in ("attention.seq_lens", "logits.extend_seq_lens"):
            name = "forward." + name.split(".", 1)[1]
        host = np.asarray(value)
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
        snapshot = np.array(host, copy=True, order="C")
        snapshot.flags.writeable = False
        # This path is limited to one host owning the entire mesh. Let PJRT
        # distribute the single immutable Host buffer, instead of building an
        # identical callback buffer separately for each local TP device.
        device = jax.device_put(snapshot, sharding)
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
        key = (batch.forward_mode, len(batch.input_ids), len(batch.seq_lens), len(batch.cache_loc))
        template = self.templates.get(key)
        if template is None:
            template = self.templates[key] = self.prepare(worker, batch)
        prepared, metadata, logits = template
        zero_rows = np.zeros_like(batch.seq_lens)
        fields = [
            batch.input_ids,
            batch.positions,
            batch.out_cache_loc,
            batch.seq_lens,
            batch.req_pool_indices,
            zero_rows if batch.extend_prefix_lens is None else batch.extend_prefix_lens,
            zero_rows if batch.extend_seq_lens is None else batch.extend_seq_lens,
        ]
        if not batch.forward_mode.is_decode():
            fields.append(batch.logits_indices)
        fields.append(
            batch.cache_loc[:: worker.model_runner.attn_backend.page_size]
            // worker.model_runner.attn_backend.page_size
        )
        packed = self.upload(
            np.concatenate(fields).astype(np.int32, copy=False),
            NamedSharding(worker.mesh, P("data")),
            "packed_verify",
        )
        return prepared, metadata, logits, packed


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
    from sgl_jax.srt.speculative.draft_extend_fused import (
        _build_standalone_target_step,
        _count_pjit_cpp_cache_miss,
    )

    runner = worker.model_runner
    if not hasattr(worker, "_ssd_target_step"):
        worker._ssd_target_step = _build_standalone_target_step()
    with (
        jax.set_mesh(worker.mesh),
        _count_pjit_cpp_cache_miss() as count,
        timing.span("target.jit_dispatch"),
    ):
        predictions, updates = worker._ssd_target_step(
            runner._model_def,
            runner._model_state_def,
            tuple(runner.model_state_leaves),
            batch.forward_batch,
            runner.memory_pools,
            logits_metadata,
            packed_inputs,
        )
    with timing.span("target.install_kv"):
        runner.memory_pools.replace_all(updates)
    with timing.span("target.prefetch_predictions"):
        predictions.copy_to_host_async()
    return predictions, count()
