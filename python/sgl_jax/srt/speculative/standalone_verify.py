"""Reuse unchanged SSD Target inputs across verification rounds."""

from __future__ import annotations

import copy
from collections import Counter
from functools import partial

import jax
import numpy as np

from sgl_jax.srt.layers.attention.flashattention_backend import FlashAttention
from sgl_jax.srt.layers.attention.native_backend import NativeAttention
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


def prepare_cached_verify(worker, batch):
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
    prepared, attention, logits = cache.prepare(worker, batch)
    return prepared, {"forward_metadata": attention, "logits_metadata": logits}
