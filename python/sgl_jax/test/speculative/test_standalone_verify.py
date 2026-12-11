from types import SimpleNamespace

import jax
import numpy as np
import pytest
from jax.sharding import AxisType, Mesh

from sgl_jax.srt.layers.attention.flashattention_backend import FlashAttention
from sgl_jax.srt.layers.logits_processor import LogitsMetadata
from sgl_jax.srt.model_executor.forward_batch_info import ForwardBatch
from sgl_jax.srt.speculative.standalone_draft_engine import _worker_batch
from sgl_jax.srt.speculative.standalone_verify import (
    VerifyMetadataCache,
    prepare_cached_verify,
)


def worker_and_batch():
    mesh = Mesh(
        np.asarray(jax.devices()[:2]).reshape(1, 2),
        ("data", "tensor"),
        axis_types=(AxisType.Explicit, AxisType.Explicit),
    )
    backend = FlashAttention(8, 2, 8, page_size=4, mesh=mesh)
    runner = SimpleNamespace(
        mesh=mesh,
        attn_backend=backend,
        server_args=SimpleNamespace(enable_lora=False),
        model_config=SimpleNamespace(hf_config=SimpleNamespace(architectures=["Qwen3ForCausalLM"])),
    )
    pool = SimpleNamespace(req_to_token=np.arange(32 * 128).reshape(32, 128))
    worker = SimpleNamespace(
        mesh=mesh,
        model_runner=runner,
        get_memory_pool=lambda: (pool, SimpleNamespace(page_size=4)),
        get_precompile_paddings=lambda: ([4, 8, 16], [1, 2, 4], [128, 256, 512]),
    )
    batch = _worker_batch(
        worker,
        1,
        np.array([2, 5, 7], np.int32),
        np.array([3, 7, 10], np.int32),
        [[10, 11, 12, 13], [20], [30, 31]],
        np.array([259, 260, 261, 262, 647, 906, 907], np.int32),
        verify_buckets=[4, 8, 16],
    )
    return worker, batch


def assert_arrays_equal(actual, expected):
    actual_leaves, actual_tree = jax.tree.flatten(actual)
    expected_leaves, expected_tree = jax.tree.flatten(expected)
    assert actual_tree == expected_tree
    for left, right in zip(actual_leaves, expected_leaves, strict=True):
        np.testing.assert_array_equal(np.asarray(left), np.asarray(right))
        assert left.sharding == right.sharding


def test_cached_verify_matches_standard_metadata_and_elides_unchanged_uploads():
    worker, batch = worker_and_batch()
    cache = VerifyMetadataCache()
    with jax.set_mesh(worker.mesh):
        prepared, attention, logits = cache.prepare(worker, batch)
        expected = worker.model_runner.attn_backend.get_forward_metadata(batch)
        assert_arrays_equal(attention, expected)
        assert_arrays_equal(logits, LogitsMetadata.from_model_worker_batch(batch, worker.mesh))
        ordinary = ForwardBatch.init_new(batch, worker.model_runner)
        forward = prepared.forward_batch
        for field in (
            "input_ids",
            "seq_lens",
            "out_cache_loc",
            "positions",
            "req_pool_indices",
            "extend_prefix_lens",
            "extend_seq_lens",
        ):
            assert_arrays_equal(getattr(forward, field), getattr(ordinary, field))
        assert forward.cache_loc is None
        assert batch.cache_loc is not None
        assert batch.forward_batch is None
        assert forward.seq_lens is attention.seq_lens
        assert forward.extend_seq_lens is logits.extend_seq_lens
        uploads = cache.stats["uploaded_arrays"]
        again, _, _ = cache.prepare(worker, batch)
        assert cache.stats["uploaded_arrays"] == uploads
        assert again.forward_batch.input_ids is forward.input_ids


@pytest.mark.parametrize("change", ["page", "row_order", "length", "width", "tokens"])
def test_cached_verify_refreshes_mutable_fields_without_corrupting_inflight_batch(change):
    worker, batch = worker_and_batch()
    cache = VerifyMetadataCache()
    with jax.set_mesh(worker.mesh):
        old, old_attention, _ = cache.prepare(worker, batch)
        old_seq = np.asarray(old.forward_batch.seq_lens).copy()
        old_pages = np.asarray(old_attention.page_indices).copy()
        uploads = cache.stats["uploaded_arrays"]
        if change == "page":
            batch.cache_loc[0] += 4
        elif change == "row_order":
            for field in ("req_pool_indices", "seq_lens", "extend_seq_lens", "extend_prefix_lens"):
                values = getattr(batch, field)
                values[:2] = values[:2][::-1]
        elif change == "length":
            batch.seq_lens[0] += 4
        elif change == "width":
            batch.extend_seq_lens[:2] = [3, 2]
        else:
            batch.input_ids[0] += 1
        prepared, attention, logits = cache.prepare(worker, batch)
        assert cache.stats["uploaded_arrays"] > uploads
        assert_arrays_equal(attention, worker.model_runner.attn_backend.get_forward_metadata(batch))
        assert_arrays_equal(logits, LogitsMetadata.from_model_worker_batch(batch, worker.mesh))
        np.testing.assert_array_equal(prepared.forward_batch.input_ids, batch.input_ids)
        np.testing.assert_array_equal(old.forward_batch.seq_lens, old_seq)
        np.testing.assert_array_equal(old_attention.page_indices, old_pages)


def test_cached_verify_falls_back_for_lora():
    worker, batch = worker_and_batch()
    worker.model_runner.server_args.enable_lora = True
    prepared, options = prepare_cached_verify(worker, batch)
    assert prepared is batch and options == {}
    assert not hasattr(worker, "_standalone_verify_metadata_cache")


@pytest.mark.parametrize("change", ["none", "page", "row_order", "length", "width", "tokens"])
def test_packed_verify_restores_mutable_metadata_inside_jit(change):
    from sgl_jax.srt.speculative.draft_extend_fused import _unpack_standalone_verify

    worker, batch = worker_and_batch()
    cache = VerifyMetadataCache()
    with jax.set_mesh(worker.mesh):
        old, old_attention, old_logits, old_packed = cache.prepare_packed(worker, batch)
        old_tokens = np.asarray(old.forward_batch.input_ids).copy()
        if change == "page":
            batch.cache_loc[0] += 4
        elif change == "row_order":
            for field in ("req_pool_indices", "seq_lens", "extend_seq_lens", "extend_prefix_lens"):
                values = getattr(batch, field)
                values[:2] = values[:2][::-1]
        elif change == "length":
            batch.seq_lens[0] += 4
            batch.positions += 4
        elif change == "width":
            batch.extend_seq_lens[:2] = [3, 2]
        elif change == "tokens":
            batch.input_ids[0] += 1
            batch.out_cache_loc[0] += 4
        prepared, _, logits, packed = cache.prepare_packed(worker, batch)
        actual, actual_logits = jax.jit(_unpack_standalone_verify)(
            prepared.forward_batch, logits, packed
        )
        expected, expected_attention, expected_logits = VerifyMetadataCache().prepare(worker, batch)
        for field in (
            "input_ids",
            "seq_lens",
            "out_cache_loc",
            "positions",
            "req_pool_indices",
            "extend_prefix_lens",
            "extend_seq_lens",
        ):
            assert_arrays_equal(getattr(actual, field), getattr(expected.forward_batch, field))
        assert_arrays_equal(actual.attn_backend.forward_metadata, expected_attention)
        assert_arrays_equal(actual_logits, expected_logits)
        np.testing.assert_array_equal(old.forward_batch.input_ids, old_tokens)
        assert prepared is old
        assert packed is old_packed if change == "none" else packed is not old_packed


def test_packed_single_row_keeps_explicit_sharding_inside_attention_call():
    from jax.sharding import PartitionSpec as P

    from sgl_jax.srt.speculative.draft_extend_fused import _unpack_standalone_verify

    worker, _ = worker_and_batch()
    batch = _worker_batch(
        worker,
        0,
        np.array([2], np.int32),
        np.array([3], np.int32),
        [[10, 11, 12, 13]],
        np.array([259, 260, 261, 262], np.int32),
        verify_buckets=[4, 8, 16],
    )
    with jax.set_mesh(worker.mesh):
        prepared, _, logits, packed = VerifyMetadataCache().prepare_packed(worker, batch)

        @jax.jit
        def checked(forward, logits, packed):
            actual, _ = _unpack_standalone_verify(forward, logits, packed)
            metadata = actual.attn_backend.forward_metadata
            fields = (actual.seq_lens, metadata.seq_lens, metadata.cu_q_lens, metadata.page_indices)
            return jax.shard_map(
                lambda *values: values,
                mesh=worker.mesh,
                in_specs=(P("data"),) * len(fields),
                out_specs=(P("data"),) * len(fields),
            )(*fields)

        checked(prepared.forward_batch, logits, packed)
