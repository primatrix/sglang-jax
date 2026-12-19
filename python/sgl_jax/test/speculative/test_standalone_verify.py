import copy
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


@pytest.mark.parametrize("decode,rows", [(False, 3), (True, 3), (True, 1)])
def test_packed_draft_preserves_tokens_kv_and_device_continuations(decode, rows):
    import jax.numpy as jnp
    from flax import nnx

    from sgl_jax.srt.speculative.draft_extend_fused import (
        _build_standalone_draft_step,
        _unpack_standalone_verify,
    )

    class TinyDraft(nnx.Module):
        def __call__(self, forward, pools, logits):
            values = (
                forward.input_ids
                + forward.positions
                + forward.out_cache_loc
                + forward.seq_lens[0]
                + forward.req_pool_indices[0]
                + forward.attn_backend.forward_metadata.page_indices[0]
                + pools[0]
            ) % 17
            if logits.logits_indices is not None:
                values = values.at[logits.logits_indices].get(
                    out_sharding=jax.typeof(values).sharding
                )
            scores = jax.nn.one_hot(values, 17)
            return SimpleNamespace(next_token_logits=scores), pools + 1, None, None

    worker, batch = worker_and_batch()
    if decode:
        batch = _worker_batch(
            worker,
            0,
            np.array([2, 5, 7], np.int32)[:rows],
            np.array([3, 7, 10], np.int32)[:rows],
            [[11], [21], [31]][:rows],
            np.array([259, 647, 906], np.int32)[:rows],
            decode=True,
        )
    with jax.set_mesh(worker.mesh):
        graph, state = nnx.split(TinyDraft())
        leaves, state_tree = jax.tree.flatten(state)
        step = _build_standalone_draft_step(lambda scores: jax.lax.top_k(scores, 2)[1])
        cache = VerifyMetadataCache()
        left, right = jnp.zeros(1, dtype=jnp.int32), jnp.zeros(1, dtype=jnp.int32)
        previous = None
        for change in ("initial", "tokens", "page", "length", "rows", "continuation"):
            if change == "tokens":
                batch.input_ids += 2
                batch.out_cache_loc += 1
            elif change == "page":
                batch.cache_loc[0] += 4
            elif change == "length":
                batch.seq_lens[0] += 4
                batch.positions += 4
            elif change == "rows":
                batch.req_pool_indices[:2] = batch.req_pool_indices[:2][::-1]
            prepared, _, metadata, packed = cache.prepare_packed(worker, batch)
            expected, _, expected_metadata = VerifyMetadataCache().prepare(worker, batch)
            handoff = previous if decode and change == "continuation" else None
            ranked, left, next_decode = step(
                graph, state_tree, leaves, expected.forward_batch, left, expected_metadata, handoff
            )
            actual, right, actual_next = step(
                graph, state_tree, leaves, prepared.forward_batch, right, metadata, handoff, packed
            )
            assert_arrays_equal(actual, ranked)
            assert_arrays_equal(right, left)
            if decode:
                advanced, _ = jax.jit(_unpack_standalone_verify)(
                    prepared.forward_batch, metadata, actual_next
                )
                assert_arrays_equal(
                    (advanced.seq_lens, advanced.positions, advanced.out_cache_loc), next_decode
                )
                # Reuse the device-produced pack after every cohort/page change.
                # No metadata or tokens may make a Host->Device round trip.
                ordinary = copy.copy(expected.forward_batch)
                ordinary.seq_lens, ordinary.positions, ordinary.out_cache_loc = next_decode
                with jax.transfer_guard_host_to_device("disallow_explicit"):
                    continued, left, _ = step(
                        graph, state_tree, leaves, ordinary, left, expected_metadata, ranked
                    )
                    packed_continued, right, _ = step(
                        graph,
                        state_tree,
                        leaves,
                        prepared.forward_batch,
                        right,
                        metadata,
                        actual,
                        actual_next,
                    )
                assert_arrays_equal(packed_continued, continued)
            else:
                assert actual_next is None
            previous = ranked


def test_draft_packed_path_dispatches_current_pack(monkeypatch):
    from sgl_jax.srt.speculative import standalone_draft_engine as engine

    worker, batch = worker_and_batch()
    calls = []

    def dispatch(*args):
        calls.append(args)
        return None, 0

    monkeypatch.setattr(engine, "_dispatch_draft_step", dispatch)
    with jax.set_mesh(worker.mesh):
        engine._predict_step_async(worker, batch)
        batch.input_ids += 1
        engine._predict_step_async(worker, batch)
    assert worker._ssd_packed_steps == 2
    assert calls[0][2] is calls[1][2]
    assert calls[0][-1] is not calls[1][-1]
    np.testing.assert_array_equal(np.asarray(calls[1][-1])[: len(batch.input_ids)], batch.input_ids)


def test_packed_draft_continuation_reuses_device_pack_and_refreshes_mapping(monkeypatch):
    from sgl_jax.srt.speculative import standalone_draft_engine as engine

    worker, _ = worker_and_batch()
    batch = _worker_batch(
        worker,
        0,
        np.array([2], np.int32),
        np.array([4], np.int32),
        [[11]],
        np.array([260], np.int32),
        decode=True,
    )
    calls = []

    def dispatch(*args):
        calls.append(args)
        return None, 0

    monkeypatch.setattr(engine, "_dispatch_draft_step", dispatch)
    with jax.set_mesh(worker.mesh):
        engine._predict_step_async(worker, batch)
        _, _, forward, logits, _, pack = calls[-1]
        ranked = jax.device_put(np.array([[1, 2]], np.int32))
        worker._ssd_step_context = engine._DraftStepContext(batch, forward, logits, ranked, pack)
        with jax.transfer_guard_host_to_device("disallow_explicit"):
            engine._predict_step_async(worker, batch, ranked)
        assert calls[-1][-1] is pack
        assert worker._ssd_packed_steps == 1
        assert worker._ssd_metadata_reuses == 1
        # Crossing to a nonadjacent page must repack even with a token future.
        crossed = copy.copy(batch)
        crossed.cache_loc = batch.cache_loc.copy()
        crossed.cache_loc[0] += 16
        engine._predict_step_async(worker, crossed, ranked)
        assert calls[-1][-1] is not pack
        assert worker._ssd_packed_steps == 2


@pytest.mark.parametrize(
    "rows,starts,inputs",
    [
        ([2], [3], [[11, 12, 13, 14]]),
        ([2], [7], [[11, 12, 13, 14]]),
        ([2, 5, 7], [3, 6, 4], [[11, 12, 13, 14], [21, 22], [31]]),
        ([2, 5], [4, 7], [[11], [21]]),
    ],
)
def test_prepare_packed_target_direct_matches_worker_batch(rows, starts, inputs):
    worker, _ = worker_and_batch()
    pool, _ = worker.get_memory_pool()
    rows_arr = np.array(rows, np.int32)
    starts_arr = np.array(starts, np.int32)
    widths = np.array([len(ids) for ids in inputs], np.int32)
    slots = np.concatenate(
        [
            pool.req_to_token[row, start : start + width]
            for row, start, width in zip(rows_arr, starts_arr, widths, strict=True)
        ]
    )
    verify_buckets = [4, 8, 16]
    cache = VerifyMetadataCache()
    with jax.set_mesh(worker.mesh):
        # Cold template returns None so the caller warms it through _worker_batch.
        assert (
            cache.prepare_packed_target_direct(
                worker, rows_arr, starts_arr, widths, inputs, slots, verify_buckets
            )
            is None
        )
        work = _worker_batch(
            worker,
            0,
            rows_arr,
            starts_arr,
            inputs,
            slots,
            decode=bool(np.all(widths == 1)),
            verify_buckets=verify_buckets,
        )
        warm_prepared, warm_meta, warm_logits, warm_packed = cache.prepare_packed(worker, work)
        direct = cache.prepare_packed_target_direct(
            worker, rows_arr, starts_arr, widths, inputs, slots, verify_buckets
        )
        assert direct is not None
        prepared, meta, logits, packed = direct
        assert prepared is warm_prepared and meta is warm_meta and logits is warm_logits
        assert packed is warm_packed

        # Mutate tokens and lengths; direct packed buffer must match _worker_batch bit-for-bit.
        mutated_inputs = [[tok + 5 for tok in ids] for ids in inputs]
        mutated_starts = starts_arr + 1
        mutated_slots = np.concatenate(
            [
                pool.req_to_token[row, start : start + width]
                for row, start, width in zip(rows_arr, mutated_starts, widths, strict=True)
            ]
        )
        _, _, _, direct_packed = cache.prepare_packed_target_direct(
            worker, rows_arr, mutated_starts, widths, mutated_inputs, mutated_slots, verify_buckets
        )
        ref_work = _worker_batch(
            worker,
            0,
            rows_arr,
            mutated_starts,
            mutated_inputs,
            mutated_slots,
            decode=bool(np.all(widths == 1)),
            verify_buckets=verify_buckets,
        )
        _, _, _, ref_packed = VerifyMetadataCache().prepare_packed(worker, ref_work)
        np.testing.assert_array_equal(np.asarray(direct_packed), np.asarray(ref_packed))


def test_aot_dispatch_target_step_matches_stock_and_skips_recompilation():
    import jax.numpy as jnp
    from flax import nnx

    from sgl_jax.srt.mem_cache.memory_pool import MemoryPools
    from sgl_jax.srt.speculative.draft_extend_fused import _build_standalone_target_step
    from sgl_jax.srt.speculative.standalone_verify import predict_fused_verify

    class TinyTarget(nnx.Module):
        def __init__(self):
            self.bias = nnx.Param(jnp.arange(17, dtype=jnp.float32))

        def __call__(self, forward, pools, logits):
            values = (
                forward.input_ids
                + forward.positions
                + forward.out_cache_loc
                + forward.seq_lens[0]
                + forward.req_pool_indices[0]
                + forward.attn_backend.forward_metadata.page_indices[0]
                + pools.token_to_kv_pool[0]
            ) % 17
            if logits.logits_indices is not None:
                values = values.at[logits.logits_indices].get(
                    out_sharding=jax.typeof(values).sharding
                )
            scores = jax.nn.one_hot(values, 17) + self.bias * 1e-4
            return (
                SimpleNamespace(next_token_logits=scores),
                {"token_to_kv_pool": pools.token_to_kv_pool + 1},
                None,
                None,
            )

    class SimplePool:
        def __init__(self, arr):
            self.arr = arr

        def replace_buffer(self, value):
            self.arr = value

        def __getitem__(self, idx):
            return self.arr[idx]

        def __add__(self, other):
            return self.arr + other

        def tree_flatten(self):
            return (self.arr,), None

        @classmethod
        def tree_unflatten(cls, aux, children):
            return cls(children[0])

    jax.tree_util.register_pytree_node(
        SimplePool, SimplePool.tree_flatten, SimplePool.tree_unflatten
    )

    def make_worker():
        worker, batch = worker_and_batch()
        with jax.set_mesh(worker.mesh):
            model_def, state = nnx.split(TinyTarget())
            leaves, state_def = jax.tree.flatten(state)
            pool = SimplePool(jnp.zeros(1, dtype=jnp.int32))
        worker.model_runner._model_def = model_def
        worker.model_runner._model_state_def = state_def
        worker.model_runner.model_state_leaves = list(leaves)
        worker.model_runner.memory_pools = MemoryPools(token_to_kv_pool=pool)
        return worker, batch

    aot_worker, aot_batch = make_worker()
    stock_worker, stock_batch = make_worker()
    aot_cache, stock_cache = VerifyMetadataCache(), VerifyMetadataCache()
    stock_step = _build_standalone_target_step()

    for step_idx in range(3):
        if step_idx > 0:
            aot_batch.input_ids += 2
            stock_batch.input_ids += 2
        with jax.set_mesh(aot_worker.mesh):
            prepared_a, _, logits_a, packed_a = aot_cache.prepare_packed(aot_worker, aot_batch)
            preds_a, misses_a = predict_fused_verify(aot_worker, prepared_a, logits_a, packed_a)

            prepared_s, _, logits_s, packed_s = stock_cache.prepare_packed(
                stock_worker, stock_batch
            )
            runner_s = stock_worker.model_runner
            preds_s, updates_s = stock_step(
                runner_s._model_def,
                runner_s._model_state_def,
                runner_s.model_state_leaves,
                prepared_s.forward_batch,
                runner_s.memory_pools,
                logits_s,
                packed_s,
            )
            runner_s.memory_pools.replace_all(updates_s)

        np.testing.assert_array_equal(np.asarray(preds_a), np.asarray(preds_s))
        np.testing.assert_array_equal(
            np.asarray(aot_worker.model_runner.memory_pools.token_to_kv_pool.arr),
            np.asarray(stock_worker.model_runner.memory_pools.token_to_kv_pool.arr),
        )
        assert misses_a == (1 if step_idx == 0 else 0)

    assert hasattr(aot_worker._ssd_target_step, "dispatcher")
    assert aot_worker._ssd_target_step.dispatcher._enabled is True
    assert aot_worker._ssd_target_step._cache_size() == 1


def test_allocate_intra_page_fast_path_matches_paged_allocator():
    from sgl_jax.srt.mem_cache.allocator import PagedTokenToKVPoolAllocator
    from sgl_jax.srt.speculative.standalone_draft_engine import _allocate

    class FakePool:
        def __init__(self, rows, max_len):
            self.req_to_token = np.zeros((rows, max_len), dtype=np.int32)

        def write(self, indices, values):
            self.req_to_token[indices] = values

    page_size = 4
    alloc = PagedTokenToKVPoolAllocator(size=32, page_size=page_size, kvcache=None)
    pool = FakePool(4, 16)

    # Initial page allocation for two rows (start=0, width=1) uses alloc_extend.
    init_slots = _allocate(
        pool,
        alloc,
        np.array([0, 1], np.int32),
        np.array([0, 0], np.int32),
        np.array([1, 1], np.int32),
    )
    assert init_slots is not None
    free_before = len(alloc.free_pages[0])

    # Intra-page extend (starts=[1,1], widths=[2,3] -> ends=[3,4]) must skip alloc_extend.
    orig_alloc_extend = alloc.alloc_extend

    def fail_alloc_extend(*args, **kwargs):
        raise AssertionError("alloc_extend should not be called within owned pages")

    alloc.alloc_extend = fail_alloc_extend
    fast_slots = _allocate(
        pool,
        alloc,
        np.array([0, 1], np.int32),
        np.array([1, 1], np.int32),
        np.array([2, 3], np.int32),
    )
    assert len(alloc.free_pages[0]) == free_before
    np.testing.assert_array_equal(fast_slots[:2], [init_slots[0] + 1, init_slots[0] + 2])
    np.testing.assert_array_equal(
        fast_slots[2:], [init_slots[1] + 1, init_slots[1] + 2, init_slots[1] + 3]
    )

    # Crossing a page boundary (row 1 at start=4, width=2) must fall back to alloc_extend.
    alloc.alloc_extend = orig_alloc_extend
    cross_slots = _allocate(
        pool,
        alloc,
        np.array([0, 1], np.int32),
        np.array([3, 4], np.int32),
        np.array([1, 2], np.int32),
    )
    assert cross_slots is not None
    assert len(alloc.free_pages[0]) == free_before - 1
    assert cross_slots[0] == init_slots[0] + 3
    assert cross_slots[2] == cross_slots[1] + 1


def test_verify_invokes_on_submitted_before_device_get_collection(monkeypatch):
    from sgl_jax.srt.mem_cache.allocator import PagedTokenToKVPoolAllocator
    from sgl_jax.srt.speculative import standalone_worker as sw

    events = []
    fake_ids = jax.device_put(np.array([101, 102, 103, 104], dtype=np.int32))

    def fake_predict_async(worker, batch, top_k=1, *, cache_metadata=False):
        events.append("submit")
        return fake_ids, 0

    real_device_get = sw.jax.device_get

    def tracking_device_get(x):
        events.append("device_get")
        return real_device_get(x)

    worker, _ = worker_and_batch()
    alloc = PagedTokenToKVPoolAllocator(size=64, page_size=4, kvcache=None)

    class WritePool:
        def __init__(self, base):
            self.req_to_token = base.req_to_token

        def write(self, indices, values):
            self.req_to_token[indices] = values

    pool = WritePool(worker.get_memory_pool()[0])
    init_page = alloc.alloc_extend([0], [1], [-1], 1)
    pool.write((0, slice(0, 1)), init_page)
    worker.get_memory_pool = lambda: (pool, alloc)

    class StubTransport:
        def send(self, msg):
            pass

        def receive(self, timeout=None):
            return sw.ReadyMessage("ssd", 1)

        def is_alive(self):
            return True

        def close(self):
            pass

    target = worker
    target.model_config = SimpleNamespace(
        hf_config=SimpleNamespace(architectures=["Qwen3ForCausalLM"]),
        vocab_size=256,
    )
    args = SimpleNamespace(
        speculative_standalone_mode="ssd",
        speculative_num_draft_tokens=4,
        speculative_ssd_wait_ms=0.0,
    )
    standalone = sw.StandaloneWorker(
        args, target, SimpleNamespace(get_vocab=lambda: {}), transport=StubTransport()
    )
    try:
        key = sw.RequestKey("c", "r1", 1)
        state = sw._TargetRequest(key, [10], candidates=(101, 102, 103))
        standalone.requests["r1"] = state
        req = SimpleNamespace(
            rid="r1",
            req_pool_idx=0,
            origin_input_ids=[10],
            output_ids=[],
            to_finish=None,
            grammar=None,
            return_logprob=False,
            return_output_logprob_only=False,
            return_hidden_states=False,
            return_routed_experts=False,
            finished=lambda: False,
            sampling_params=SimpleNamespace(
                top_k=1,
                min_new_tokens=0,
                frequency_penalty=0,
                presence_penalty=0,
                repetition_penalty=1,
                logit_bias=None,
                max_new_tokens=16,
            ),
        )
        batch = SimpleNamespace(
            reqs_info=[
                SimpleNamespace(
                    reqs=[req],
                    req_pool_indices=np.array([0], dtype=np.int32),
                    seq_lens=np.array([1], dtype=np.int32),
                    input_ids=np.array([10], dtype=np.int32),
                )
            ]
        )
        monkeypatch.setattr(sw, "_predict_async", fake_predict_async)
        monkeypatch.setattr(sw.jax, "device_get", tracking_device_get)
        result = standalone.verify(batch, on_submitted=lambda: events.append("on_submitted"))
        assert result is not None
        assert events == ["submit", "on_submitted", "device_get"]
    finally:
        standalone.close()


def test_scheduler_defers_ssd_stream_output_until_next_verify_submit(monkeypatch):
    from sgl_jax.srt.managers.scheduler import Scheduler

    events = []

    class DummyScheduler:
        _pending_ssd_postprocess = None
        _flush_pending_ssd_postprocess = Scheduler._flush_pending_ssd_postprocess
        process_batch_result_decode = Scheduler.process_batch_result_decode
        enable_overlap = False
        spec_algorithm = None
        num_generated_tokens = 0
        forward_ct_decode = 0
        server_args = SimpleNamespace(decode_log_interval=100)

        def __init__(self):
            self.token_to_kv_pool_allocator = SimpleNamespace(
                free_group_begin=lambda: events.append("free_begin"),
                free_group_end=lambda: events.append("free_end"),
            )
            self.standalone_worker = SimpleNamespace(
                finish_verify=lambda *a, **kw: events.append("finish_verify"),
            )

        def set_next_batch_sampling_info_done(self, batch):
            pass

        def stream_output(self, reqs, return_logprob, return_output_logprob_only, **kwargs):
            events.append(("stream_output", [r.rid for r in reqs]))

        def log_decode_stats(self, running_batch):
            events.append("log_decode_stats")

    sched = DummyScheduler()
    req = SimpleNamespace(
        rid="r1",
        is_retracted=False,
        output_ids=[],
        return_output_logprob_only=False,
        return_logprob=False,
        grammar=None,
        return_hidden_states=False,
        finished=lambda: False,
        check_finished=lambda: None,
    )
    batch = SimpleNamespace(
        dp_size=1,
        per_dp_bs_size=1,
        return_logprob=False,
        return_output_logprob_only=False,
        reqs_info=[SimpleNamespace(reqs=[req])],
    )
    result = SimpleNamespace(
        bid=1,
        logits_output=None,
        next_token_ids=[[11, 12]],
        cache_miss_count=0,
        standalone_verify=([1], np.array([2], dtype=np.int32)),
    )
    sched.process_batch_result_decode(batch, result)
    assert events == ["free_begin", "finish_verify", "free_end"]
    assert sched._pending_ssd_postprocess is not None
    # Flushing during the next verify submit executes stream_output once.
    sched._flush_pending_ssd_postprocess()
    assert events[-1] == ("stream_output", ["r1"])
    assert sched._pending_ssd_postprocess is None
    # Finished requests must stream synchronously without deferral.
    events.clear()
    req.finished = lambda: True
    sched.maybe_collect_routed_experts = lambda r: None
    sched.tree_cache = None
    from sgl_jax.srt.managers import scheduler_output_processor_mixin as sopm

    monkeypatch.setattr(sopm, "release_kv_cache", lambda *a, **kw: events.append("release_kv"))
    sched.process_batch_result_decode(batch, result)
    assert ("stream_output", ["r1"]) in events
    assert sched._pending_ssd_postprocess is None


def test_update_running_batch_flushes_deferred_ssd_output_before_retract():
    from sgl_jax.srt.managers.scheduler import Scheduler

    events = []

    class DummyScheduler:
        _pending_ssd_postprocess = None
        _flush_pending_ssd_postprocess = Scheduler._flush_pending_ssd_postprocess
        update_running_batch = Scheduler.update_running_batch
        tree_cache = None
        forward_ct = 1
        new_token_ratio = 0.5
        server_args = SimpleNamespace(enable_dp_attention=False)
        standalone_worker = None
        _comm_backend = None

        def _extend_requests_to_queue(self, reqs, is_retracted=False):
            events.append(("requeue", is_retracted))

    sched = DummyScheduler()
    sched._pending_ssd_postprocess = lambda: events.append("flush_deferred_output")

    class DummyBatch:
        reqs_info = [SimpleNamespace(batch_is_full=False)]

        def batch_size(self):
            return 1

        def filter_batch(self):
            pass

        def is_empty(self):
            return False

        def check_decode_mem(self):
            return False

        def retract_decode(self, server_args):
            events.append("retract_decode")
            return [], 0.6, []

        def prepare_for_decode(self):
            events.append("prepare_for_decode")

    sched.update_running_batch(DummyBatch())
    assert events == [
        "flush_deferred_output",
        "retract_decode",
        ("requeue", True),
        "prepare_for_decode",
    ]
    assert sched._pending_ssd_postprocess is None


@pytest.mark.parametrize(
    "acc_len,miss",
    [(0, False), (1, False), (2, False), (3, False), (1, True), (3, True)],
)
def test_overlap_resolve_packed_matches_synchronous_and_masks_miss(acc_len, miss):
    from jax.sharding import NamedSharding
    from jax.sharding import PartitionSpec as P

    from sgl_jax.srt.speculative.draft_extend_fused import (
        _resolve_ssd_overlap_packed,
        _unpack_standalone_verify,
    )
    from sgl_jax.srt.speculative.standalone_verify import prepare_overlap_branch_table

    mesh = Mesh(
        np.asarray(jax.devices()[:2]).reshape(1, 2),
        ("data", "tensor"),
        axis_types=(AxisType.Explicit, AxisType.Explicit),
    )
    page_size = 16
    backend = FlashAttention(8, 2, 8, page_size=page_size, mesh=mesh)
    runner = SimpleNamespace(
        mesh=mesh,
        attn_backend=backend,
        server_args=SimpleNamespace(enable_lora=False),
        model_config=SimpleNamespace(hf_config=SimpleNamespace(architectures=["Qwen3ForCausalLM"])),
    )
    pool = SimpleNamespace(req_to_token=np.arange(32 * 128, dtype=np.int32).reshape(32, 128))
    worker = SimpleNamespace(
        mesh=mesh,
        model_runner=runner,
        get_memory_pool=lambda: (pool, SimpleNamespace(page_size=page_size)),
        get_precompile_paddings=lambda: ([4, 8, 16], [1, 2, 4], [128, 256, 512]),
    )
    row = 2
    s0 = 3  # anchor end; Round N verifies [2, 3, 4, 5], all intra-page for page_size=16
    base_slot = int(pool.req_to_token[row, s0 - 1])
    prev_cands = [11, 12, 13]
    actual_rec = 99 if miss else (80 if acc_len == 0 else (50 + acc_len))
    prev_preds = prev_cands[:acc_len] + [actual_rec] + [0] * (3 - acc_len)
    branches = {(a, 50 + a): (60 + a * 3, 61 + a * 3, 62 + a * 3) for a in range(4)}
    # Include Saguaro Top-3/Top-4 recovery branches at acc_len=0 to verify multi-recovery lookup.
    branches[(0, 70)] = (71, 72, 73)
    branches[(0, 80)] = (81, 82, 83)

    with jax.set_mesh(mesh):
        base_work = _worker_batch(
            worker,
            0,
            np.array([row], np.int32),
            np.array([s0], np.int32),
            [[0, 0, 0, 0]],
            np.arange(base_slot + 1, base_slot + 5, dtype=np.int32),
            verify_buckets=[4, 8, 16],
        )
        cache = VerifyMetadataCache()
        worker._standalone_verify_metadata_cache = cache
        prepared_base, _, logits_base, packed_base = cache.prepare_packed(worker, base_work)
        slot_table = np.arange(base_slot + 1, base_slot + 8, dtype=np.int32)
        table_dev, selected_branches = prepare_overlap_branch_table(
            worker, prev_cands, branches, 3, slot_table
        )
        assert (0, 80) in selected_branches
        prev_preds_dev = jax.device_put(
            np.asarray(prev_preds, dtype=np.int32), NamedSharding(mesh, P("data"))
        )

        @jax.jit
        def resolve_and_unpack(fwd, lgt, p_base, p_prev, tbl):
            patched = _resolve_ssd_overlap_packed(p_base, p_prev, tbl, n=4, bs=1, width=4)
            return _unpack_standalone_verify(fwd, lgt, patched)

        actual_fwd, actual_lgt = resolve_and_unpack(
            prepared_base.forward_batch, logits_base, packed_base, prev_preds_dev, table_dev
        )
        if miss:
            np.testing.assert_array_equal(
                np.asarray(actual_fwd.out_cache_loc)[:4], [-1, -1, -1, -1]
            )
        else:
            exp_start = s0 + acc_len
            exp_slots = np.arange(base_slot + 1 + acc_len, base_slot + 5 + acc_len, dtype=np.int32)
            exp_tokens = [actual_rec, *branches[(acc_len, actual_rec)]]
            exp_work = _worker_batch(
                worker,
                0,
                np.array([row], np.int32),
                np.array([exp_start], np.int32),
                [exp_tokens],
                exp_slots,
                verify_buckets=[4, 8, 16],
            )
            exp_prepared, exp_attn, exp_lgt = VerifyMetadataCache().prepare(worker, exp_work)
            for field in (
                "input_ids",
                "positions",
                "out_cache_loc",
                "seq_lens",
                "req_pool_indices",
                "extend_prefix_lens",
                "extend_seq_lens",
            ):
                assert_arrays_equal(
                    getattr(actual_fwd, field), getattr(exp_prepared.forward_batch, field)
                )
            assert_arrays_equal(actual_fwd.attn_backend.forward_metadata, exp_attn)
            assert_arrays_equal(actual_lgt, exp_lgt)


def test_overlap_verify_step_matches_sync_and_preserves_kv_on_miss():
    import jax.numpy as jnp
    from flax import nnx

    from sgl_jax.srt.mem_cache.memory_pool import MemoryPools
    from sgl_jax.srt.speculative.standalone_verify import (
        predict_fused_verify,
        predict_fused_verify_overlap,
        prepare_overlap_branch_table,
    )

    class KvWritingTarget(nnx.Module):
        def __call__(self, forward, pools, logits):
            kv = pools.token_to_kv_pool.arr
            # Write tokens into KV only at non-negative out_cache_loc slots (matching real KV).
            locs = forward.out_cache_loc
            loc_sharding = jax.typeof(locs).sharding
            valid = locs >= 0
            safe_locs = jnp.where(valid, locs % kv.shape[0], 0)
            old_vals = kv.at[safe_locs].get(out_sharding=loc_sharding)
            written = jnp.where(valid, forward.input_ids + forward.positions, old_vals)
            new_kv = kv.at[safe_locs].set(written, out_sharding=jax.typeof(kv).sharding)
            read_back = new_kv.at[safe_locs].get(out_sharding=loc_sharding)
            values = (forward.input_ids + forward.positions + forward.seq_lens[0] + read_back) % 17
            scores = jax.nn.one_hot(values, 17)
            return (
                SimpleNamespace(next_token_logits=scores),
                {"token_to_kv_pool": new_kv},
                None,
                None,
            )

    class KvPool:
        def __init__(self, arr):
            self.arr = arr

        def replace_buffer(self, value):
            self.arr = value

        def tree_flatten(self):
            return (self.arr,), None

        @classmethod
        def tree_unflatten(cls, aux, children):
            return cls(children[0])

    jax.tree_util.register_pytree_node(KvPool, KvPool.tree_flatten, KvPool.tree_unflatten)

    def make_worker():
        mesh = Mesh(
            np.asarray(jax.devices()[:2]).reshape(1, 2),
            ("data", "tensor"),
            axis_types=(AxisType.Explicit, AxisType.Explicit),
        )
        backend = FlashAttention(8, 2, 8, page_size=16, mesh=mesh)
        runner = SimpleNamespace(
            mesh=mesh,
            attn_backend=backend,
            server_args=SimpleNamespace(enable_lora=False, dp_size=1),
            model_config=SimpleNamespace(
                hf_config=SimpleNamespace(architectures=["Qwen3ForCausalLM"])
            ),
        )
        pool = SimpleNamespace(req_to_token=np.arange(32 * 128, dtype=np.int32).reshape(32, 128))
        worker = SimpleNamespace(
            mesh=mesh,
            model_runner=runner,
            get_memory_pool=lambda: (pool, SimpleNamespace(page_size=16)),
            get_precompile_paddings=lambda: ([4, 8, 16], [1, 2, 4], [128, 256, 512]),
        )
        with jax.set_mesh(mesh):
            model_def, state = nnx.split(KvWritingTarget())
            leaves, state_def = jax.tree.flatten(state)
            kv_pool = KvPool(jnp.zeros(64, dtype=jnp.int32))
        runner._model_def = model_def
        runner._model_state_def = state_def
        runner.model_state_leaves = list(leaves)
        runner.memory_pools = MemoryPools(token_to_kv_pool=kv_pool)
        return worker

    sync_w = make_worker()
    ov_w = make_worker()
    sync_cache, ov_cache = VerifyMetadataCache(), VerifyMetadataCache()
    ov_w._standalone_verify_metadata_cache = ov_cache

    row, s0 = 1, 3
    base_slot = int(sync_w.get_memory_pool()[0].req_to_token[row, s0 - 1])
    round0_tokens = [10, 11, 12, 13]
    round0_slots = np.arange(base_slot, base_slot + 4, dtype=np.int32)

    with jax.set_mesh(sync_w.mesh):
        w0_s = _worker_batch(
            sync_w,
            0,
            np.array([row], np.int32),
            np.array([s0 - 1], np.int32),
            [round0_tokens],
            round0_slots,
            verify_buckets=[4, 8, 16],
        )
        p0_s, _, l0_s, pk0_s = sync_cache.prepare_packed(sync_w, w0_s)
        preds0_s, _ = predict_fused_verify(sync_w, p0_s, l0_s, pk0_s)
        preds0_np = np.asarray(jax.device_get(preds0_s))[:4]

        # Compute actual greedy outcome of Round 0.
        from sgl_jax.srt.speculative.standalone_draft_state import verify_greedy

        emitted0, acc0 = verify_greedy(round0_tokens[1:], preds0_np)
        rec0 = emitted0[acc0]
        branches_hit = {(a, rec0 if a == acc0 else 99): (5, 6, 7) for a in range(4)}

        # Sync Round 1
        w1_s = _worker_batch(
            sync_w,
            0,
            np.array([row], np.int32),
            np.array([s0 + acc0], np.int32),
            [[rec0, 5, 6, 7]],
            np.arange(base_slot + 1 + acc0, base_slot + 5 + acc0, dtype=np.int32),
            verify_buckets=[4, 8, 16],
        )
        p1_s, _, l1_s, pk1_s = sync_cache.prepare_packed(sync_w, w1_s)
        preds1_s, _ = predict_fused_verify(sync_w, p1_s, l1_s, pk1_s)

        # Overlap Round 0 + Round 1 (HIT)
        w0_o = _worker_batch(
            ov_w,
            0,
            np.array([row], np.int32),
            np.array([s0 - 1], np.int32),
            [round0_tokens],
            round0_slots,
            verify_buckets=[4, 8, 16],
        )
        p0_o, _, l0_o, pk0_o = ov_cache.prepare_packed(ov_w, w0_o)
        preds0_o, _ = predict_fused_verify(ov_w, p0_o, l0_o, pk0_o)

        base1_o = ov_cache.prepare_packed_target_direct(
            ov_w,
            np.array([row], np.int32),
            np.array([s0], np.int32),
            np.array([4], np.int32),
            [[0, 0, 0, 0]],
            np.arange(base_slot + 1, base_slot + 5, dtype=np.int32),
            [4, 8, 16],
        )
        assert base1_o is not None
        slot_table = np.arange(base_slot + 1, base_slot + 8, dtype=np.int32)
        tbl_hit, _ = prepare_overlap_branch_table(
            ov_w, round0_tokens[1:], branches_hit, 3, slot_table
        )
        preds1_o, misses1 = predict_fused_verify_overlap(
            ov_w, base1_o[0], base1_o[2], base1_o[3], preds0_o, tbl_hit, width=4
        )
        assert misses1 == 1
        np.testing.assert_array_equal(np.asarray(preds1_o), np.asarray(preds1_s))
        np.testing.assert_array_equal(
            np.asarray(ov_w.model_runner.memory_pools.token_to_kv_pool.arr),
            np.asarray(sync_w.model_runner.memory_pools.token_to_kv_pool.arr),
        )

        # Overlap Branch MISS must leave KV 100% untouched and skip recompilation!
        kv_before_miss = np.asarray(ov_w.model_runner.memory_pools.token_to_kv_pool.arr).copy()
        branches_miss = {(a, (rec0 + 1) % 17): (1, 2, 3) for a in range(4)}
        tbl_miss, _ = prepare_overlap_branch_table(
            ov_w, round0_tokens[1:], branches_miss, 3, slot_table
        )
        _, misses2 = predict_fused_verify_overlap(
            ov_w, base1_o[0], base1_o[2], base1_o[3], preds0_o, tbl_miss, width=4
        )
        assert misses2 == 0
        np.testing.assert_array_equal(
            np.asarray(ov_w.model_runner.memory_pools.token_to_kv_pool.arr), kv_before_miss
        )


def test_standalone_worker_overlap_hit_miss_and_page_boundary():
    import jax.numpy as jnp
    from flax import nnx

    from sgl_jax.srt.mem_cache.allocator import PagedTokenToKVPoolAllocator
    from sgl_jax.srt.mem_cache.memory_pool import MemoryPools
    from sgl_jax.srt.speculative import standalone_worker as sw
    from sgl_jax.srt.speculative.standalone_protocol import BranchCandidateMessage

    class KvTarget(nnx.Module):
        def __call__(self, forward, pools, logits):
            kv = pools.token_to_kv_pool.arr
            locs = forward.out_cache_loc
            loc_sharding = jax.typeof(locs).sharding
            valid = locs >= 0
            safe_locs = jnp.where(valid, locs % kv.shape[0], 0)
            old_vals = kv.at[safe_locs].get(out_sharding=loc_sharding)
            written = jnp.where(valid, forward.input_ids + forward.positions, old_vals)
            new_kv = kv.at[safe_locs].set(written, out_sharding=jax.typeof(kv).sharding)
            # Predict deterministic next token = (input_id + 1) % 17.
            values = (forward.input_ids + 1) % 17
            scores = jax.nn.one_hot(values, 17)
            return (
                SimpleNamespace(next_token_logits=scores),
                {"token_to_kv_pool": new_kv},
                None,
                None,
            )

    class KvPool:
        def __init__(self, arr):
            self.arr = arr

        def replace_buffer(self, value):
            self.arr = value

        def tree_flatten(self):
            return (self.arr,), None

        @classmethod
        def tree_unflatten(cls, aux, children):
            return cls(children[0])

    jax.tree_util.register_pytree_node(KvPool, KvPool.tree_flatten, KvPool.tree_unflatten)

    mesh = Mesh(
        np.asarray(jax.devices()[:2]).reshape(1, 2),
        ("data", "tensor"),
        axis_types=(AxisType.Explicit, AxisType.Explicit),
    )
    page_size = 16
    backend = FlashAttention(8, 2, 8, page_size=page_size, mesh=mesh)
    with jax.set_mesh(mesh):
        model_def, state = nnx.split(KvTarget())
        leaves, state_def = jax.tree.flatten(state)
        kv_pool = KvPool(jnp.zeros(64, dtype=jnp.int32))
    runner = SimpleNamespace(
        mesh=mesh,
        attn_backend=backend,
        server_args=SimpleNamespace(enable_lora=False, dp_size=1),
        model_config=SimpleNamespace(hf_config=SimpleNamespace(architectures=["Qwen3ForCausalLM"])),
        _model_def=model_def,
        _model_state_def=state_def,
        model_state_leaves=list(leaves),
        memory_pools=MemoryPools(token_to_kv_pool=kv_pool),
    )
    alloc = PagedTokenToKVPoolAllocator(size=128, page_size=page_size, kvcache=None)

    class WritePool:
        def __init__(self):
            self.req_to_token = np.zeros((4, 128), dtype=np.int32)

        def write(self, indices, values):
            self.req_to_token[indices] = values

    pool = WritePool()
    init_slot = alloc.alloc_extend([0], [1], [-1], 1)
    pool.write((0, slice(0, 1)), init_slot)
    target = SimpleNamespace(
        mesh=mesh,
        model_runner=runner,
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(architectures=["Qwen3ForCausalLM"]), vocab_size=17
        ),
        max_req_len=128,
        get_memory_pool=lambda: (pool, alloc),
        get_precompile_paddings=lambda: ([4, 8, 16], [1, 2, 4], [128, 256, 512]),
    )

    class StubTransport:
        def send(self, msg):
            pass

        def receive(self, timeout=None):
            return sw.ReadyMessage("ssd", 1)

        def is_alive(self):
            return True

        def close(self):
            pass

    args = SimpleNamespace(
        speculative_standalone_mode="ssd",
        speculative_num_draft_tokens=4,
        speculative_ssd_wait_ms=0.0,
    )
    worker = sw.StandaloneWorker(
        args, target, SimpleNamespace(get_vocab=lambda: {}), transport=StubTransport()
    )
    try:
        key = sw.RequestKey("c", "r1", 1)
        req = SimpleNamespace(
            rid="r1",
            req_pool_idx=0,
            origin_input_ids=[1],
            output_ids=[],
            seqlen=1,
            to_finish=None,
            grammar=None,
            return_logprob=False,
            return_output_logprob_only=False,
            return_hidden_states=False,
            return_routed_experts=False,
            finished=lambda: False,
            sampling_params=SimpleNamespace(
                top_k=1,
                min_new_tokens=0,
                frequency_penalty=0,
                presence_penalty=0,
                repetition_penalty=1,
                logit_bias=None,
                max_new_tokens=64,
            ),
        )
        # Round 0: anchor=1, cands=(2,3,4) -> predicts [2,3,4,5], acc=3, rec=5.
        st = sw._TargetRequest(key, [1], round_id=0, candidates=(2, 3, 4))
        # Pre-populate Round 0's matching branch for Round 1 (outcome=(2,3,4,5) -> cands=(6,7,8)).
        st.receive_branch(BranchCandidateMessage(key, 0, (2, 3, 4, 5), (6, 7, 8)))
        worker.requests["r1"] = st

        def make_batch(anchor, seq_len):
            info = SimpleNamespace(
                reqs=[req],
                req_pool_indices=np.array([0], dtype=np.int32),
                seq_lens=np.array([seq_len], dtype=np.int32),
                seq_lens_sum=seq_len,
                input_ids=np.array([anchor], dtype=np.int32),
            )
            return SimpleNamespace(reqs_info=[info])

        # Warm packed template on Round 0 (synchronous) -> no overlap yet because template was cold.
        b0 = make_batch(1, 1)
        _, out0, acc0, w0, _ = worker.verify(b0)
        assert out0 == [[2, 3, 4, 5]] and acc0 == [3]
        req.output_ids.extend(out0[0])
        worker.finish_verify(b0, 0, 4, 3, int(w0[0]), out0[0])
        worker.commit(req, 0)

        # Round 1: Populate ALL 4 branches for Round 2 (partial branch table must NOT launch!).
        s1 = int(b0.reqs_info[0].seq_lens[0]) + 1
        pool.write(
            (0, slice(s1 - 1, s1)), np.array([int(pool.req_to_token[0, s1 - 2]) + 1], np.int32)
        )
        req.seqlen = s1
        for acc_i, rec_i in ((0, 0), (1, 0), (2, 0), (3, 9)):
            outcome = (6, 7, 8)[:acc_i] + (rec_i,)
            st.receive_branch(BranchCandidateMessage(key, 1, outcome, (10, 11, 12)))
        b1 = make_batch(5, s1)
        _, out1, acc1, w1, _ = worker.verify(b1)
        assert out1 == [[6, 7, 8, 9]] and acc1 == [3]
        # Note: on CPU, prev_ids.is_ready() may already be True synchronously; test explicit launch too.
        req.output_ids.extend(out1[0])
        worker.finish_verify(b1, 0, 4, 3, int(w1[0]), out1[0])
        worker.commit(req, 4)

        # Round 2: Cross-page overlap check! s2=9 -> s2+6=15 (intra-page); s3=13 -> s3+6=19 (crosses page_size=16!).
        # Force _maybe_launch_overlap to see a non-ready future so CPU exercises the full cross-page launch+hit path!
        class DelayedFuture:
            def __init__(self, arr):
                self._arr = arr

            def is_ready(self):
                return False

        s2 = int(b1.reqs_info[0].seq_lens[0]) + 1
        pool.write(
            (0, slice(s2 - 1, s2)), np.array([int(pool.req_to_token[0, s2 - 2]) + 1], np.int32)
        )
        req.seqlen = s2
        # Populate only 3 branches (missing acc_len=3) -> must NOT launch!
        for acc_i in (0, 1, 2):
            outcome = (10, 11, 12)[:acc_i] + (0,)
            st.receive_branch(BranchCandidateMessage(key, 2, outcome, (1, 2, 3)))
        launches_before_partial = worker.stats["ssd_overlap_launches"]
        b2 = make_batch(9, s2)
        _, out2, acc2, w2, _ = worker.verify(b2)
        assert out2 == [[10, 11, 12, 13]] and acc2 == [3]
        assert worker.stats["ssd_overlap_launches"] == launches_before_partial
        req.output_ids.extend(out2[0])
        worker.finish_verify(b2, 0, 4, 3, int(w2[0]), out2[0])
        worker.commit(req, 8)

        # Round 3: s3=13 -> 13+6=19 crosses page_size=16! Verify cross-page overlap allocates & swaps cleanly!
        s3 = int(b2.reqs_info[0].seq_lens[0]) + 1
        pool.write(
            (0, slice(s3 - 1, s3)), np.array([int(pool.req_to_token[0, s3 - 2]) + 1], np.int32)
        )
        req.seqlen = s3
        st.candidates = (14, 15, 16)
        b3 = make_batch(13, s3)
        _, out3, acc3, w3, _ = worker.verify(b3)
        assert out3 == [[14, 15, 16, 0]] and acc3 == [3]
        # Verify cross-page _maybe_launch_overlap with all 4 branches populates extra_page_base and hits on Round 4!
        free_before = alloc.available_size()
        for acc_i, rec_i in ((0, 1), (1, 1), (2, 1), (3, 0)):
            outcome = (14, 15, 16)[:acc_i] + (rec_i,)
            st.receive_branch(BranchCandidateMessage(key, 3, outcome, (1, 2, 3)))
        prev_ids_dev = jax.device_put(np.array([14, 15, 16, 0], dtype=np.int32))
        prev_ids_dev.is_ready = lambda: False  # simulate in-flight TPU future
        worker._maybe_launch_overlap(
            req,
            st,
            [14, 15, 16],
            s3,
            0,
            int(pool.req_to_token[0, s3 - 1]),
            4,
            prev_ids_dev,
            wait_budget_s=0.0,
        )
        assert worker._pending_overlap is not None
        assert worker._pending_overlap.extra_page_base is not None
        assert alloc.available_size() == free_before - page_size
        req.output_ids.extend(out3[0])
        worker.finish_verify(b3, 0, 4, 3, int(w3[0]), out3[0])
        worker.commit(req, 12)

        # Round 4: anchor at index 16 (new page allocated by prepare_for_decode); overlap swaps borrowed page!
        s4 = int(b3.reqs_info[0].seq_lens[0]) + 1
        assert s4 - 1 == page_size
        dummy_new_page = alloc.alloc(page_size)
        assert dummy_new_page is not None
        pool.write((0, slice(s4 - 1, s4)), dummy_new_page[:1])
        req.seqlen = s4
        b4 = make_batch(0, s4)
        _, out4, acc4, w4, _ = worker.verify(b4)
        assert out4 == [[1, 2, 3, 4]] and acc4 == [3]
        assert worker.stats["ssd_overlap_hits"] >= 1
        # Unused dummy_new_page was returned, so only 1 new page total was consumed!
        assert alloc.available_size() == free_before - page_size
    finally:
        worker.close()


def test_bs2_overlap_packed_resolution_both_hit_and_partial_miss():
    import jax.numpy as jnp

    from sgl_jax.srt.speculative.draft_extend_fused import _resolve_ssd_overlap_packed
    from sgl_jax.srt.speculative.standalone_verify import (
        prepare_overlap_branch_table_batch,
    )

    width = 4
    k = width - 1
    n = 8
    bs = 2
    worker = SimpleNamespace(
        mesh=jax.sharding.Mesh(np.array(jax.devices()[:1]).reshape(1, 1), ("data", "tensor"))
    )

    row0_branches = {
        (0, 101): (11, 12, 13),
        (2, 202): (21, 22, 23),
        (3, 303): (31, 32, 33),
    }
    row1_branches = {
        (0, 404): (41, 42, 43),
        (1, 505): (51, 52, 53),
        (3, 606): (61, 62, 63),
    }
    slot0 = np.arange(100, 100 + 2 * width - 1, dtype=np.int32)
    slot1 = np.arange(200, 200 + 2 * width - 1, dtype=np.int32)
    table_dev, selected = prepare_overlap_branch_table_batch(
        worker,
        [[1, 2, 3], [4, 5, 6]],
        [row0_branches, row1_branches],
        k,
        [slot0, slot1],
    )
    assert len(selected) == 2
    assert (2, 202) in selected[0] and (1, 505) in selected[1]

    # Packed base layout: [input_ids(n), positions(n), out_cache_loc(n), seq_lens(bs), req_pool(bs), extend_prefix(bs), extend_seq(bs)]
    base = np.zeros(3 * n + 4 * bs, dtype=np.int32)
    base[n : n + width] = np.arange(10, 10 + width, dtype=np.int32)
    base[n + width : n + 2 * width] = np.arange(20, 20 + width, dtype=np.int32)
    base[2 * n : 3 * n] = 77
    base[3 * n : 3 * n + bs] = [14, 24]  # seq_lens
    base[3 * n + 2 * bs : 3 * n + 3 * bs] = [10, 20]  # extend_prefix_lens
    packed_base = jnp.asarray(base)

    # Case 1: Both rows hit (row 0 hits (2, 202), row 1 hits (1, 505)).
    prev_out = jnp.array([1, 2, 202, 999, 4, 505, 999, 999], dtype=jnp.int32)
    patched = np.asarray(
        _resolve_ssd_overlap_packed(packed_base, prev_out, table_dev, n=n, bs=bs, width=width)
    )
    assert patched[: 2 * width].tolist() == [202, 21, 22, 23, 505, 51, 52, 53]
    assert patched[n : n + 2 * width].tolist() == [12, 13, 14, 15, 21, 22, 23, 24]
    assert patched[2 * n : 2 * n + 2 * width].tolist() == [102, 103, 104, 105, 201, 202, 203, 204]
    assert patched[3 * n : 3 * n + bs].tolist() == [16, 25]
    assert patched[3 * n + 2 * bs : 3 * n + 3 * bs].tolist() == [12, 21]

    # Case 2: Row 0 hits (2, 202) but row 1 misses (1, 999) -> ALL rows masked to -1!
    prev_out_miss = jnp.array([1, 2, 202, 999, 4, 999, 999, 999], dtype=jnp.int32)
    patched_miss = np.asarray(
        _resolve_ssd_overlap_packed(packed_base, prev_out_miss, table_dev, n=n, bs=bs, width=width)
    )
    assert patched_miss[2 * n : 2 * n + 2 * width].tolist() == [-1] * (2 * width)


def test_pack_static_weights_groups_and_unpacks_bit_exact():
    from jax.sharding import AxisType, Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    from sgl_jax.srt.speculative.draft_extend_fused import _unpack_model_leaves
    from sgl_jax.srt.speculative.standalone_verify import _get_or_pack_static_weights

    mesh = Mesh(
        np.array(jax.devices()[:2]).reshape(1, 2),
        ("data", "tensor"),
        axis_types=(AxisType.Explicit, AxisType.Explicit),
    )
    sh_tp = NamedSharding(mesh, P("tensor", None))
    sh_rep = NamedSharding(mesh, P())

    # Simulate 8 layers x 2 weight types + 1 singleton embed = 17 leaves.
    leaves = []
    for i in range(8):
        leaves.append(jax.device_put(np.full((4, 3), i + 1, dtype=np.float32), sh_tp))
        leaves.append(jax.device_put(np.full((3,), i + 10, dtype=np.float32), sh_rep))
    leaves.append(jax.device_put(np.arange(6, dtype=np.float32).reshape(2, 3), sh_tp))

    worker = SimpleNamespace(model_runner=SimpleNamespace(model_state_leaves=leaves))
    packed, plan = _get_or_pack_static_weights(worker, min_leaves=8, min_group=4)
    assert plan is not None
    # 17 leaves -> 3 packed arrays (2 stacked groups of 8 + 1 singleton).
    assert len(packed) == 3

    with jax.set_mesh(mesh):
        restored = jax.jit(lambda p: _unpack_model_leaves(p, plan))(packed)
    assert len(restored) == len(leaves)
    for orig, got in zip(leaves, restored, strict=True):
        assert got.shape == orig.shape
        assert got.sharding.is_equivalent_to(orig.sharding, orig.ndim)
        np.testing.assert_array_equal(np.asarray(got), np.asarray(orig))
