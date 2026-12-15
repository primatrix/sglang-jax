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
