import threading
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from sgl_jax.srt.mem_cache.allocator import (
    PagedTokenToKVPoolAllocator,
    TokenToKVPoolAllocator,
)
from sgl_jax.srt.mem_cache.memory_pool import ReqToTokenPool
from sgl_jax.srt.speculative import external_stream_worker as module
from sgl_jax.srt.speculative.external_stream_kv import DraftKV
from sgl_jax.srt.speculative.external_stream_state import (
    DraftNode,
    DraftRequest,
    DraftStream,
)


def memory(page_size=4):
    pool = ReqToTokenPool(32, 128)
    allocator = (
        TokenToKVPoolAllocator(512, None)
        if page_size == 1
        else PagedTokenToKVPoolAllocator(512, page_size, None, debug_mode=True)
    )
    return pool, allocator, DraftKV(pool, allocator)


@pytest.mark.parametrize("page_size", [1, 4, 8])
def test_shared_pages_private_tail_and_reclamation(page_size):
    pool, allocator, kv = memory(page_size)
    source = DraftNode(DraftStream(list(range(13)), 4))
    assert kv.initialize(source)
    kv.allocate([source], [source.stream.committed])
    children = [DraftNode(DraftStream(list(range(10)) + [90 + i], 4), source) for i in range(2)]
    for child in children:
        assert kv.initialize(child)
        shared = len(child.processed)
        assert shared == 10 // page_size * page_size
        kv.allocate([child], [child.stream.committed[shared:]])
    left = pool.read(children[0].req_pool_idx, 11)
    right = pool.read(children[1].req_pool_idx, 11)
    assert np.array_equal(left[:shared], right[:shared])
    assert not set(left[shared:]) & set(right[shared:])
    kv.free(source)
    assert all(kv.references[int(slot) // page_size] == 2 for slot in left[:shared:page_size])
    for child in children:
        kv.free(child)
    assert not kv.references
    assert allocator.available_size() == 512
    assert pool.available_size() == 32


def test_allocation_failure_preserves_live_prefix():
    pool, allocator, kv = memory()
    node = DraftNode(DraftStream([1], 4))
    kv.initialize(node)
    assert kv.allocate([node], [[1]]) is not None
    before = dict(kv.references)
    assert kv.allocate([node], [[2] * 520]) is None
    assert node.processed == [1]
    assert dict(kv.references) == before
    kv.free(node)
    assert allocator.available_size() == 512


def bare_worker():
    pool, allocator, kv = memory()
    worker = object.__new__(module.ExternalStreamWorker)
    worker.condition = threading.Condition()
    worker.stopping = False
    worker.stats = Counter()
    worker.capacity = 4
    worker.draft_tokens = 3
    worker.prefill_chunk = 32
    worker.draft_batch_limit = 16
    worker.draft_token_limit = worker.max_width = 64
    worker.wait_seconds = 0
    worker.verify_buckets = [1, 2, 4, 8, 16, 32, 64]
    worker.draft_pool, worker.draft_allocator, worker.draft_kv = pool, allocator, kv
    worker.draft = SimpleNamespace(
        max_req_len=128,
        get_memory_pool=lambda: (pool, allocator),
        get_precompile_paddings=lambda: ([1, 4, 16, 64], [1, 4, 16], [128, 512, 2048]),
    )
    worker.requests = {"r": DraftRequest(DraftNode(DraftStream([10], 4)))}
    return worker


@pytest.mark.parametrize("hit", [False, True])
def test_producer_batches_outcomes_and_discards_retired_forward(monkeypatch, hit):
    worker = bare_worker()
    entered, resume = threading.Event(), threading.Event()
    batches = []

    def predict(draft, batch, top_k=1):
        batches.append(batch.real_bs)
        if len(worker.requests["r"].branches) == 4:
            entered.set()
            assert resume.wait(5)
        ends = (
            np.cumsum(batch.extend_seq_lens[: batch.real_bs]) - 1
            if batch.extend_seq_lens is not None
            else np.arange(batch.real_bs)
        )
        tokens = batch.input_ids[ends] + 1
        return np.stack([tokens, tokens + 100], axis=1), 0

    monkeypatch.setattr(module, "_predict_async", predict)
    worker.producer = threading.Thread(target=worker._produce)
    worker.producer.start()
    try:
        assert entered.wait(5), "four outcome branches did not enter a batched forward"
        with worker.condition:
            state = worker.requests["r"]
            assert {key[0] for key in state.branches} == {0, 1, 2, 3}
            old = state.active
            state.pending_outcome = (0, 111) if hit else (0, 99)
            state.commit([111] if hit else [99])
            assert state.active is not old
            assert worker.draft_kv.references  # In-flight KV remains owned.
            resume.set()
            assert worker.condition.wait_for(lambda: worker.stats["draft_discarded"] > 0, timeout=5)
            if hit:
                assert worker.condition.wait_for(lambda: state.active.stream.ahead > 0, timeout=5)
                assert state.active.stream.candidates[0] == 112
            worker.requests.clear()
            worker.condition.notify_all()
    finally:
        resume.set()
        worker.close()
    assert max(batches) >= 4
    assert worker.draft_allocator.available_size() == 512
    assert not worker.draft_kv.references


@pytest.mark.parametrize("accepted", [0, 1, 2, 3])
def test_verify_entrypoint_bonus_and_kv_rollback(monkeypatch, accepted):
    worker = bare_worker()
    worker.target = worker.draft
    worker.eligible = lambda req: True
    state = worker.requests["r"]
    for pos, token in enumerate([11, 12, 13], 1):
        state.active.stream.publish(0, pos, token)
    req = SimpleNamespace(
        rid="r",
        output_ids=[],
        sampling_params=SimpleNamespace(max_new_tokens=20),
        seqlen=1,
        req_pool_idx=None,
    )
    worker.draft_pool.alloc([req])
    anchor = worker.draft_allocator.alloc_extend([0], [1], [-1], 1)
    worker.draft_pool.write((req.req_pool_idx, slice(0, 1)), anchor)
    info = SimpleNamespace(
        reqs=[req],
        seq_lens=np.array([1]),
        seq_lens_sum=1,
        req_pool_indices=np.array([req.req_pool_idx]),
        input_ids=np.array([10]),
    )
    batch = SimpleNamespace(reqs_info=[info])

    def predict(target, work):
        assert list(work.input_ids[:4]) == [10, 11, 12, 13]
        predictions = np.array([11, 12, 13, 90])
        predictions[accepted] = 90
        return predictions, 0

    monkeypatch.setattr(module, "_predict", predict)
    _, outputs, counts, widths, _ = worker.verify(batch)
    assert outputs == [[11, 12, 13][:accepted] + [90]]
    assert counts == [accepted]
    assert list(widths) == [4]
    worker.finish_verify(batch, 0, accepted + 1, accepted, 4, outputs[0])
    assert req.kv_committed_len == accepted + 1
    assert state.pending_outcome == (accepted, 90)
    assert info.seq_lens_sum == accepted + 1


def test_verify_mixed_batch_reserves_bonus_per_request(monkeypatch):
    worker = bare_worker()
    worker.target = worker.draft
    worker.eligible = lambda req: True
    reqs = []
    counts = [3, 1, 0, 2, 3, 3, 1, 2]
    for index, count in enumerate(counts):
        rid = str(index)
        node = DraftNode(DraftStream([10], 4))
        for pos in range(count):
            node.stream.publish(0, pos + 1, 11 + pos)
        worker.requests[rid] = DraftRequest(node)
        reqs.append(
            SimpleNamespace(
                rid=rid,
                output_ids=[],
                sampling_params=SimpleNamespace(max_new_tokens=20),
                seqlen=1,
                req_pool_idx=None,
            )
        )
    pool, allocator = worker.target.get_memory_pool()
    rows = np.array(pool.alloc(reqs))
    anchors = module._allocate(
        pool,
        allocator,
        rows,
        np.zeros(len(rows), dtype=np.int32),
        np.ones(len(rows), dtype=np.int32),
    )
    assert anchors is not None
    info = SimpleNamespace(
        reqs=reqs,
        seq_lens=np.ones(len(reqs), dtype=np.int32),
        seq_lens_sum=len(reqs),
        req_pool_indices=rows,
        input_ids=np.full(len(reqs), 10),
    )
    batch = SimpleNamespace(reqs_info=[info])

    def predict(target, work):
        return work.input_ids + 1, 0

    monkeypatch.setattr(module, "_predict", predict)
    _, outputs, accepted, widths, _ = worker.verify(batch)
    assert accepted == counts
    assert sum(widths) == len(reqs) + sum(counts)
    for i, count in enumerate(counts):
        assert outputs[i] == list(range(11, 12 + count))
        worker.finish_verify(batch, i, count + 1, count, widths[i], outputs[i])
        assert worker.requests[str(i)].pending_outcome == (count, 11 + count)


def test_failed_forward_kv_is_never_inherited():
    pool, allocator, kv = memory()
    node = DraftNode(DraftStream(list(range(13)), 4))
    kv.initialize(node)
    kv.allocate([node], [node.stream.committed])
    node.failed = True
    child = DraftNode(DraftStream(list(range(13)) + [90], 4), source=node)
    kv.initialize(child)
    assert child.processed == []
    kv.free(node)
    kv.free(child)
    assert allocator.available_size() == 512


def test_external_draft_allows_smaller_mesh_and_checks_verify_width(monkeypatch):
    from sgl_jax.srt.server_args import ServerArgs

    monkeypatch.delenv("JAX_PLATFORMS", raising=False)
    args = ServerArgs(
        model_path="target",
        tp_size=4,
        device="tpu",
        device_indexes=[0, 1, 2, 3],
        speculative_draft_device_indexes=[6, 7],
        speculative_algorithm="STANDALONE",
        speculative_draft_model_path="draft",
        attention_backend="fa",
    )
    args.check_external_draft_args()
    args.speculative_draft_device_indexes = [6]
    args.check_external_draft_args()
    args.speculative_draft_device_indexes = [3]
    with pytest.raises(ValueError, match="disjoint"):
        args.check_external_draft_args()
    args.speculative_draft_device_indexes = [6]
    args.speculative_num_draft_tokens = 1
    with pytest.raises(ValueError, match="verify width"):
        args.check_external_draft_args()


@pytest.mark.parametrize("tp_size", [1, 2, 4])
def test_draft_topk_matches_global_ranking_across_vocab_shards(tp_size):
    import jax
    from jax.sharding import NamedSharding
    from jax.sharding import PartitionSpec as P

    if len(jax.devices()) < tp_size:
        pytest.skip("Run with JAX_NUM_CPU_DEVICES=8 for sharded top-k coverage")
    mesh = jax.sharding.Mesh(
        np.array(jax.devices()[:tp_size]).reshape(1, tp_size),
        ("data", "tensor"),
        axis_types=(jax.sharding.AxisType.Explicit,) * 2,
    )
    # Ties across shards must prefer smaller token IDs, matching greedy argmax.
    values = np.array(
        [[3, 8, 1, 8, 8, 2, 0, 8], [0, 1, 2, 3, 4, 5, 6, 7], [5] * 8], dtype=np.float32
    )
    expected = np.argsort(-values, axis=-1, kind="stable")[:, :2]
    with jax.set_mesh(mesh):
        logits = jax.device_put(values, NamedSharding(mesh, P("data", "tensor")))
        compiled = module._draft_topk.lower(logits, mesh, 2).compile()
        np.testing.assert_array_equal(np.asarray(compiled(logits)), expected)


@pytest.mark.parametrize("page_size", [1, 4, 8])
def test_unsubmitted_reservation_can_be_cancelled_at_page_boundary(page_size):
    pool, allocator, kv = memory(page_size)
    node = DraftNode(DraftStream(list(range(page_size)), 4))
    kv.initialize(node)
    kv.allocate([node], [node.stream.committed])
    before = dict(kv.references)
    available = allocator.available_size()
    assert kv.reserve([node], [1]) is not None
    assert node.processed == list(range(page_size))
    kv.cancel([node], [page_size], [1])
    assert dict(kv.references) == before
    assert allocator.available_size() == available
    kv.free(node)
    assert allocator.available_size() == 512


@pytest.mark.parametrize("action", ["continue", "replace", "ngram", "stop", "prepare_error"])
def test_next_metadata_prepared_before_result_collection(monkeypatch, action):
    worker = bare_worker()
    prepared_event = threading.Event()
    release = threading.Event()
    collected = threading.Event()
    original_prepare = worker._prepare_next_decode
    calls = []

    def prepare(selected):
        result = original_prepare(selected)
        if len(calls) == 1:
            assert result is not None
            assert not collected.is_set()
            assert result.work.positions[0] == 1
            assert result.work.seq_lens[0] == 2
            assert len(selected[0][2].processed) == 1
            prepared_event.set()
            if action == "prepare_error":
                result.cancel(worker.draft_kv)
                raise RuntimeError("injected host preparation failure")
        return result

    def submit(draft, batch, top_k=1):
        calls.append(batch)
        ends = (
            np.cumsum(batch.extend_seq_lens[: batch.real_bs]) - 1
            if batch.extend_seq_lens is not None
            else np.arange(batch.real_bs)
        )
        tokens = batch.input_ids[ends] + 1
        return (len(calls), np.stack([tokens, tokens + 100], axis=1)), 0

    def collect(pending):
        call, result = pending
        if call == 1:
            assert prepared_event.is_set(), "result wait happened before metadata preparation"
            assert release.wait(5)
            collected.set()
        return result

    monkeypatch.setattr(worker, "_prepare_next_decode", prepare)
    monkeypatch.setattr(module, "_predict_async", submit)
    monkeypatch.setattr(module.jax, "device_get", collect)
    worker.producer = threading.Thread(target=worker._produce)
    worker.producer.start()
    try:
        assert prepared_event.wait(5)
        with worker.condition:
            if action == "replace":
                worker.requests["r"].commit([99])
            elif action == "ngram":
                worker.requests["r"].active.stream.candidates.extend([70, 71])
            elif action == "stop":
                worker.stopping = True
            release.set()
            if action == "continue":
                assert worker.condition.wait_for(
                    lambda: worker.stats["draft_prepared_reused"] > 0, timeout=5
                )
                assert calls[1].input_ids[0] == 11
            elif action == "replace":
                assert worker.condition.wait_for(
                    lambda: worker.stats["draft_prepared_discarded"] > 0, timeout=5
                )
                assert worker.requests["r"].active.stream.committed == [10, 99]
            elif action == "ngram":
                assert worker.condition.wait_for(
                    lambda: worker.stats["draft_prepared_discarded"] > 0, timeout=5
                )
                assert calls[1].input_ids[0] == 70
            elif action == "prepare_error":
                assert worker.condition.wait_for(
                    lambda: worker.stats["draft_failures"] > 0, timeout=5
                )
                assert collected.is_set()
    finally:
        release.set()
        worker.close()
    assert collected.is_set()
    assert worker.draft_allocator.available_size() == 512
    assert not worker.draft_kv.references


@pytest.mark.parametrize("page_size", [4, 8])
def test_cancel_partial_page_reservation_preserves_existing_page(page_size):
    pool, allocator, kv = memory(page_size)
    node = DraftNode(DraftStream([10], 4))
    kv.initialize(node)
    kv.allocate([node], [[10]])
    references = dict(kv.references)
    assert kv.reserve([node], [1]) is not None
    kv.cancel([node], [1], [1])
    assert dict(kv.references) == references
    assert pool.req_to_token[node.req_pool_idx, 0] != 0
    assert pool.req_to_token[node.req_pool_idx, 1] == 0
    kv.free(node)
    assert allocator.available_size() == 512


def test_next_reservation_pressure_keeps_current_forward_valid():
    worker = bare_worker()
    state = worker.requests["r"]
    node = state.active
    node.stream.committed = [10] * 512
    worker.draft.max_req_len = 1024
    worker.draft_pool.req_to_token = np.zeros((32, 1024), dtype=np.int32)
    assert worker.draft_kv.initialize(node)
    assert worker.draft_kv.allocate([node], [node.stream.committed]) is not None
    assert worker._prepare_next_decode([("r", state, node, 512, 512)]) is None
    assert not node.failed
    assert len(node.processed) == 512
    worker.draft_kv.free(node)
    assert worker.draft_allocator.available_size() == 512
