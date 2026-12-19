import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from queue import Queue
from types import SimpleNamespace

import numpy as np
import pytest

from sgl_jax.srt.mem_cache.allocator import (
    PagedTokenToKVPoolAllocator,
    TokenToKVPoolAllocator,
)
from sgl_jax.srt.mem_cache.memory_pool import ReqToTokenPool
from sgl_jax.srt.speculative import standalone_draft_engine as module
from sgl_jax.srt.speculative import standalone_worker as standalone_module
from sgl_jax.srt.speculative.standalone_draft_kv import DraftKV
from sgl_jax.srt.speculative.standalone_draft_state import (
    DraftNode,
    DraftRequest,
    DraftStream,
)
from sgl_jax.srt.speculative.standalone_protocol import (
    BranchCandidateMessage,
    CandidateMessage,
    DiscardRequest,
    ErrorMessage,
    OpenRequest,
    OutcomeMessage,
    PlanBatchRequest,
    ReadyMessage,
    RequestKey,
    StoppedMessage,
)
from sgl_jax.srt.speculative.standalone_worker import StandaloneWorker, _TargetRequest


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


@pytest.mark.parametrize("page_size", [1, 4, 8])
def test_draft_kv_truncate_preserves_live_prefix(page_size):
    pool, allocator, kv = memory(page_size)
    node = DraftNode(DraftStream(list(range(page_size + 3)), 4))
    kv.initialize(node)
    kv.allocate([node], [node.stream.committed])
    kv.truncate(node, page_size + 1)
    assert node.processed == list(range(page_size + 1))
    assert np.all(pool.req_to_token[node.req_pool_idx, page_size + 1 : page_size + 3] == 0)
    kv.free(node)
    assert not kv.references
    assert allocator.available_size() == 512
    assert pool.available_size() == 32


def bare_worker(mode="ssd"):
    pool, allocator, kv = memory()
    worker_cls = module.SSDDraftEngine if mode == "ssd" else module.SerialDraftEngine
    worker = object.__new__(worker_cls)
    worker.condition = threading.Condition()
    worker.producer = None
    worker.stopping = False
    worker.stats = Counter()
    worker.capacity = 4
    worker.draft_tokens = 3
    worker.branch_accept_lengths = None
    worker.prefill_chunk = 32
    worker.draft_batch_limit = 16
    worker.draft_token_limit = 64
    worker.publish = lambda *_args: None
    worker.publish_branch = lambda *_args: None
    worker.draft_pool, worker.draft_allocator, worker.draft_kv = pool, allocator, kv
    worker.draft = SimpleNamespace(
        max_req_len=128,
        get_memory_pool=lambda: (pool, allocator),
        get_precompile_paddings=lambda: ([1, 4, 16, 64], [1, 4, 16], [128, 512, 2048]),
    )
    worker.requests = {"r": DraftRequest(DraftNode(DraftStream([10], 4)))}
    return worker


class RecordingTransport:
    def __init__(self):
        self.messages = []

    def send(self, message):
        self.messages.append(message)

    def is_alive(self):
        return True


def bare_verifier():
    engine = bare_worker()
    worker = object.__new__(StandaloneWorker)
    worker.mode = "ssd"
    worker.target = engine.draft
    worker.capacity = 4
    worker.draft_tokens = 3
    worker.wait_seconds = 0
    worker.max_width = 64
    worker.verify_buckets = [1, 2, 4, 8, 16, 32, 64]
    worker.condition = threading.Condition()
    worker.stats = Counter()
    worker.transport = RecordingTransport()
    worker.requests = {
        "r": _TargetRequest(RequestKey("test", "r", 1), [10], candidates=(11, 12, 13))
    }
    return worker, engine


def test_serial_standalone_reuses_prefix_and_rolls_back_rejected_kv(monkeypatch):
    worker = bare_worker("serial")
    available = (
        worker.draft_pool.available_size(),
        worker.draft_allocator.available_size(),
    )
    predictions = iter((11, 12, 13, 14))

    def predict(*_args, **_kwargs):
        return np.array([next(predictions)], dtype=np.int32), 0

    monkeypatch.setattr(module, "_predict", predict)
    state = worker.requests["r"]
    worker._serial_generate_batch([(state, 3)])
    assert list(state.active.stream.candidates) == [11, 12, 13]
    assert state.active.processed == [10, 11, 12]

    worker.commit("r", 0, [11, 99], 1, 99)
    assert state.active.stream.committed == [10, 11, 99]
    assert list(state.active.stream.candidates) == []
    assert state.active.processed == [10, 11]

    worker._serial_generate_batch([(state, 1)])
    assert state.active.processed == [10, 11, 99]
    assert list(state.active.stream.candidates) == [14]
    worker.discard("r")
    assert not worker.draft_kv.references
    assert available == (
        worker.draft_pool.available_size(),
        worker.draft_allocator.available_size(),
    )


def test_serial_forward_failure_cancels_uncommitted_kv(monkeypatch):
    worker = bare_worker("serial")
    state = worker.requests["r"]
    available = worker.draft_allocator.available_size()

    def fail(*_args, **_kwargs):
        raise RuntimeError("injected Draft failure")

    monkeypatch.setattr(module, "_predict", fail)
    with pytest.raises(RuntimeError, match="injected Draft failure"):
        worker._serial_generate_batch([(state, 1)])
    assert state.active.processed == []
    assert worker.draft_allocator.available_size() == available
    assert not worker.draft_kv.references
    worker.discard("r")


@pytest.mark.parametrize("mode", ["serial", "ssd"])
def test_standalone_factory_selects_requested_mode(monkeypatch, mode):
    from sgl_jax.srt.speculative import standalone_worker

    monkeypatch.setattr(
        standalone_worker,
        "StandaloneWorker",
        lambda args, *_rest: args.speculative_standalone_mode,
    )
    args = SimpleNamespace(speculative_standalone_mode=mode)
    assert standalone_worker.create_standalone_worker(args, None, None) == mode


class FakeProcessTransport:
    def __init__(self, mode):
        self.events = Queue()
        self.events.put(ReadyMessage(mode, 1234))
        self.messages = []
        self.alive = True

    def send(self, message):
        self.messages.append(message)

    def receive(self, timeout=None):
        return self.events.get(timeout=timeout)

    def is_alive(self):
        return self.alive

    def close(self):
        self.alive = False
        self.events.put(StoppedMessage())


def test_target_client_exchanges_round_keyed_messages():
    transport = FakeProcessTransport("ssd")
    target = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(architectures=["Qwen3ForCausalLM"]),
            vocab_size=128,
        ),
        get_precompile_paddings=lambda: ([4, 8, 16], [1], [16]),
    )
    args = SimpleNamespace(
        speculative_standalone_mode="ssd",
        speculative_standalone_buffer_tokens=8,
        speculative_num_draft_tokens=4,
        speculative_ssd_wait_ms=0,
    )
    tokenizer = SimpleNamespace(get_vocab=lambda: {str(i): i for i in range(128)})
    worker = StandaloneWorker(args, target, tokenizer, transport=transport)
    params = SimpleNamespace(
        top_k=1,
        min_new_tokens=0,
        frequency_penalty=0,
        presence_penalty=0,
        repetition_penalty=1,
        logit_bias=None,
    )
    req = SimpleNamespace(
        rid="request",
        origin_input_ids=[10],
        output_ids=[],
        sampling_params=params,
        grammar=None,
        return_logprob=False,
        return_output_logprob_only=False,
        return_hidden_states=False,
        return_routed_experts=False,
        to_finish=None,
        finished=lambda: False,
    )
    try:
        worker.open(req)
        opened = transport.messages[-1]
        assert isinstance(opened, OpenRequest)
        transport.events.put(CandidateMessage(opened.key, 0, (11, 12, 13)))
        with worker.condition:
            assert worker.condition.wait_for(
                lambda: worker.requests[req.rid].candidates == (11, 12, 13), timeout=1
            )
            worker.requests[req.rid].pending_outcome = (1, 99)
        req.output_ids.extend([11, 99])
        worker.commit(req, 0)
        outcome = transport.messages[-1]
        assert isinstance(outcome, OutcomeMessage)
        assert outcome.key == opened.key
        assert outcome.round_id == 0
        assert outcome.accepted_length == 1
        assert outcome.recovery_token == 99
        assert worker.requests[req.rid].round_id == 1

        transport.events.put(CandidateMessage(opened.key, 0, (77,)))
        with worker.condition:
            assert worker.condition.wait_for(
                lambda: worker.stats["stale_candidate_messages"] == 1, timeout=1
            )
        transport.events.put(ErrorMessage("GenerateRequest", "injected", key=opened.key))
        with worker.condition:
            assert worker.condition.wait_for(lambda: worker.requests[req.rid].failed, timeout=1)
        worker.discard(req)
        assert isinstance(transport.messages[-1], DiscardRequest)
    finally:
        worker.close()


@pytest.mark.parametrize("accepted", [0, 1, 2, 3])
def test_verify_entrypoint_bonus_and_kv_rollback(monkeypatch, accepted):
    worker, engine = bare_verifier()
    worker.eligible = lambda req: True
    state = worker.requests["r"]
    req = SimpleNamespace(
        rid="r",
        output_ids=[],
        sampling_params=SimpleNamespace(max_new_tokens=20),
        seqlen=1,
        req_pool_idx=None,
        finished=lambda: False,
    )
    engine.draft_pool.alloc([req])
    anchor = engine.draft_allocator.alloc_extend([0], [1], [-1], 1)
    engine.draft_pool.write((req.req_pool_idx, slice(0, 1)), anchor)
    info = SimpleNamespace(
        reqs=[req],
        seq_lens=np.array([1]),
        seq_lens_sum=1,
        req_pool_indices=np.array([req.req_pool_idx]),
        input_ids=np.array([10]),
    )
    batch = SimpleNamespace(reqs_info=[info])

    def predict(target, work, **_kwargs):
        assert list(work.input_ids[:4]) == [10, 11, 12, 13]
        predictions = np.array([11, 12, 13, 90])
        predictions[accepted] = 90
        return predictions, 0

    monkeypatch.setattr(standalone_module, "_predict", predict)
    _, outputs, counts, widths, _ = worker.verify(batch)
    assert outputs == [[11, 12, 13][:accepted] + [90]]
    assert counts == [accepted]
    assert list(widths) == [4]
    req.output_ids.extend(outputs[0])
    worker.finish_verify(batch, 0, accepted + 1, accepted, 4, outputs[0])
    assert req.kv_committed_len == accepted + 1
    assert state.pending_outcome == (accepted, 90)
    assert info.seq_lens_sum == accepted + 1
    early = worker.transport.messages[-1]
    assert isinstance(early, OutcomeMessage)
    assert early.round_id == 0
    assert early.accepted_length == accepted
    assert early.recovery_token == 90
    worker.commit(req, 0)
    assert sum(isinstance(message, OutcomeMessage) for message in worker.transport.messages) == 1


def test_verify_mixed_batch_reserves_bonus_per_request(monkeypatch):
    worker, _engine = bare_verifier()
    worker.eligible = lambda req: True
    worker.requests.clear()
    reqs = []
    counts = [3, 1, 0, 2, 3, 3, 1, 2]
    for index, count in enumerate(counts):
        rid = str(index)
        worker.requests[rid] = _TargetRequest(
            RequestKey("test", rid, 1),
            [10],
            candidates=tuple(11 + pos for pos in range(count)),
        )
        reqs.append(
            SimpleNamespace(
                rid=rid,
                output_ids=[],
                sampling_params=SimpleNamespace(max_new_tokens=count + 1),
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

    def predict(target, work, **_kwargs):
        return work.input_ids + 1, 0

    monkeypatch.setattr(standalone_module, "_predict", predict)
    _, outputs, accepted, widths, _ = worker.verify(batch)
    assert accepted == counts
    assert len(worker.transport.messages) == 1
    plan = worker.transport.messages[0]
    assert isinstance(plan, PlanBatchRequest)
    assert [p.key.rid for p in plan.requests] == [req.rid for req in reqs]
    assert [p.candidates for p in plan.requests] == [
        worker.requests[req.rid].candidates for req in reqs
    ]
    assert sum(widths) == len(reqs) + sum(counts)
    for i, count in enumerate(counts):
        assert outputs[i] == list(range(11, 12 + count))
        worker.finish_verify(batch, i, count + 1, count, widths[i], outputs[i])
        assert worker.requests[str(i)].pending_outcome == (count, 11 + count)


def test_candidate_budget_is_shared_by_depth_not_request_order():
    worker, _engine = bare_verifier()
    worker.max_width = 64
    reqs = [
        SimpleNamespace(
            output_ids=[],
            seqlen=1,
            sampling_params=SimpleNamespace(max_new_tokens=20),
        )
        for _ in range(32)
    ]
    assert worker._candidate_limits(reqs) == [1] * 32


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


def test_standalone_checks_serial_shared_mesh_and_ssd_disjoint_mesh(monkeypatch):
    from sgl_jax.srt.server_args import ServerArgs

    monkeypatch.delenv("JAX_PLATFORMS", raising=False)
    args = ServerArgs(
        model_path="target",
        tp_size=4,
        device="tpu",
        device_indexes=[0, 1, 2, 3],
        speculative_draft_device_indexes=None,
        speculative_algorithm="STANDALONE",
        speculative_draft_model_path="draft",
        attention_backend="fa",
    )
    assert args.uses_standalone_draft()
    assert not args.uses_ssd_standalone()
    args.check_standalone_draft_args()
    assert args.speculative_draft_device_indexes == [0, 1, 2, 3]
    args.speculative_draft_device_indexes = [6, 7]
    with pytest.raises(ValueError, match="share Target devices"):
        args.check_standalone_draft_args()
    args.speculative_standalone_mode = "ssd"
    assert args.uses_ssd_standalone()
    args.speculative_draft_device_indexes = [6]
    args.check_standalone_draft_args()
    args.speculative_draft_device_indexes = [3]
    with pytest.raises(ValueError, match="disjoint"):
        args.check_standalone_draft_args()
    args.speculative_draft_device_indexes = [6]
    args.speculative_num_draft_tokens = 1
    with pytest.raises(ValueError, match="verify width"):
        args.check_standalone_draft_args()
    args.speculative_num_draft_tokens = 4
    args.speculative_ssd_branch_accept_lengths = [2, 3]
    args.check_standalone_draft_args()
    for lengths in ([], [-1], [4], [2, 2]):
        args.speculative_ssd_branch_accept_lengths = lengths
        with pytest.raises(ValueError, match="unique and within"):
            args.check_standalone_draft_args()
    args.speculative_ssd_branch_accept_lengths = None
    args.speculative_draft_device_indexes = None
    with pytest.raises(ValueError, match="disjoint TP mesh"):
        args.check_standalone_draft_args()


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


def test_serial_requests_are_batched_by_depth_with_independent_lengths(monkeypatch):
    worker = bare_worker("serial")
    worker.requests = {str(i): DraftRequest(DraftNode(DraftStream([10 + i], 4))) for i in range(4)}
    batches = []

    def predict(_draft, batch):
        batches.append(batch.real_bs)
        ends = (
            np.cumsum(batch.extend_seq_lens[: batch.real_bs]) - 1
            if batch.extend_seq_lens is not None
            else np.arange(batch.real_bs)
        )
        return batch.input_ids[ends] + 1, 0

    monkeypatch.setattr(module, "_predict", predict)
    result = worker.generate_batch([(str(i), 0, count) for i, count in enumerate([3, 1, 2, 3])])
    assert batches == [4, 3, 2]
    assert result == [
        ((11, 12, 13), False),
        ((12,), False),
        ((13, 14), False),
        ((14, 15, 16), False),
    ]
    assert worker.stats["draft_rows"] == 9
    assert worker.stats["draft_forwards"] == 3
    worker.commit("0", 0, [11, 99], 1, 99)
    assert worker.requests["0"].active.processed == [10, 11]
    assert worker.generate_batch([("0", 1, 1)])[0] == ((100,), False)
    for key in list(worker.requests):
        worker.discard(key)
    assert worker.draft_allocator.available_size() == 512


def test_serial_batch_chunks_prefill_without_publishing_intermediate_tokens(monkeypatch):
    worker = bare_worker("serial")
    worker.prefill_chunk = 2
    worker.requests["r"].active.stream.committed = [10, 20, 30, 40, 50]
    seen = []

    def predict(_draft, batch):
        seen.append(batch.real_input_ids_len)
        return np.array([int(batch.input_ids[batch.real_input_ids_len - 1]) + 1]), 0

    monkeypatch.setattr(module, "_predict", predict)
    assert worker.generate("r", 0, 2) == ((51, 52), False)
    assert seen == [2, 2, 1, 1]
    assert worker.stats["draft_published"] == 2
    worker.discard("r")


def test_ssd_promoted_ready_branch_is_published_without_another_forward():
    worker = bare_worker()
    state = worker.requests["r"]
    branch = DraftNode(DraftStream([10, 99], 4))
    branch.stream.candidates.extend([100, 101, 102])
    state.branches[(0, 99)] = branch
    published = []
    worker.publish = lambda *args: published.append(args)
    worker.commit("r", 0, [99], 0, 99)
    assert published == [("r", 1, (100, 101, 102), False, False)]
    assert worker.stats["branch_candidate_publications"] == 1


def test_ssd_batches_all_request_active_paths_before_branches(monkeypatch):
    worker = bare_worker()
    worker.draft_batch_limit = 2
    worker.requests["s"] = DraftRequest(DraftNode(DraftStream([20], 4)))
    worker.requests["r"].branches[(0, 99)] = DraftNode(DraftStream([10, 99], 4))
    entered, release = threading.Event(), threading.Event()
    first = []

    def predict(_draft, batch, previous=None):
        if not first:
            first.extend(batch.input_ids[: batch.real_bs].tolist())
            entered.set()
            assert release.wait(5)
        return np.tile(np.array([[30, 40]]), (len(batch.seq_lens), 1)), 0

    monkeypatch.setattr(module, "_predict_step_async", predict)
    worker.producer = threading.Thread(target=worker._produce)
    worker.producer.start()
    try:
        assert entered.wait(5)
        assert first == [10, 20]
    finally:
        with worker.condition:
            worker.stopping = True
        release.set()
        worker.close()
    assert worker.draft_allocator.available_size() == 512


def test_serial_draft_precompile_warms_both_paths_and_releases_all_kv(monkeypatch):
    worker = bare_worker("serial")
    worker.draft.get_precompile_paddings = lambda: ([4, 16], [1, 4], [128, 512])
    seen = []

    def predict(_draft, batch, top_k=1):
        seen.append((batch.real_bs, batch.real_input_ids_len, top_k))
        return np.zeros((batch.real_bs, top_k), dtype=np.int32), 0

    monkeypatch.setattr(module, "_predict", predict)
    worker._precompile_draft()
    assert (1, 1, 1) in seen and (4, 4, 1) in seen and (4, 16, 1) in seen
    assert not worker.draft_kv.references
    assert worker.draft_allocator.available_size() == 512
    assert worker.draft_pool.available_size() == 32


def test_serial_transport_sends_one_batched_generation_and_routes_each_result(monkeypatch):
    from sgl_jax.srt.speculative.standalone_protocol import (
        GenerateBatchRequest,
        GenerateRequest,
    )
    from sgl_jax.srt.speculative.standalone_transport import SerialDraftTransport

    transport = object.__new__(SerialDraftTransport)
    transport._engine = bare_worker("serial")
    transport._engine.requests.clear()
    transport._events = Queue()
    transport._keys = {}
    transport._closed = False
    keys = [RequestKey("client", str(i), 1) for i in range(3)]
    for i, key in enumerate(keys):
        transport.send(OpenRequest(key, (10 + i,)))
    batches = []

    def predict(_draft, batch):
        batches.append(batch.real_bs)
        return batch.input_ids[: batch.real_bs] + 1, 0

    monkeypatch.setattr(module, "_predict", predict)
    transport.send(GenerateBatchRequest(tuple(GenerateRequest(key, 0, 2) for key in keys)))
    assert batches == [3, 3]
    for i, key in enumerate(keys):
        result = transport.receive(timeout=1)
        assert result == CandidateMessage(key, 0, (11 + i, 12 + i), complete=True)
    transport.close()


def test_serial_batch_error_notifies_every_waiting_request(monkeypatch):
    from sgl_jax.srt.speculative.standalone_protocol import (
        GenerateBatchRequest,
        GenerateRequest,
    )
    from sgl_jax.srt.speculative.standalone_transport import SerialDraftTransport

    transport = object.__new__(SerialDraftTransport)
    transport._engine = bare_worker("serial")
    transport._engine.requests.clear()
    transport._events = Queue()
    transport._keys = {}
    transport._closed = False
    keys = [RequestKey("client", str(i), 1) for i in range(2)]
    for key in keys:
        transport.send(OpenRequest(key, (10,)))

    def fail(*args, **kwargs):
        raise RuntimeError("injected batched failure")

    monkeypatch.setattr(module, "_predict", fail)
    transport.send(GenerateBatchRequest(tuple(GenerateRequest(key, 0, 3) for key in keys)))
    for key in keys:
        event = transport.receive(timeout=1)
        assert isinstance(event, ErrorMessage) and event.key == key
    assert transport._engine.draft_allocator.available_size() == 512
    transport.close()


@pytest.mark.parametrize("page_size", [4, 8])
def test_tail_copy_preserves_prefix_and_isolates_branch_writes(page_size):
    pool, allocator, kv = memory(page_size)
    data = np.full((512 // page_size + 1, page_size), -1, dtype=np.int32)
    kv.copy_pages = lambda src, dst: data.__setitem__(dst, data[src].copy())
    source = DraftNode(DraftStream(list(range(13)), 4))
    assert kv.initialize(source)
    slots = kv.allocate([source], [source.stream.committed])
    data.reshape(-1)[slots] = source.stream.committed
    children = []
    for token in [90, 91]:
        child = DraftNode(DraftStream(list(range(10)) + [token], 4), source)
        assert kv.initialize(child)
        assert child.processed == list(range(10))
        child_slots = pool.read(child.req_pool_idx, 10)
        np.testing.assert_array_equal(data.reshape(-1)[child_slots], np.arange(10))
        slot = kv.allocate([child], [[token]])
        data.reshape(-1)[slot] = token
        children.append(child)
    for child, token in zip(children, [90, 91]):
        np.testing.assert_array_equal(
            data.reshape(-1)[pool.read(child.req_pool_idx, 11)], list(range(10)) + [token]
        )
    np.testing.assert_array_equal(data.reshape(-1)[slots], np.arange(13))
    for node in [source, *children]:
        kv.free(node)
    assert not kv.references
    assert allocator.available_size() == 512


def test_delayed_candidate_rebase_requires_exact_confirmed_prefix():
    key = RequestKey("client", "rid", 1)
    state = _TargetRequest(key, [10, 11, 12], round_id=2, round_starts={0: 1, 1: 2})
    assert state.receive_candidates(CandidateMessage(key, 0, (11, 12, 13)))
    assert state.candidates == (13,)
    assert not state.receive_candidates(CandidateMessage(key, 0, (11, 99, 13)))
    assert not state.receive_candidates(CandidateMessage(key, 0, (11, 12)))
    assert state.receive_candidates(CandidateMessage(key, 1, (12, 13, 14)))
    assert state.candidates == (13, 14)
    assert state.receive_candidates(CandidateMessage(key, 2, (13,)))
    assert state.candidates == (13, 14)


def test_committed_draft_suffix_survives_node_replacement():
    from collections import deque

    old = DraftNode(DraftStream([10], 4, deque([11, 12, 13])))
    state = DraftRequest(old)
    assert state.commit([11]) == "continuation_hits"
    assert state.active is not old
    assert list(state.active.stream.candidates) == [12, 13]
    assert list(old.stream.candidates) == [11, 12, 13]
    assert state.commit([99]) == "branch_misses"
    assert not state.active.stream.candidates
    assert not state.active.external_candidates


def test_batched_device_page_copy_preserves_source_and_other_pages():
    import jax.numpy as jnp

    buffers = [jnp.arange(8 * 4).reshape(8, 4) + layer * 100 for layer in range(2)]
    expected = [np.asarray(b).copy() for b in buffers]
    for array in expected:
        array[[5, 6]] = array[[1, 2]]
    actual = module._copy_draft_pages(buffers, np.array([1, 2]), np.array([5, 6]))
    for left, right in zip(actual, expected):
        np.testing.assert_array_equal(left, right)


@pytest.mark.parametrize("outcome", [[99], [11]])
def test_split_steps_drain_one_queued_step_before_reusing_kv(monkeypatch, outcome):
    worker = bare_worker()
    entered, resume = threading.Event(), threading.Event()
    queued, drain = threading.Event(), threading.Event()
    batches, collected = [], []
    old = worker.requests["r"].active

    def predict(draft, batch, previous=None):
        number = len(batches) + 1
        batches.append(batch)
        if previous is None:
            ends = (
                np.cumsum(batch.extend_seq_lens[: batch.real_bs]) - 1
                if batch.extend_seq_lens is not None
                else np.arange(batch.real_bs)
            )
            tokens = batch.input_ids[ends] + 1
        else:
            assert previous[0] == number - 1
            tokens = previous[1][:, 0] + 1
        return (number, np.stack([tokens, tokens + 100], axis=1)), 0

    def collect(pending):
        number, result = pending
        if number == 1:
            assert len(batches) == 2, "next step must launch before the first Host wait"
            entered.set()
            assert resume.wait(5)
        elif number == 2:
            queued.set()
            assert drain.wait(5)
        collected.append(number)
        return result

    monkeypatch.setattr(module, "_predict_step_async", predict)
    monkeypatch.setattr(
        module,
        "_gather_draft_ranked",
        lambda pending, rows: (
            pending[0],
            np.where(rows[:, None] >= 0, pending[1][np.maximum(rows, 0)], 0),
        ),
    )
    monkeypatch.setattr(module.jax, "device_get", collect)
    worker.producer = threading.Thread(target=worker._produce)
    worker.producer.start()
    try:
        assert entered.wait(5)
        worker.commit("r", 0, outcome)
        resume.set()
        assert queued.wait(5)
        assert len(batches) == 3, "the fenced cohort may continue while its outcome is pending"
        with worker.condition:
            assert worker.requests["r"].active is old
            assert worker.requests["r"].deferred_outcomes
        assert old.req_pool_idx is not None, "queued work still owns its KV"
        drain.set()
        with worker.condition:
            assert worker.condition.wait_for(
                lambda: worker.requests["r"].active.stream.ahead >= 4, timeout=5
            )
            node = worker.requests["r"].active
            assert list(node.stream.candidates) == list(range(outcome[-1] + 1, outcome[-1] + 5))
            assert node.processed == [10, *outcome, *list(node.stream.candidates)[:3]]
            assert worker.stats["draft_discarded"] == 0
    finally:
        resume.set()
        drain.set()
        worker.close()
    assert collected[:2] == [1, 2]
    assert worker.draft_allocator.available_size() == 512
    assert not worker.draft_kv.references


def test_tail_copy_allocation_failure_can_retry_without_reference_leak():
    pool, allocator, kv = memory(4)
    kv.copy_pages = lambda src, dst: None
    source = DraftNode(DraftStream([10, 11, 12], 4))
    kv.initialize(source)
    kv.allocate([source], [[10, 11, 12]])
    occupied = allocator.alloc(508)
    before = dict(kv.references)
    child = DraftNode(DraftStream([10, 11, 99], 4), source)
    assert not kv.initialize(child)
    assert child.req_pool_idx is None and not child.processed
    assert child.source is source
    assert dict(kv.references) == before
    allocator.free(occupied)
    assert kv.initialize(child)
    assert child.processed == [10, 11]
    kv.free(source)
    kv.free(child)
    assert not kv.references
    assert allocator.available_size() == 512
    assert pool.available_size() == 32


def test_device_page_copy_with_explicit_tp_sharding():
    import jax
    from jax.sharding import AxisType, Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    mesh = Mesh(
        np.array(jax.devices()).reshape(1, -1),
        ("data", "tensor"),
        axis_types=(AxisType.Explicit, AxisType.Explicit),
    )
    sharding = NamedSharding(mesh, P("data", None, "tensor", None, None))
    original = np.arange(8 * 4 * 8 * 2 * 2, dtype=np.float32).reshape(8, 4, 8, 2, 2)
    expected = original.copy()
    expected[[5, 6]] = original[[1, 2]]
    with jax.set_mesh(mesh):
        buffer = jax.device_put(original, sharding)
        copied = module._copy_draft_pages([buffer], np.array([1, 2]), np.array([5, 6]))[0]
    assert copied.sharding == sharding
    np.testing.assert_array_equal(copied, expected)


def test_target_promotes_eager_branch_without_draft_round_trip():
    worker, _ = bare_verifier()
    state = worker.requests["r"]
    assert state.receive_branch(BranchCandidateMessage(state.key, 0, (11, 99), (100, 101, 102)))
    assert state.candidates == (11, 12, 13)
    req = SimpleNamespace(rid="r", output_ids=[11, 99], finished=lambda: False)
    worker.commit(req, 0)
    assert state.round_id == 1
    assert state.candidates == (100, 101, 102)
    assert worker.stats["eager_branch_hits"] == 1
    assert not state.branch_candidates
    assert isinstance(worker.transport.messages[-1], OutcomeMessage)


def test_late_branch_requires_exact_outcome_and_new_generation():
    key = RequestKey("client", "request", 1)
    state = _TargetRequest(key, [10, 11, 99, 100], round_id=2, round_starts={0: 1})
    assert not state.receive_branch(BranchCandidateMessage(key, 0, (11, 98), (100, 101)))
    assert state.receive_branch(BranchCandidateMessage(key, 0, (11, 99), (100, 101, 102)))
    assert state.candidates == (101, 102)
    assert not state.receive_branch(BranchCandidateMessage(key, 3, (5,), (6,)))


def test_producer_publishes_branch_before_target_outcome(monkeypatch):
    worker = bare_worker()
    published = []
    event = threading.Event()

    def predict(draft, batch, previous=None):
        if previous is None:
            ends = (
                np.cumsum(batch.extend_seq_lens[: batch.real_bs]) - 1
                if batch.extend_seq_lens is not None
                else np.arange(batch.real_bs)
            )
            tokens = batch.input_ids[ends] + 1
        else:
            tokens = previous[:, 0] + 1
        return np.stack([tokens, tokens + 100], axis=1), 0

    def publish(*args):
        published.append(args)
        event.set()

    worker.publish_branch = publish
    monkeypatch.setattr(module, "_predict_step_async", predict)
    worker.producer = threading.Thread(target=worker._produce)
    worker.producer.start()
    try:
        assert event.wait(5)
        key, round_id, outcome, candidates = published[0]
        assert key == "r" and round_id == 0
        assert worker.requests["r"].round_id == 0
        assert outcome and candidates[0] == outcome[-1] + 1
    finally:
        worker.close()
    assert not worker.draft_kv.references


@pytest.mark.parametrize("page_size", [1, 4, 128])
@pytest.mark.parametrize("outer_group", [False, True])
def test_batch_reclaim_preserves_live_sibling_pages_and_allocator_capacity(page_size, outer_group):
    _, allocator, _ = memory(page_size)
    pool = ReqToTokenPool(32, 512)
    kv = DraftKV(pool, allocator, copy_pages=lambda *_: None)
    prefix = list(range(page_size + 2))
    source = DraftNode(DraftStream(prefix, 4))
    assert kv.initialize(source)
    assert kv.allocate([source], [prefix]) is not None
    siblings = [DraftNode(DraftStream([*prefix, token], 4), source=source) for token in (91, 92)]
    for node in siblings:
        assert kv.initialize(node)
    kept = pool.req_to_token[siblings[1].req_pool_idx, : len(siblings[1].processed)].copy()
    if outer_group:
        allocator.free_group_begin()
    kv.free_many([source, siblings[0]])
    if outer_group:
        assert not allocator.is_not_in_free_group
        allocator.free_group_end()
    np.testing.assert_array_equal(
        pool.req_to_token[siblings[1].req_pool_idx, : len(siblings[1].processed)], kept
    )
    assert all(count == 1 for count in kv.references.values())
    assert allocator.available_size() == 512 - len(kv.references) * page_size
    kv.free_many([siblings[1]])
    assert not kv.references
    assert allocator.available_size() == 512
    assert pool.available_size() == 32
    assert allocator.is_not_in_free_group


@pytest.mark.parametrize("lengths,main_steps", [(None, 4), ((2,), 3), ((2, 3), 4)])
def test_split_step_budgets_and_branch_candidates(monkeypatch, lengths, main_steps):
    worker = bare_worker()
    state = worker.requests["r"]
    state.branch_accept_lengths = lengths
    calls = []

    def predict(draft, batch, previous=None):
        calls.append(batch)
        if previous is None:
            ends = (
                np.cumsum(batch.extend_seq_lens[: batch.real_bs]) - 1
                if batch.extend_seq_lens is not None
                else np.arange(batch.real_bs)
            )
            tokens = batch.input_ids[ends] + 1
        else:
            tokens = previous[:, 0] + 1
        return np.stack([tokens, tokens + 100], axis=1), 0

    def advance(node):
        assert worker.draft_kv.initialize(node)
        start = len(node.processed)
        prefix = node.stream.committed
        inputs = [prefix[start:]]
        slots = worker.draft_kv.allocate([node], inputs)
        batch = module._worker_batch(
            worker.draft,
            0,
            np.array([node.req_pool_idx], np.int32),
            np.array([start], np.int32),
            inputs,
            slots,
            decode=len(inputs[0]) == 1,
        )
        before = len(calls)
        worker._run_split_steps([("r", state, node, len(prefix), len(prefix))], batch)
        return len(calls) - before

    monkeypatch.setattr(module, "_predict_step_async", predict)
    assert advance(state.active) == main_steps
    assert list(state.active.stream.candidates) == list(range(11, 11 + main_steps))
    state.plan([11, 12, 13])
    state.prepare_branches(worker.capacity)
    assert set(key[0] for key in state.branches) == set(range(4) if lengths is None else lengths)
    for (accepted, correction), node in state.branches.items():
        assert advance(node) == main_steps
        assert list(node.stream.candidates) == [correction + i for i in range(1, main_steps + 1)]
        assert node.processed == [
            10,
            *[11, 12, 13][:accepted],
            correction,
            *[correction + i for i in range(1, main_steps)],
        ]
    worker.draft_kv.free_many(state.nodes())
    assert not worker.draft_kv.references
    assert worker.draft_allocator.available_size() == 512


@pytest.mark.parametrize("failure", ["prepare", "submit", "publish", "stop"])
def test_split_step_failure_drains_and_recovers_kv(monkeypatch, failure):
    worker = bare_worker()
    state = worker.requests["r"]
    submitted, drained = [], []
    failed = threading.Event()

    def predict(draft, batch, previous=None):
        if previous is not None and failure == "submit":
            raise RuntimeError("injected next-step submission failure")
        result = np.array([[11 + len(submitted), 111 + len(submitted)]], np.int32)
        submitted.append(result)
        return result, 0

    prepare = worker._prepare_next_decode

    def prepare_next(selected, previous_work=None):
        if failure == "prepare":
            raise RuntimeError("injected next-step preparation failure")
        if failure == "stop":
            with worker.condition:
                worker.stopping = True
        return prepare(selected, previous_work)

    def publish(*args):
        if args[-1]:
            failed.set()
        elif failure == "publish":
            raise RuntimeError("injected candidate publication failure")

    def drain(result):
        drained.append(id(result))
        return result

    monkeypatch.setattr(module, "_predict_step_async", predict)
    monkeypatch.setattr(worker, "_prepare_next_decode", prepare_next)
    monkeypatch.setattr(module.jax, "device_get", drain)
    monkeypatch.setattr(module.jax, "block_until_ready", drain)
    worker.publish = publish
    worker.producer = threading.Thread(target=worker._produce)
    worker.producer.start()
    try:
        if failure == "stop":
            worker.producer.join(5)
            assert not worker.producer.is_alive()
        else:
            assert failed.wait(5)
            assert state.active.failed
    finally:
        worker.close()
    assert set(drained) == {id(result) for result in submitted}
    assert len(submitted) == (2 if failure == "publish" else 1)
    assert not worker.draft_kv.references
    assert worker.draft_allocator.available_size() == 512


def test_mixed_batch_drops_completed_branch_before_main_bonus_step(monkeypatch):
    worker = bare_worker()
    state = worker.requests["r"]
    other = DraftRequest(DraftNode(DraftStream([20], 4)))
    other.branch_accept_lengths = (2,)
    worker.requests["other"] = other
    monkeypatch.setattr(state, "prepare_branches", lambda capacity, **kwargs: 0)
    monkeypatch.setattr(other, "prepare_branches", lambda capacity, **kwargs: 0)
    batches = []
    collected = []

    def predict(draft, batch, previous=None):
        batches.append(tuple(batch.req_pool_indices[: batch.real_bs]))
        if len(batches) == 4:
            assert previous is not None, "the surviving row must continue on its device future"
            assert len(collected) == 2, "launch the compacted batch before collecting step 3"
        if previous is None:
            ends = (
                np.cumsum(batch.extend_seq_lens[: batch.real_bs]) - 1
                if batch.extend_seq_lens is not None
                else np.arange(batch.real_bs)
            )
            tokens = batch.input_ids[ends] + 1
        else:
            tokens = previous[:, 0] + 1
        return np.stack([tokens, tokens + 100], axis=1), 0

    monkeypatch.setattr(module, "_predict_step_async", predict)

    def collect(result):
        collected.append(result)
        return result

    monkeypatch.setattr(module.jax, "device_get", collect)
    worker.producer = threading.Thread(target=worker._produce)
    worker.producer.start()
    try:
        with worker.condition:
            assert worker.condition.wait_for(
                lambda: state.active.stream.ahead == 4 and other.active.stream.ahead == 3,
                timeout=5,
            )
            active_row, other_row = state.active.req_pool_idx, other.active.req_pool_idx
            assert batches == [(active_row, other_row)] * 3 + [(active_row,)]
            assert list(state.active.stream.candidates) == [11, 12, 13, 14]
            assert list(other.active.stream.candidates) == [21, 22, 23]
            assert worker.stats["draft_cohort_compactions"] == 1
    finally:
        worker.close()
    assert not worker.draft_kv.references
    assert worker.draft_allocator.available_size() == 512


@pytest.mark.parametrize("fail_compacted_submit", [False, True])
@pytest.mark.parametrize("repair_needed", [False, True])
def test_retiring_row_prioritizes_repair_or_compacts_survivors(
    monkeypatch, fail_compacted_submit, repair_needed
):
    worker = bare_worker()
    state_a = worker.requests["r"]
    state_b = DraftRequest(DraftNode(DraftStream([20], 4)))
    worker.requests["s"] = state_b
    nodes = [state_a.active, state_b.active]
    for node in nodes:
        assert worker.draft_kv.initialize(node)
    slots = worker.draft_kv.allocate(nodes, [[10], [20]])
    rows = np.array([n.req_pool_idx for n in nodes], np.int32)
    batch = module._worker_batch(
        worker.draft, 0, rows, np.zeros(2, np.int32), [[10], [20]], slots, decode=True
    )
    batches, collected = [], []

    def predict(draft, work, previous=None):
        if len(batches) == 2 and not repair_needed:
            assert work.real_bs == 1
            assert len(collected) == 1, "remaining row should launch before draining step 2"
            if fail_compacted_submit:
                raise RuntimeError("compacted submission failed")
        batches.append(tuple(work.req_pool_indices[: work.real_bs]))
        tokens = work.input_ids if previous is None else np.asarray(previous)[:, 0]
        return np.stack([tokens + 1, tokens + 101], axis=1), 0

    def collect(result):
        collected.append(result)
        if len(collected) == 1:
            if repair_needed:
                worker.commit("r", 0, [99], 0, 99)
            else:
                worker.discard("r")
        return result

    monkeypatch.setattr(module, "_predict_step_async", predict)
    monkeypatch.setattr(module.jax, "device_get", collect)
    selected = [(key, state, state.active, 1, 1) for key, state in worker.requests.items()]
    if repair_needed:
        worker._run_split_steps(selected, batch)
        assert batches == [tuple(rows)] * 4
        assert len(collected) == 4
        assert list(state_b.active.stream.candidates) == [21, 22, 23, 24]
        assert worker.stats["outcomes_fenced"] == 1
        assert len(nodes[0].processed) == 4
    elif fail_compacted_submit:
        with pytest.raises(RuntimeError, match="compacted submission failed"):
            worker._run_split_steps(selected, batch)
        assert len(collected) == 2
        assert len(nodes[1].processed) == 2
        assert worker.draft_pool.req_to_token[nodes[1].req_pool_idx, 2] == 0
    else:
        worker._run_split_steps(selected, batch)
        assert batches == [tuple(rows)] * 2 + [(rows[1],)] * 2
        assert list(state_b.active.stream.candidates) == [21, 22, 23, 24]
        assert state_b.active.processed == [20, 21, 22, 23]
        assert len(nodes[0].processed) == 2
    worker.draft_kv.free_many(nodes)
    assert not worker.draft_kv.references
    assert worker.draft_allocator.available_size() == 512


def draft_bucket_worker(max_rows):
    from sgl_jax.srt.model_executor.compilation_manager import CompilationManager

    worker = bare_worker()
    pool = ReqToTokenPool(80, 4096)
    allocator = PagedTokenToKVPoolAllocator(65536, 128, None, debug_mode=True)
    manager = CompilationManager(
        server_args=SimpleNamespace(
            precompile_bs_paddings=[1, 2, 4, 8, 16, 32, 64],
            precompile_token_paddings=[128, 256, 512, 1024, 2048],
            moe_backend="epmoe",
            enable_static_lora=False,
        ),
        max_padded_batch_size=80,
        max_padded_num_tokens=2048,
        dp_size=1,
        tp_size=4,
        page_size=128,
        max_req_len=4096,
        vocab_size=151936,
    )
    worker.draft.compilation_manager = manager
    worker.draft.max_padded_batch_size = 80
    worker.draft.max_running_requests = 80
    worker.draft.get_precompile_paddings = lambda: (
        manager.token_buckets,
        manager.bs_buckets,
        manager.cache_loc_buckets,
    )
    worker.draft.get_memory_pool = lambda: (pool, allocator)
    worker.draft_pool, worker.draft_allocator = pool, allocator
    worker.draft_kv = DraftKV(pool, allocator)
    worker.prefill_chunk = 256
    module._limit_draft_execution_batch(worker.draft, max_rows)
    return worker


@pytest.mark.parametrize("max_rows", [32, 48, 80, 96])
def test_draft_execution_limit_preserves_ancestor_pool_capacity(max_rows):
    worker = draft_bucket_worker(max_rows)
    tokens, buckets, caches = worker.draft.get_precompile_paddings()
    assert buckets[-1] == min(max_rows, 80)
    assert all(size <= max_rows for size in buckets)
    assert caches == [size * 4096 for size in buckets]
    assert tokens == [128, 256, 512, 1024, 2048]
    assert worker.draft.max_running_requests == 80
    # The execution cap must not prevent retired ancestors from keeping rows.
    owners = [DraftNode(DraftStream([], 4)) for _ in range(80)]
    for owner in owners:
        assert worker.draft_kv.initialize(owner)
    assert worker.draft_pool.available_size() == 0
    worker.draft_kv.free_many(owners)
    assert worker.draft_pool.available_size() == 80


@pytest.mark.parametrize("max_rows,variants", [(3, 7), (32, 11), (48, 12), (80, 13)])
def test_reduced_precompile_covers_reachable_decode_and_extend_shapes(
    monkeypatch, caplog, max_rows, variants
):
    worker = draft_bucket_worker(max_rows)
    warmed = set()

    def shape(batch):
        return (
            batch.forward_mode,
            batch.input_ids.shape,
            batch.seq_lens.shape,
            batch.cache_loc.shape,
        )

    def predict(draft, batch, previous=None):
        assert shape(batch) not in warmed
        warmed.add(shape(batch))
        return np.zeros((len(batch.seq_lens), 2), np.int32), 0

    monkeypatch.setattr(module, "_predict_step_async", predict)
    monkeypatch.setattr(module, "_precompile_draft_compaction", lambda _: 28)
    with caplog.at_level("INFO", logger=module.__name__):
        worker._precompile_draft()
    assert len(warmed) == variants
    assert f"variants={variants}" in caplog.text
    assert "jit_cache_misses=0" in caplog.text
    for rows in range(1, max_rows + 1):
        for width in {1, 2, min(256, 2048 // rows)}:
            tokens = [[10] * width for _ in range(rows)]
            work = module._worker_batch(
                worker.draft,
                0,
                np.arange(rows, dtype=np.int32),
                np.zeros(rows, np.int32),
                tokens,
                np.arange(rows * width, dtype=np.int32),
                decode=width == 1,
            )
            assert shape(work) in warmed, (rows, width)
    assert worker.draft_pool.available_size() == 80
    assert worker.draft_allocator.available_size() == 65536
    assert not worker.draft_kv.references


def test_draft_extend_row_padding_does_not_expand_target_verify():
    worker = draft_bucket_worker(48).draft
    args = (
        worker,
        0,
        np.arange(3, dtype=np.int32),
        np.zeros(3, np.int32),
        [[10, 11], [20, 21], [30, 31]],
        np.arange(6, dtype=np.int32),
    )
    draft = module._worker_batch(*args)
    verify = module._worker_batch(*args, verify_buckets=[4, 8, 16])
    assert draft.seq_lens.shape == (48,)
    assert verify.seq_lens.shape == (4,)
    assert verify.input_ids.shape == (8,)
    np.testing.assert_array_equal(verify.logits_indices, np.arange(8))
    np.testing.assert_array_equal(verify.seq_lens, [2, 2, 2, 0])
    np.testing.assert_array_equal(verify.out_cache_loc, [0, 1, 2, 3, 4, 5, -1, -1])


def device_step_worker(monkeypatch):
    import jax
    from jax.sharding import AxisType, Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    from sgl_jax.srt.layers.attention.flashattention_backend import (
        FlashAttentionMetadata,
    )
    from sgl_jax.srt.mem_cache.memory_pool import MemoryPools
    from sgl_jax.srt.speculative import draft_extend_fused as fused

    mesh = Mesh(
        np.array(jax.devices()).reshape(1, -1),
        ("data", "tensor"),
        axis_types=(AxisType.Explicit, AxisType.Explicit),
    )
    data = NamedSharding(mesh, P("data"))

    @jax.tree_util.register_pytree_node_class
    class Backend:
        page_size = 4

        def __init__(self, metadata=None):
            self.forward_metadata = metadata

        def get_eagle_base_metadata(self, batch):
            return FlashAttentionMetadata(
                page_indices=jax.device_put(batch.cache_loc[::4] // 4, data)
            )

        def tree_flatten(self):
            return (self.forward_metadata,), None

        @classmethod
        def tree_unflatten(cls, aux, children):
            return cls(children[0])

    def model(batch, pools, metadata):
        tokens = batch.input_ids
        if metadata.logits_indices is not None:
            tokens = tokens.at[metadata.logits_indices].get(out_sharding=data)
        logits = jax.nn.one_hot((tokens + 1) % 32, 32)
        logits = jax.sharding.reshard(logits, NamedSharding(mesh, P("data", "tensor")))
        return SimpleNamespace(next_token_logits=logits), {}, None, None

    monkeypatch.setattr(fused.nnx, "merge", lambda *_: model)
    worker = bare_worker()
    worker.draft.mesh = mesh
    worker.draft.model_runner = SimpleNamespace(
        mesh=mesh,
        attn_backend=Backend(),
        _model_def=None,
        _model_state_def=jax.tree.structure(None),
        model_state_leaves=[],
        memory_pools=MemoryPools(),
    )
    return worker


def test_extend_padding_reuses_executable_across_live_cohorts(monkeypatch):
    worker = device_step_worker(monkeypatch)
    for inputs in ([[10, 11, 12]], [[10, 11], [20, 21]]):
        count = sum(map(len, inputs))
        work = module._worker_batch(
            worker.draft,
            0,
            np.arange(len(inputs), dtype=np.int32),
            np.zeros(len(inputs), np.int32),
            inputs,
            np.arange(count, dtype=np.int32),
        )
        assert work.seq_lens.shape == (4,)
        np.testing.assert_array_equal(work.seq_lens[len(inputs) :], 0)
        np.testing.assert_array_equal(work.extend_seq_lens[len(inputs) :], 0)
        np.testing.assert_array_equal(work.out_cache_loc[count:], -1)
        ranked, _ = module._predict_step_async(worker.draft, work)
        np.testing.assert_array_equal(
            np.asarray(ranked)[: len(inputs), 0], [ids[-1] + 1 for ids in inputs]
        )
    assert worker.draft._ssd_step._cache_size() == 1


def test_extend_to_decode_resizes_future_without_changing_live_cohort(monkeypatch):
    worker = device_step_worker(monkeypatch)
    state = worker.requests["r"]
    node = state.active
    node.stream.committed = [10, 11, 12]
    assert worker.draft_kv.initialize(node)
    slots = worker.draft_kv.allocate([node], [node.stream.committed])
    rows = np.array([node.req_pool_idx], np.int32)
    # Warm the ordinary one-row decode. The resized handoff must reuse it.
    decode = module._worker_batch(
        worker.draft, 0, rows, np.array([2]), [[12]], slots[-1:], decode=True
    )
    module.jax.block_until_ready(module._predict_step_async(worker.draft, decode)[0])
    work = module._worker_batch(
        worker.draft, 0, rows, np.array([0]), [node.stream.committed], slots
    )
    assert len(work.seq_lens) == 4
    try:
        worker._run_split_steps([("r", state, node, 3, 3)], work)
        assert list(node.stream.candidates) == [13, 14, 15, 16]
        assert node.processed == [10, 11, 12, 13, 14, 15]
        assert worker.stats["draft_handoff_repaddings"] == 1
        assert worker.stats["draft_cohort_compactions"] == 0
        assert worker.draft._ssd_step._cache_size() == 2  # extend + warmed decode
    finally:
        worker.draft_kv.free(node)
    assert worker.draft_allocator.available_size() == 512


def test_host_seed_and_device_handoff_reuse_the_same_decode_executable(monkeypatch):
    worker = device_step_worker(monkeypatch)

    def batch(start, tokens):
        return module._worker_batch(
            worker.draft,
            0,
            np.array([0, 1], np.int32),
            np.full(2, start, np.int32),
            [[token] for token in tokens],
            np.array([start, 4 + start], np.int32),
            decode=True,
        )

    seed, _ = module._predict_step_async(worker.draft, batch(0, [10, 20]))
    # Keep the future on device: the second launch is not preceded by device_get.
    following, misses = module._predict_step_async(worker.draft, batch(1, [0, 0]), seed)
    assert misses == 0
    assert worker.draft._ssd_step._cache_size() == 1
    np.testing.assert_array_equal(np.asarray(following)[:2, 0], [12, 22])
    repaired, misses = module._predict_step_async(worker.draft, batch(2, [7, 9]))
    assert misses == 0
    assert worker.draft._ssd_step._cache_size() == 1
    np.testing.assert_array_equal(np.asarray(repaired)[:2, 0], [8, 10])


@pytest.mark.parametrize("prefix_length", [1, 3, 4])
def test_stable_decode_has_no_metadata_upload_and_refreshes_crossed_pages(
    monkeypatch, prefix_length
):
    import jax

    worker = device_step_worker(monkeypatch)
    states = [
        DraftRequest(DraftNode(DraftStream([token] * prefix_length, 4))) for token in (10, 20)
    ]
    worker.requests = dict(enumerate(states))
    nodes = [s.active for s in states]
    for node in nodes:
        assert worker.draft_kv.initialize(node)
    if prefix_length > 1:
        worker.draft_kv.allocate(nodes, [n.stream.committed[:-1] for n in nodes])
    slots = worker.draft_kv.allocate(nodes, [[n.stream.committed[-1]] for n in nodes])
    work = module._worker_batch(
        worker.draft,
        0,
        np.array([n.req_pool_idx for n in nodes], np.int32),
        np.full(2, prefix_length - 1, np.int32),
        [[10], [20]],
        slots,
        decode=True,
    )
    # Prevent a newly allocated page from being adjacent to either live tail.
    spacer = DraftNode(DraftStream([99], 4))
    assert worker.draft_kv.initialize(spacer)
    worker.draft_kv.allocate([spacer], [[99]])
    selected = [
        (key, state, state.active, prefix_length, prefix_length)
        for key, state in worker.requests.items()
    ]
    pending, _ = module._predict_step_async(worker.draft, work)
    reuses = 0
    for depth in range(2):
        previous_context = worker.draft._ssd_step_context
        following = worker._prepare_next_decode(selected, work)
        assert following is not None
        reuse = (prefix_length + depth) % 4 != 0
        if reuse:
            assert following.work.cache_loc is work.cache_loc
            # Includes explicit device_put: a future-to-future step must upload
            # neither tokens nor metadata, even with padded rows in this bucket.
            with jax.transfer_guard_host_to_device("disallow_explicit"):
                next_pending, misses = module._predict_step_async(
                    worker.draft, following.work, pending
                )
            reuses += 1
        else:
            assert following.work.cache_loc is not work.cache_loc
            next_pending, misses = module._predict_step_async(worker.draft, following.work, pending)
        assert misses == 0
        assert worker.draft._ssd_step._cache_size() == 1
        context = worker.draft._ssd_step_context
        pages = context.forward.attn_backend.forward_metadata.page_indices
        if reuse:
            assert pages is previous_context.forward.attn_backend.forward_metadata.page_indices
        starts = following.starts
        np.testing.assert_array_equal(context.forward.seq_lens, [*list(starts + 1), 0, 0])
        np.testing.assert_array_equal(context.forward.positions, [*list(starts), 0, 0])
        actual_slots = worker.draft_pool.req_to_token[[n.req_pool_idx for n in nodes], starts]
        np.testing.assert_array_equal(context.forward.out_cache_loc, [*list(actual_slots), -1, -1])
        for node, token in zip(nodes, np.asarray(pending)[:, 0]):
            node.processed.append(int(token))
        worker._accept_step(selected, np.asarray(pending), 0, 0)
        work, selected, pending = following.work, following.selected, next_pending
    np.testing.assert_array_equal(np.asarray(pending)[:2, 0], [13, 23])
    assert worker.draft._ssd_metadata_reuses == reuses
    worker.draft_kv.free_many([*nodes, spacer])
    assert not worker.draft_kv.references
    assert worker.draft_allocator.available_size() == 512


def test_compact_device_tokens_preserves_sharding_padding_and_warmed_shapes(monkeypatch):
    import jax
    from jax.sharding import NamedSharding
    from jax.sharding import PartitionSpec as P

    from sgl_jax.srt.speculative.draft_extend_fused import _count_pjit_cpp_cache_miss

    worker = device_step_worker(monkeypatch)
    # 1,4,16 source/destination combinations, including same-bucket shrinkage.
    assert module._precompile_draft_compaction(worker.draft) == 6
    sharding = NamedSharding(worker.draft.mesh, P("data", None))
    topk = module._DRAFT_TOPK
    ranked = jax.device_put(np.arange(16 * topk, dtype=np.int32).reshape(16, topk), sharding)
    with _count_pjit_cpp_cache_miss() as misses:
        result = module._gather_draft_ranked(ranked, np.array([12, 3, -1, -1], np.int32))
    assert misses() == 0
    np.testing.assert_array_equal(
        result,
        [
            list(range(12 * topk, 13 * topk)),
            list(range(3 * topk, 4 * topk)),
            [0] * topk,
            [0] * topk,
        ],
    )
    assert result.sharding == sharding
    batch = module._worker_batch(
        worker.draft,
        0,
        np.array([0, 1], np.int32),
        np.zeros(2, np.int32),
        [[10], [20]],
        np.array([4, 8], np.int32),
        decode=True,
    )
    module._predict_step_async(worker.draft, batch)
    prediction, model_misses = module._predict_step_async(worker.draft, batch, result)
    assert model_misses == 0
    assert worker.draft._ssd_step._cache_size() == 1
    np.testing.assert_array_equal(
        np.asarray(prediction)[:2, 0], [(12 * topk + 1) % 32, (3 * topk + 1) % 32]
    )


def test_plan_batch_preserves_round_validation():
    worker = bare_worker()
    worker.requests["second"] = DraftRequest(DraftNode(DraftStream([20], 4)))
    worker.requests["second"].round_id = 1
    worker.plan_batch([("r", 0, [11, 12]), ("second", 0, [21]), ("missing", 0, [30])])
    assert worker.requests["r"].window == (11, 12)
    assert worker.requests["second"].window is None
    worker.plan_batch([("second", 1, [22])])
    assert worker.requests["second"].window == (22,)


class ObservedCondition(threading.Condition):
    def __init__(self):
        super().__init__()
        self.waits = Queue()

    def wait(self, timeout=None):
        self.waits.put(None)
        return super().wait(timeout)


def small_ssd_batch(size, hit):
    worker, _ = bare_verifier()
    worker.eligible = lambda req: True
    worker.stopping = False
    worker.condition = ObservedCondition()
    worker.requests.clear()
    reqs = []
    for i in range(size):
        rid = str(i)
        state = _TargetRequest(RequestKey("test", rid, 1), [10], candidates=(11, 12, 13))
        worker.requests[rid] = state
        outcome = (11, 98) if hit == "miss" else (11, 99)
        proposed = (100, 101, 102) if hit == "ready" else (100,)
        assert state.receive_branch(BranchCandidateMessage(state.key, 0, outcome, proposed))
        req = SimpleNamespace(
            rid=rid,
            output_ids=[11, 99],
            finished=lambda: False,
            sampling_params=SimpleNamespace(max_new_tokens=20),
            seqlen=3,
            req_pool_idx=None,
        )
        worker.commit(req, 0)
        reqs.append(req)
    pool, allocator = worker.target.get_memory_pool()
    rows = np.asarray(pool.alloc(reqs), np.int32)
    module._allocate(pool, allocator, rows, np.zeros(size, np.int32), np.full(size, 3, np.int32))
    info = SimpleNamespace(
        reqs=reqs,
        seq_lens=np.full(size, 3, np.int32),
        seq_lens_sum=3 * size,
        req_pool_indices=rows,
        input_ids=np.full(size, 99, np.int32),
    )
    return worker, SimpleNamespace(reqs_info=[info])


@pytest.mark.parametrize("size", [1, 4, 16])
@pytest.mark.parametrize("hit", ["miss", "pending", "ready"])
def test_small_ssd_verifies_only_complete_current_prefix_neural_candidates(monkeypatch, size, hit):
    worker, batch = small_ssd_batch(size, hit)
    submitted = threading.Event()

    def predict(_target, work, **_kwargs):
        submitted.set()
        np.testing.assert_array_equal(
            work.input_ids[: size * 4], np.tile([99, 100, 101, 102], size)
        )
        return work.input_ids + 1, 0

    monkeypatch.setattr(standalone_module, "_predict", predict)
    monkeypatch.setattr(
        standalone_module, "ngram_proposals", lambda *_: pytest.fail("neural wait used n-gram")
    )
    with ThreadPoolExecutor(max_workers=1) as executor:
        result = executor.submit(worker.verify, batch)
        try:
            if hit != "ready":
                worker.condition.waits.get(timeout=5)
                assert not submitted.is_set()
                with worker.condition:
                    while not worker.condition.waits.empty():
                        worker.condition.waits.get_nowait()
                    states = list(worker.requests.values())
                    # A wrong ancestor prediction cannot satisfy the repaired round.
                    for state in states:
                        assert not state.receive_candidates(
                            CandidateMessage(state.key, 0, (11, 12, 13, 14))
                        )
                        assert not state.receive_branch(
                            BranchCandidateMessage(state.key, 0, (11, 98), (100, 101, 102))
                        )
                    for state in states[:-1]:
                        assert state.receive_candidates(
                            CandidateMessage(state.key, 1, (100, 101, 102))
                        )
                    # One token is not a complete proposal, even when marked complete.
                    assert states[-1].receive_candidates(
                        CandidateMessage(states[-1].key, 1, (100,), complete=True)
                    )
                    worker.condition.notify_all()
                worker.condition.waits.get(timeout=5)
                assert not submitted.is_set()
                with worker.condition:
                    assert states[-1].receive_candidates(
                        CandidateMessage(states[-1].key, 1, (100, 101, 102))
                    )
                    worker.condition.notify_all()
            _, outputs, accepted, widths, _ = result.result(timeout=5)
            assert outputs == [[100, 101, 102, 103]] * size
            assert accepted == [3] * size
            np.testing.assert_array_equal(widths, 4)
            assert worker.stats["ngram_candidates"] == 0
            assert worker.stats["model_candidates"] == 3 * size
            assert worker.stats["ssd_neural_verify_batches"] == 1
            assert worker.stats["ssd_neural_wait_batches"] == (hit != "ready")
        finally:
            with worker.condition:
                worker.stopping = True
                worker.condition.notify_all()


@pytest.mark.parametrize("failure", ["failed", "stopped", "exited", "replaced", "round_changed"])
def test_ssd_neural_wait_fails_without_fallback(monkeypatch, failure):
    worker, _ = small_ssd_batch(1, "miss")
    state = worker.requests["0"]
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(worker._wait_for_ssd_neural, [state], [3])
        try:
            worker.condition.waits.get(timeout=5)
            with worker.condition:
                if failure == "failed":
                    state.failed = True
                elif failure == "stopped":
                    worker.stopping = True
                elif failure == "exited":
                    monkeypatch.setattr(worker.transport, "is_alive", lambda: False)
                elif failure == "replaced":
                    worker.requests["0"] = _TargetRequest(RequestKey("test", "0", 2), [10])
                else:
                    state.round_id += 1
                worker.condition.notify_all()
            with pytest.raises(RuntimeError):
                future.result(timeout=5)
        finally:
            with worker.condition:
                worker.stopping = True
                worker.condition.notify_all()


def test_ssd_neural_wait_honors_short_windows_and_exact_late_rebase():
    worker, _ = small_ssd_batch(1, "miss")
    state = worker.requests["0"]
    assert state.receive_candidates(CandidateMessage(state.key, 0, (11, 99, 100, 101)))
    worker._wait_for_ssd_neural([state], [2])
    worker._wait_for_ssd_neural([None], [0])
    with pytest.raises(RuntimeError, match="open Draft request"):
        worker._wait_for_ssd_neural([None], [1])
    assert not worker.stats["ssd_neural_wait_batches"]


def test_active_repair_interrupts_unrelated_branch_continuations():
    worker = bare_worker()
    old = worker.requests["r"].active
    other = DraftRequest(DraftNode(DraftStream([20], 4)))
    worker.requests["other"] = other
    worker.commit("r", 0, [99], 0, 99)
    assert worker.requests["r"].active is not old
    selected = [("other", other, other.active, 1, 1)]
    assert worker._prepare_next_decode(selected) is None
    assert worker.stats["draft_active_priority_yields"] == 1
    assert other.active.processed == []


@pytest.mark.parametrize("accepted,correction", [(0, 99), (1, 99), (2, 99), (3, 99)])
@pytest.mark.parametrize("prefetch", [False, True])
def test_unready_outcome_generates_from_actual_prefix(monkeypatch, accepted, correction, prefetch):
    worker = bare_worker()
    state = worker.requests["r"]
    if prefetch:
        for position, token in enumerate([11, 12, 13], 1):
            state.active.stream.publish(0, position, token)
            state.active.predictions[position] = (token, correction)
        worker.plan("r", 0, [11, 12, 13])
        assert len(state.branches) == 3
        assert not any(branch.req_pool_idx is not None for branch in state.branches.values())
    # A branch description may exist, but no branch has run its model yet.
    outcome = [11, 12, 13][:accepted] + [correction]
    worker.commit("r", 0, outcome, accepted, correction)
    assert not state.active.prefetched
    assert state.active in state.schedulable_nodes()
    seen_inputs = []
    published = []
    ready = threading.Event()

    def predict(_draft, batch, previous=None):
        if previous is None:
            seen_inputs.append(batch.input_ids[: batch.real_input_ids_len].tolist())
            ends = (
                np.cumsum(batch.extend_seq_lens[: batch.real_bs]) - 1
                if batch.extend_seq_lens is not None
                else np.arange(batch.real_bs)
            )
            ids = batch.input_ids[ends] + 1
        else:
            ids = previous[:, 0] + 1
        return np.stack([ids, ids + 100], axis=1), 0

    def publish(key, round_id, candidates, complete, failed):
        assert key == "r" and round_id == 1 and not failed
        published.append(tuple(candidates))
        if len(candidates) >= 3:
            ready.set()

    worker.publish = publish
    monkeypatch.setattr(module, "_predict_step_async", predict)
    worker.producer = threading.Thread(target=worker._produce)
    worker.producer.start()
    try:
        assert ready.wait(5)
        assert seen_inputs[0] == [10, *outcome]
        assert published[-1] == (100, 101, 102)
        assert state.active.stream.committed == [10, *outcome]
    finally:
        worker.close()
    assert worker.draft_allocator.available_size() == 512


def test_large_ssd_batch_retains_bounded_wait_and_ngram_policy(monkeypatch):
    worker, batch = small_ssd_batch(17, "miss")
    worker.target.get_precompile_paddings = lambda: (
        [1, 4, 16, 64],
        [1, 4, 16, 32],
        [128, 512, 2048, 4096],
    )
    monkeypatch.setattr(
        worker, "_wait_for_ssd_neural", lambda *_: pytest.fail("large batch entered strict wait")
    )
    monkeypatch.setattr(
        standalone_module, "ngram_proposals", lambda history, limit: list(range(100, 100 + limit))
    )
    monkeypatch.setattr(
        standalone_module, "_predict", lambda _target, work, **_kwargs: (work.input_ids + 1, 0)
    )
    result = worker.verify(batch)
    assert result is not None
    assert worker.stats["ngram_candidates"] == 64 - 17
    assert worker.stats["ssd_neural_verify_batches"] == 0


def test_old_round_error_does_not_fail_current_repair():
    worker, _ = small_ssd_batch(1, "miss")
    state = worker.requests["0"]
    events = Queue()
    events.put(ErrorMessage("PlanBatchRequest", "stale failure", key=state.key, round_id=0))
    events.put(CandidateMessage(RequestKey("test", "0", 0), 1, (8, 9, 10)))
    events.put(CandidateMessage(state.key, 1, (100, 101, 102)))
    events.put(StoppedMessage())
    worker.transport.receive = events.get
    worker._receive_events()
    assert not state.failed
    assert state.candidates == (100, 101, 102)
    assert worker.stats["stale_candidate_messages"] == 1


def test_plan_defers_branch_expansion_until_active_repaired():
    worker = bare_worker()
    state = worker.requests["r"]
    node = state.active

    # Target supplied the window but the active path has produced nothing yet.
    worker.plan("r", 0, [11, 12, 13])
    assert worker.stats["branch_expansion_deferred"] == 1
    assert "branches_created" not in worker.stats
    assert not state.branches

    # Fill the active window with candidates and predictions, then replan the
    # same window (unchanged window keeps the still-empty branch dict).
    for position, token in enumerate([11, 12, 13, 14], 1):
        node.stream.publish(0, position, token)
        node.predictions[position] = (token, token + 100)
    worker.plan("r", 0, [11, 12, 13])
    assert worker.stats["branch_expansion_deferred"] == 1
    assert worker.stats["branches_created"] > 0
    assert state.branches


@pytest.mark.parametrize("page_size", [1, 4])
def test_promoted_window_seeds_bonus_then_batches_all_four_branches(monkeypatch, page_size):
    worker = bare_worker()
    worker.draft_pool, worker.draft_allocator, worker.draft_kv = memory(page_size)
    worker.draft.get_memory_pool = lambda: (worker.draft_pool, worker.draft_allocator)
    state = worker.requests["r"]
    node = state.active
    # A promoted branch has d1/d2/d3 and their rankings, but no d4 prediction.
    assert worker.draft_kv.initialize(node)
    assert worker.draft_kv.allocate([node], [[10, 11, 12]]) is not None
    for position, token in enumerate([11, 12, 13], 1):
        node.stream.publish(0, position, token)
        node.predictions[position] = (token, token + 100)
    worker.plan("r", 0, [11, 12, 13])
    assert set(key[0] for key in state.branches) == {0, 1, 2}
    assert all(node.prefetched for node in state.branches.values())
    worker.draft_batch_limit = 4
    batches = []

    def predict(draft, batch, previous=None):
        batches.append(tuple(batch.req_pool_indices[: batch.real_bs]))
        if previous is None:
            ends = (
                np.cumsum(batch.extend_seq_lens[: batch.real_bs]) - 1
                if batch.extend_seq_lens is not None
                else np.arange(batch.real_bs)
            )
            tokens = batch.input_ids[ends] + 1
        else:
            tokens = previous[:, 0] + 1
        return np.stack([tokens, tokens + 100], axis=1), 0

    monkeypatch.setattr(module, "_predict_step_async", predict)
    worker.producer = threading.Thread(target=worker._produce)
    worker.producer.start()
    try:
        with worker.condition:
            assert worker.condition.wait_for(
                lambda: len(state.branches) == 4
                and all(branch.stream.ahead == 4 for branch in state.branches.values()),
                timeout=5,
            )
            branch_rows = tuple(branch.req_pool_idx for branch in state.branches.values())
            assert batches == [(node.req_pool_idx,), *[branch_rows] * 4]
            for (_accepted, bonus), branch in state.branches.items():
                assert list(branch.stream.candidates) == [
                    bonus + 1,
                    bonus + 2,
                    bonus + 3,
                    bonus + 4,
                ]
    finally:
        worker.close()
    assert not worker.draft_kv.references
    assert worker.draft_allocator.available_size() == 512


def test_promoted_branch_with_preseeded_bonus_skips_bs1_restart(monkeypatch):
    worker = bare_worker()
    state = worker.requests["r"]
    node = state.active
    assert worker.draft_kv.initialize(node)
    assert worker.draft_kv.allocate([node], [[10, 11, 12, 13]]) is not None
    for position, token in enumerate([11, 12, 13, 14], 1):
        node.stream.publish(0, position, token)
        node.predictions[position] = (token, token + 100)
    worker.plan("r", 0, [11, 12, 13])
    assert len(state.branches) == 4
    assert all(not branch.prefetched for branch in state.branches.values())
    batches = []

    def predict(draft, batch, previous=None):
        batches.append(tuple(batch.req_pool_indices[: batch.real_bs]))
        if previous is None:
            ends = (
                np.cumsum(batch.extend_seq_lens[: batch.real_bs]) - 1
                if batch.extend_seq_lens is not None
                else np.arange(batch.real_bs)
            )
            tokens = batch.input_ids[ends] + 1
        else:
            tokens = previous[:, 0] + 1
        return np.stack([tokens, tokens + 100], axis=1), 0

    monkeypatch.setattr(module, "_predict_step_async", predict)
    worker.producer = threading.Thread(target=worker._produce)
    worker.producer.start()
    try:
        with worker.condition:
            assert worker.condition.wait_for(
                lambda: all(branch.stream.ahead == 4 for branch in state.branches.values()),
                timeout=5,
            )
            branch_rows = tuple(branch.req_pool_idx for branch in state.branches.values())
            assert batches == [branch_rows] * 4
    finally:
        worker.close()
        worker.draft_kv.free(node)
    assert not worker.draft_kv.references
    assert worker.draft_allocator.available_size() == 512


def test_branch_cohort_does_not_wait_for_disabled_or_unreachable_bonus():
    worker = bare_worker()
    state = worker.requests["r"]
    state.active.stream.candidates.extend([11, 12, 13])
    state.plan([11, 12, 13])
    assert not worker._ready_for_branch_cohort(state)
    state.branch_accept_lengths = (0, 1, 2)
    assert worker._ready_for_branch_cohort(state)
    state.branch_accept_lengths = None
    worker.draft.max_req_len = 3
    assert worker._ready_for_branch_cohort(state)


def test_commit_times_active_repair_until_candidate_ready():
    from collections import deque

    # Miss: outcome leaves the active path with no ready candidate. The repair
    # timer starts and the repair is counted.
    missed = bare_worker()
    missed.commit("r", 0, [11])
    assert missed.stats["active_path_repairs"] == 1
    assert "active_candidate_ready_on_outcome" not in missed.stats
    assert missed.requests["r"].repair_started_at is not None

    # Continuation hit: a queued candidate survives the outcome, so the active
    # path is ready immediately only when the full next window survives.
    kept = bare_worker()
    kept.requests["r"].active.stream.candidates = deque([11, 12, 13, 14])
    kept.commit("r", 0, [11])
    assert kept.stats["active_candidate_ready_on_outcome"] == 1
    assert "active_path_repairs" not in kept.stats

    # A surviving suffix is observable, but it is only partial readiness when
    # it does not fill the next Target window.
    partial = bare_worker()
    partial.requests["r"].active.stream.candidates = deque([11, 12])
    partial.commit("r", 0, [11], next_candidate_count=3)
    assert partial.stats["active_candidate_available_on_outcome"] == 1
    assert partial.stats["active_candidate_partial_on_outcome"] == 1
    assert partial.stats["active_candidate_ready_on_outcome"] == 0
    assert partial.stats["active_path_repairs"] == 1

    # At the output/context limit there is no next verify window, so an empty
    # candidate deque is not a repair and must not inflate repair timing.
    terminal = bare_worker()
    terminal.commit("r", 0, [11], next_candidate_count=0)
    assert terminal.stats["active_path_repairs"] == 0
    assert terminal.requests["r"].repair_started_at is None
    assert kept.requests["r"].repair_started_at is None


def test_cohort_restart_gap_and_reason_are_instrumented(monkeypatch):
    worker = bare_worker()
    state = worker.requests["r"]

    def predict(draft, batch, previous=None):
        if previous is None:
            ends = (
                np.cumsum(batch.extend_seq_lens[: batch.real_bs]) - 1
                if batch.extend_seq_lens is not None
                else np.arange(batch.real_bs)
            )
            tokens = batch.input_ids[ends] + 1
        else:
            tokens = previous[:, 0] + 1
        return np.stack([tokens, tokens + 100], axis=1), 0

    monkeypatch.setattr(module, "_predict_step_async", predict)

    def advance(node):
        assert worker.draft_kv.initialize(node)
        start = len(node.processed)
        prefix = node.stream.committed
        inputs = [prefix[start:]]
        slots = worker.draft_kv.allocate([node], inputs)
        batch = module._worker_batch(
            worker.draft,
            0,
            np.array([node.req_pool_idx], np.int32),
            np.array([start], np.int32),
            inputs,
            slots,
            decode=len(inputs[0]) == 1,
        )
        worker._run_split_steps([("r", state, node, len(prefix), len(prefix))], batch)

    advance(state.active)
    # The first cohort has no prior collect timestamp: it is not a restart.
    assert "draft_restarts" not in worker.stats
    assert hasattr(worker, "_last_collect_ts")

    state.plan([11, 12, 13])
    state.prepare_branches(worker.capacity)
    branches = list(state.branches.values())
    for node in branches:
        advance(node)

    # Every subsequent cohort is a full-scheduling restart measured against the
    # previous cohort's final collect, classified by its first forward's mode.
    assert worker.stats["draft_restarts"] == len(branches)
    assert worker.stats["draft_cohort_elapsed_us"] > 0
    assert worker.stats["draft_cohort_non_wait_us"] > 0
    assert worker.stats["draft_cohort_elapsed_us"] >= worker.stats["draft_cohort_non_wait_us"]
    assert worker.stats["draft_cohort_wait_for_work_us"] == 0
    assert worker.stats["draft_restart_decode"] + worker.stats["draft_restart_extend"] == len(
        branches
    )
    worker.draft_kv.free_many(state.nodes())


def test_verify_counts_active_candidate_readiness(monkeypatch):
    worker, batch = small_ssd_batch(4, "ready")
    monkeypatch.setattr(
        standalone_module, "_predict", lambda _target, work, **_kwargs: (work.input_ids + 1, 0)
    )
    result = worker.verify(batch)
    assert result is not None
    # All four requests had their full neural window ready before verification.
    assert worker.stats["ssd_active_ready_before_verify"] == 4
    assert "ssd_active_not_ready_before_verify" not in worker.stats


def test_saguaro_geometric_fanout_and_top4_recovery_commit():
    worker = bare_worker()
    worker.draft_tokens = 3
    worker.draft_batch_limit = 32
    assert worker._saguaro_fanout_budget() == {0: 2, 1: 2, 2: 2, 3: 2}
    worker.draft_batch_limit = 8
    assert worker._saguaro_fanout_budget() == {0: 2, 1: 2, 2: 2, 3: 2}
    worker.draft_tokens = 5
    assert worker._saguaro_fanout_budget() == {0: 2, 1: 2, 2: 1, 3: 1, 4: 1, 5: 1}
    worker.draft_tokens = 3
    worker.draft_batch_limit = 4
    assert worker._saguaro_fanout_budget() is None
    worker.draft_batch_limit = 32
    worker.requests["r2"] = DraftRequest(DraftNode(DraftStream([2], 3)))
    assert worker._saguaro_fanout_budget() == {0: 2, 1: 2, 2: 2, 3: 2}
    for i in range(3, 5):
        worker.requests[f"r{i}"] = DraftRequest(DraftNode(DraftStream([i], 3)))
    assert worker._saguaro_fanout_budget() is None
    for i in range(5, 9):
        worker.requests[f"r{i}"] = DraftRequest(DraftNode(DraftStream([i], 3)))
    assert worker._saguaro_fanout_budget() == {0: 1, 3: 1}

    # Under DP2, 1 req/shard (Target BS=2) expands to 16 branches for K=3 and K=4.
    dp2_worker = bare_worker()
    dp2_worker.dp_peers = 2
    dp2_worker.draft_batch_limit = 32
    dp2_worker.draft_tokens = 3
    assert dp2_worker._saguaro_fanout_budget() == {0: 5, 1: 4, 2: 4, 3: 3}
    dp2_worker.draft_tokens = 4
    assert dp2_worker._saguaro_fanout_budget() == {0: 4, 1: 3, 2: 3, 3: 3, 4: 3}

    req = DraftRequest(DraftNode(DraftStream([1, 2, 3], 3)))
    req.active.predictions[3] = (11, 21, 31, 41)
    req.active.stream.candidates.append(11)
    req.active.predictions[4] = (12, 22, 32, 42)
    req.active.stream.candidates.append(12)
    req.active.predictions[5] = (13, 23, 33, 43)
    req.active.stream.candidates.append(13)
    req.active.predictions[6] = (14, 24, 34, 44)
    req.plan([11, 12, 13])

    worker.requests = {"r": req}
    worker.draft_batch_limit = 8
    fanout = worker._saguaro_fanout_budget()
    created = req.prepare_branches(3, fanout_by_accept=fanout)
    assert created == 8
    assert sorted(req.branches.keys()) == [
        (0, 21),
        (0, 31),
        (1, 22),
        (1, 32),
        (2, 23),
        (2, 33),
        (3, 14),
        (3, 24),
    ]
    # Top-2 bonus branch (3, 24) promotes cleanly on all-accepted with bonus 24.
    req.branches[(3, 24)].stream.candidates.append(91)
    req.pending_outcome = (3, 24)
    status = req.commit([11, 12, 13, 24])
    assert status == "branch_ready_hits"
    assert req.active.stream.committed == [1, 2, 3, 11, 12, 13, 24]
    assert list(req.active.stream.candidates) == [91]


def test_saguaro_bs_ge2_non_blocking_partial_fallback(monkeypatch):
    worker, batch = small_ssd_batch(10, "ready")
    # 9 of 10 requests ready (>= quorum for BS >= 9) -> non-blocking partial fallback.
    worker.requests["9"].candidates = ()

    wait_called = False

    def fail_if_waited(*_args, **_kwargs):
        nonlocal wait_called
        wait_called = True

    monkeypatch.setattr(worker, "_wait_for_ssd_neural", fail_if_waited)
    monkeypatch.setattr(
        standalone_module, "_predict", lambda _target, work, **_kwargs: (work.input_ids + 1, 0)
    )
    result = worker.verify(batch)
    assert result is not None
    assert wait_called is False
    assert worker.stats["ssd_saguaro_fallbacks"] == 1
    assert worker.stats.get("ngram_candidates", 0) == 0


def test_bs8_partial_k_ready_launch_avoids_waiting_for_straggler_d3(monkeypatch):
    worker, batch = small_ssd_batch(8, "ready")
    # 7 of 8 requests have full 3 candidates; 1 straggler has 2 neural candidates.
    worker.requests["7"].candidates = (77, 88)
    monkeypatch.setattr(
        standalone_module, "_predict", lambda _target, work, **_kwargs: (work.input_ids + 1, 0)
    )
    result = worker.verify(batch)
    assert result is not None
    assert worker.stats["ssd_partial_k_launches"] == 1
    assert worker.stats.get("ssd_saguaro_fallbacks", 0) == 0
    assert list(result[3]) == [4, 4, 4, 4, 4, 4, 4, 3]


def test_deferred_outcomes_queues_multiple_rounds_while_inflight():
    worker = bare_worker()
    state = worker.requests["r"]
    state.inflight_cohorts = 1
    # Target partial_fallback can emit round 0 and round 1 before Draft finishes its cohort.
    worker.commit("r", 0, [101], accepted_length=0, recovery_token=101)
    worker.commit("r", 1, [102], accepted_length=0, recovery_token=102)
    assert len(state.deferred_outcomes) == 2
    assert worker.stats.get("stale_outcomes", 0) == 0
    assert state.round_id == 0
    # Draining FIFO after cohort finishes advances cleanly to round 2 with both tokens committed.
    state.inflight_cohorts = 0
    queued = list(state.deferred_outcomes)
    state.deferred_outcomes.clear()
    for outcome in queued:
        worker.commit("r", *outcome)
    assert state.round_id == 2
    assert state.active.stream.committed[-2:] == [101, 102]


def test_sharded_draft_transport_dp2_routing_and_snapshot_merge():
    import queue as q_mod

    from sgl_jax.srt.speculative.standalone_protocol import (
        CandidateMessage,
        OpenRequest,
        OutcomeBatchMessage,
        OutcomeMessage,
        PlanBatchRequest,
        PlanRequest,
        ReadyMessage,
        SnapshotMessage,
        SnapshotRequest,
        StoppedMessage,
    )
    from sgl_jax.srt.speculative.standalone_transport import ShardedDraftTransport

    class FakeShard:
        def __init__(self):
            self.sent = []
            self.events = q_mod.Queue()
            self.alive = True

        def send(self, msg):
            self.sent.append(msg)

        def receive(self, timeout=None):
            return self.events.get(timeout=timeout)

        def is_alive(self):
            return self.alive

        def close(self):
            self.alive = False
            self.events.put(StoppedMessage())

    s0, s1 = FakeShard(), FakeShard()
    transport = ShardedDraftTransport(
        SimpleNamespace(), {}, ["Qwen3ForCausalLM"], 32, shards=[s0, s1]
    )
    try:
        # ReadyMessage is emitted only after both shards report ready.
        s0.events.put(ReadyMessage("ssd", 100))
        with pytest.raises(q_mod.Empty):
            transport.receive(timeout=0.05)
        s1.events.put(ReadyMessage("ssd", 101))
        assert isinstance(transport.receive(timeout=2.0), ReadyMessage)

        # OpenRequest balances evenly across shards.
        keys = [RequestKey("c", f"r{i}", 1) for i in range(4)]
        for k in keys:
            transport.send(OpenRequest(k, (1, 2)))
        assert [m.key for m in s0.sent] == [keys[0], keys[2]]
        assert [m.key for m in s1.sent] == [keys[1], keys[3]]

        # PlanBatchRequest and OutcomeBatchMessage partition by shard; finished frees load.
        transport.send(PlanBatchRequest(tuple(PlanRequest(k, 0, (10, 11, 12)) for k in keys)))
        assert isinstance(s0.sent[-1], PlanBatchRequest)
        assert [r.key for r in s0.sent[-1].requests] == [keys[0], keys[2]]
        assert [r.key for r in s1.sent[-1].requests] == [keys[1], keys[3]]

        transport.send(
            OutcomeBatchMessage(
                (
                    OutcomeMessage(keys[0], 0, (10,), 0, 10, True),
                    OutcomeMessage(keys[1], 0, (10,), 0, 10, False),
                )
            )
        )
        assert isinstance(s0.sent[-1], OutcomeBatchMessage)
        assert [o.key for o in s0.sent[-1].outcomes] == [keys[0]]
        assert [o.key for o in s1.sent[-1].outcomes] == [keys[1]]
        # Next open goes to shard 0 (load 1 < shard 1 load 2).
        k4 = RequestKey("c", "r4", 1)
        transport.send(OpenRequest(k4, (3, 4)))
        assert s0.sent[-1] == OpenRequest(k4, (3, 4))

        # CandidateMessage forwards immediately; SnapshotMessage merges across both shards.
        cand = CandidateMessage(keys[1], 1, (5, 6, 7))
        s1.events.put(cand)
        assert transport.receive(timeout=2.0) == cand

        transport.send(SnapshotRequest(7))
        s0.events.put(SnapshotMessage(7, {"branch_ready_hits": 10, "draft_max_batch": 8}))
        s1.events.put(SnapshotMessage(7, {"branch_ready_hits": 15, "draft_max_batch": 16}))
        snap = transport.receive(timeout=2.0)
        assert isinstance(snap, SnapshotMessage)
        assert snap.values["branch_ready_hits"] == 25
        assert snap.values["draft_max_batch"] == 16
    finally:
        transport.close()


def test_fused_multistep_draft_megakernel_matches_sequential_steps():
    import jax
    import jax.numpy as jnp
    from flax import nnx

    from sgl_jax.srt.layers.attention.flashattention_backend import (
        FlashAttentionMetadata,
    )
    from sgl_jax.srt.layers.logits_processor import LogitsMetadata
    from sgl_jax.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode
    from sgl_jax.srt.speculative.draft_extend_fused import (
        _build_standalone_draft_multistep,
    )

    class FakeAttnBackend:
        def __init__(self, forward_metadata, page_size=16):
            self.forward_metadata = forward_metadata
            self.page_size = page_size

    jax.tree_util.register_pytree_node(
        FakeAttnBackend,
        lambda b: ((b.forward_metadata,), b.page_size),
        lambda ps, c: FakeAttnBackend(c[0], ps),
    )

    class FakeKVPool:
        def __init__(self, buf):
            self.kv_buffer = [buf]

    class FakeMemPools:
        def __init__(self, buf):
            self.token_to_kv_pool = FakeKVPool(buf)

        def replace_all(self, updates):
            self.token_to_kv_pool.kv_buffer = updates

    jax.tree_util.register_pytree_node(
        FakeKVPool, lambda p: ((p.kv_buffer,), None), lambda _, c: FakeKVPool(c[0][0])
    )
    jax.tree_util.register_pytree_node(
        FakeMemPools,
        lambda m: ((m.token_to_kv_pool,), None),
        lambda _, c: FakeMemPools(c[0].kv_buffer[0]),
    )

    class FakeDraftModel(nnx.Module):
        def __init__(self):
            self.scale = nnx.Param(jnp.int32(1))

        def __call__(self, fb, mem_pools, _lm):
            buf = mem_pools.token_to_kv_pool.kv_buffer[0]
            valid = fb.out_cache_loc >= 0
            safe_loc = jnp.where(valid, fb.out_cache_loc, 0)
            prev_vals = buf.at[safe_loc].get(out_sharding=jax.typeof(safe_loc).sharding)
            vals = jnp.where(valid, fb.input_ids + fb.positions, prev_vals)
            buf = buf.at[safe_loc].set(vals, out_sharding=jax.typeof(buf).sharding)
            vocab = 32
            next_tok = (fb.input_ids + self.scale.value) % vocab
            logits = (
                jax.nn.one_hot(next_tok, vocab) * 10.0
                + jax.nn.one_hot((next_tok + 1) % vocab, vocab) * 5.0
            )
            return SimpleNamespace(next_token_logits=logits), [buf], None, None

    model = FakeDraftModel()
    model_def, model_state = nnx.split(model)
    model_leaves, model_state_def = jax.tree_util.tree_flatten(model_state)

    def ranker(logits):
        return jnp.argsort(-logits, axis=-1)[:, :2].astype(jnp.int32)

    fn = _build_standalone_draft_multistep(ranker, num_steps=4)
    bs = 4
    n = 4
    mesh = jax.sharding.Mesh(
        np.array(jax.devices()[:1]).reshape(1, 1),
        ("data", "tensor"),
        axis_types=(jax.sharding.AxisType.Explicit, jax.sharding.AxisType.Explicit),
    )
    sh = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("data"))
    fa_meta = FlashAttentionMetadata(
        cu_q_lens=jax.device_put(np.arange(bs + 1, dtype=np.int32), sh),
        cu_kv_lens=jax.device_put(np.zeros(bs + 1, dtype=np.int32), sh),
        page_indices=jax.device_put(np.zeros(4, dtype=np.int32), sh),
        seq_lens=jax.device_put(np.zeros(bs, dtype=np.int32), sh),
        distribution=jax.device_put(np.array([2, 2, 2], dtype=np.int32), sh),
    )
    fb = ForwardBatch(
        bid=0,
        forward_mode=ForwardMode.DECODE,
        batch_size=bs,
        input_ids=jax.device_put(np.zeros(n, dtype=np.int32), sh),
        req_pool_indices=jax.device_put(np.zeros(bs, dtype=np.int32), sh),
        seq_lens=jax.device_put(np.zeros(bs, dtype=np.int32), sh),
        out_cache_loc=jax.device_put(np.full(n, -1, dtype=np.int32), sh),
        positions=jax.device_put(np.zeros(n, dtype=np.int32), sh),
        extend_prefix_lens=None,
        extend_seq_lens=None,
        attn_backend=FakeAttnBackend(fa_meta, page_size=16),
    )
    lm = LogitsMetadata(forward_mode=ForwardMode.DECODE)
    packed = np.zeros(3 * n + 4 * bs + 4, dtype=np.int32)
    packed[0:2] = [3, 10]
    packed[n : n + 2] = [5, 7]
    packed[2 * n : 3 * n] = [20, 40, -1, -1]
    packed[3 * n : 3 * n + 2] = [6, 8]
    rep = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    model_leaves = [jax.device_put(x, rep) for x in model_leaves]
    mem = FakeMemPools(jax.device_put(np.zeros(64, dtype=np.int32), rep))

    with jax.set_mesh(mesh):
        ranked_all, updates = fn(
            model_def,
            model_state_def,
            model_leaves,
            fb,
            mem,
            lm,
            jax.device_put(packed, sh),
            None,
        )
    ranked_np = np.asarray(ranked_all)
    assert ranked_np.shape == (bs, 4, 2)
    assert ranked_np[0, :, 0].tolist() == [4, 5, 6, 7]
    assert ranked_np[0, :, 1].tolist() == [5, 6, 7, 8]
    assert ranked_np[1, :, 0].tolist() == [11, 12, 13, 14]
    kv_np = np.asarray(updates[0])
    assert kv_np[20:24].tolist() == [3 + 5, 4 + 6, 5 + 7, 6 + 8]
    assert kv_np[40:44].tolist() == [10 + 7, 11 + 8, 12 + 9, 13 + 10]
