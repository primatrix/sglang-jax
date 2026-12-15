"""Compile real Qwen3 SSD forwards on eight local CPU devices.

USE_DEVICE_TYPE=cpu JAX_PLATFORMS=cpu JAX_NUM_CPU_DEVICES=8 \
SGLANG_JAX_AOT_DISPATCH=1 python benchmark/ssd/cpu_aot_smoke.py --output-dir /tmp/ssd-aot

The small dummy-weight model uses native attention. This checks CPU XLA AOT,
model/metadata interfaces and disjoint meshes, not TPU Pallas lowering.
"""

import argparse
import copy
import json
import os
import tempfile
import threading
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import jax
import numpy as np
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast, Qwen3Config

from sgl_jax.srt.managers.tp_worker import ModelWorker
from sgl_jax.srt.server_args import ServerArgs
from sgl_jax.srt.speculative.standalone_draft_engine import (
    SSDDraftEngine,
    _allocate,
    _gather_draft_ranked,
    _predict,
    _predict_step_async,
    _trim,
    _worker_batch,
)
from sgl_jax.srt.speculative.standalone_draft_kv import DraftKV
from sgl_jax.srt.speculative.standalone_draft_state import (
    DraftNode,
    DraftRequest,
    DraftStream,
)
from sgl_jax.srt.speculative.standalone_protocol import RequestKey
from sgl_jax.srt.speculative.standalone_worker import StandaloneWorker, _TargetRequest
from sgl_jax.srt.utils.mesh_utils import create_device_mesh


def compile_cached_verify_shapes(worker):
    """Check cached Target inputs against the stock path using real Qwen3/KV."""
    pool, allocator = worker.get_memory_pool()
    before = pool.available_size(), allocator.available_size()
    cases = []
    for bs in (1, 3, 16):
        reqs = [SimpleNamespace(req_pool_idx=None) for _ in range(bs)]
        rows = np.asarray(pool.alloc(reqs), np.int32)
        widths = np.array([1 + i % 4 for i in range(bs)], np.int32)
        slots = _allocate(pool, allocator, rows, np.zeros(bs, np.int32), widths)
        assert slots is not None
        try:
            work = _worker_batch(
                worker,
                0,
                rows,
                np.zeros(bs, np.int32),
                [list(range(10 + i, 10 + i + width)) for i, width in enumerate(widths)],
                slots,
                verify_buckets=[4, 8, 16, 32, 64],
            )
            reference, _ = _predict(worker, work)
            reference_kv = [np.array(x) for x in jax.tree.leaves(worker.model_runner.memory_pools)]
            actual, _ = _predict(worker, work, cache_metadata=True)
            np.testing.assert_array_equal(actual, reference)
            cache = worker._standalone_verify_metadata_cache
            uploads = cache.stats["uploaded_arrays"]
            again, _ = _predict(worker, work, cache_metadata=True)
            assert cache.stats["uploaded_arrays"] == uploads
            np.testing.assert_array_equal(again, reference)
            for value, expected in zip(
                jax.tree.leaves(worker.model_runner.memory_pools), reference_kv, strict=True
            ):
                np.testing.assert_array_equal(np.asarray(value), expected)
            work.input_ids[0] += 1
            changed, _ = _predict(worker, work, cache_metadata=True)
            expected, _ = _predict(worker, work)
            np.testing.assert_array_equal(changed, expected)
            cases.append(
                dict(
                    bs=bs, token_match=True, kv_match=True, unchanged_uploads=0, mutation_match=True
                )
            )
        finally:
            for req, width in zip(reqs, widths, strict=True):
                _trim(pool, allocator, req.req_pool_idx, 0, int(width))
                pool.free(req)
    assert before == (pool.available_size(), allocator.available_size())
    return cases


def compile_split_shapes(worker):
    """Compare padded steps and KV against ordinary forwards with compact rows."""
    pool, allocator = worker.get_memory_pool()
    cases = []
    seen_shapes = set()
    before = pool.available_size(), allocator.available_size()
    shapes = [
        (bs, 1 if decode else 4, decode) for bs in (1, 2, 4, 8, 16) for decode in (False, True)
    ] + [(1, 8, False), (3, 2, False)]
    for bs, width, decode in shapes:
        reqs = [SimpleNamespace(req_pool_idx=None) for _ in range(bs)]
        rows = np.asarray(pool.alloc(reqs), np.int32)
        slots = _allocate(pool, allocator, rows, np.zeros(bs, np.int32), np.full(bs, width))
        assert slots is not None
        try:
            work = _worker_batch(
                worker,
                0,
                rows,
                np.zeros(bs, np.int32),
                [list(range(10 + i, 10 + i + width)) for i in range(bs)],
                slots,
                decode=decode,
            )
            compact = copy.copy(work)
            _, row_buckets, cache_buckets = worker.get_precompile_paddings()
            bucket = next(i for i, size in enumerate(row_buckets) if size >= bs)
            compact_bs = row_buckets[bucket]
            for name in (
                "seq_lens",
                "req_pool_indices",
                "extend_seq_lens",
                "extend_prefix_lens",
                "logits_indices",
            ):
                value = getattr(compact, name)
                if value is not None:
                    setattr(compact, name, value[:compact_bs])
            compact.cache_loc = compact.cache_loc[: cache_buckets[bucket]]
            compact.per_dp_bs_size = compact_bs
            reference, _ = _predict(worker, compact, top_k=2)
            reference_kv = [
                np.array(value) for value in jax.tree.leaves(worker.model_runner.memory_pools)
            ]
            shape = (decode, work.input_ids.shape, work.seq_lens.shape)
            compiled_before = (
                len(worker._ssd_step.dispatcher._cache) if hasattr(worker, "_ssd_step") else 0
            )
            first, _ = _predict_step_async(worker, work)
            second, _ = _predict_step_async(worker, work)
            np.testing.assert_array_equal(np.asarray(first)[:bs], reference[:bs])
            np.testing.assert_array_equal(np.asarray(second), np.asarray(first))
            for actual, expected in zip(
                jax.tree.leaves(worker.model_runner.memory_pools), reference_kv, strict=True
            ):
                np.testing.assert_array_equal(np.asarray(actual), expected)
            if shape in seen_shapes:
                assert len(worker._ssd_step.dispatcher._cache) == compiled_before
            seen_shapes.add(shape)
            cases.append(
                dict(
                    bs=bs,
                    mode="decode" if decode else "extend",
                    reference_match=True,
                    repeat_match=True,
                    kv_match=True,
                    token_bucket=len(work.input_ids),
                    row_bucket=len(work.seq_lens),
                    additional_executables=len(worker._ssd_step.dispatcher._cache)
                    - compiled_before,
                )
            )
        finally:
            for req in reqs:
                _trim(pool, allocator, req.req_pool_idx, 0, width)
                pool.free(req)
    assert before == (pool.available_size(), allocator.available_size())
    return cases


def split_pipeline_aot(external, directory):
    """Real model/KV: reuse metadata, cross a page, then compact 2 rows to 1."""
    assert external.stopping and not external.draft_kv.references
    engine = copy.copy(external)
    engine.stopping, engine.producer = False, None
    engine.stats, engine.requests, engine.pending_page_copies = Counter(), {}, []
    engine.draft_kv = DraftKV(engine.draft_pool, engine.draft_allocator, engine._queue_page_copy)
    states = [
        DraftRequest(DraftNode(DraftStream(prefix, 4))) for prefix in ([10, 11, 12], [20, 21, 22])
    ]
    states[0].branch_accept_lengths = (2,)
    engine.requests = dict(enumerate(states))
    nodes = [s.active for s in states]
    pool, allocator = engine.draft.get_memory_pool()
    before = pool.available_size(), allocator.available_size()
    compiled_before = len(engine.draft._ssd_step.dispatcher._cache)
    reuse_before = getattr(engine.draft, "_ssd_metadata_reuses", 0)
    try:
        for node in nodes:
            assert engine.draft_kv.initialize(node)
        rows = np.array([n.req_pool_idx for n in nodes], np.int32)
        prefixes = [n.stream.committed[:2] for n in nodes]
        slots = engine.draft_kv.allocate(nodes, prefixes)
        prefix_work = _worker_batch(engine.draft, 0, rows, np.zeros(2, np.int32), prefixes, slots)
        _predict(engine.draft, prefix_work, top_k=2)
        inputs = [[n.stream.committed[-1]] for n in nodes]
        slots = engine.draft_kv.allocate(nodes, inputs)
        work = _worker_batch(
            engine.draft, 0, rows, np.full(2, 2, np.int32), inputs, slots, decode=True
        )
        engine._run_split_steps(
            [(key, state, state.active, 3, 3) for key, state in engine.requests.items()], work
        )
        results = []
        for node, count in zip(nodes, (3, 4)):
            actual = list(node.stream.candidates)
            assert len(actual) == count
            expected = []
            for _ in range(count):
                req = SimpleNamespace(req_pool_idx=None)
                reference_rows = np.array(pool.alloc([req]), np.int32)
                tokens = node.stream.committed + expected
                try:
                    reference_slots = _allocate(
                        pool, allocator, reference_rows, np.array([0]), np.array([len(tokens)])
                    )
                    reference = _worker_batch(
                        engine.draft, 0, reference_rows, np.array([0]), [tokens], reference_slots
                    )
                    ids, _ = _predict(engine.draft, reference, top_k=2)
                    expected.append(int(ids[0, 0]))
                finally:
                    _trim(pool, allocator, req.req_pool_idx, 0, len(tokens))
                    pool.free(req)
            assert actual == expected, (actual, expected)
            assert node.processed == node.stream.committed + expected[:-1]
            results.append(
                dict(prefix=node.stream.committed, candidates=actual, reference_match=True)
            )
        assert engine.stats["draft_cohort_compactions"] == 1
        assert engine.stats["draft_step_handoffs"] == 3
        reuses = engine.draft._ssd_metadata_reuses - reuse_before
        assert reuses == 1
        assert len(engine.draft._ssd_step.dispatcher._cache) == compiled_before
        ranked = jax.device_put(
            np.array([[10, 11], [20, 21]], np.int32),
            NamedSharding(engine.draft.mesh, P("data", None)),
        )
        indices = np.array([1], np.int32)
        gather = _gather_draft_ranked.lower(ranked, indices).compile()
        np.testing.assert_array_equal(gather(ranked, indices), [[20, 21]])
        (directory / "draft-compaction-2-to-1.hlo.txt").write_text(gather.as_text())
    finally:
        engine.draft_kv.free_many(nodes)
    assert before == (pool.available_size(), allocator.available_size())
    assert not engine.draft_kv.references
    return dict(
        cases=results,
        stats=dict(engine.stats),
        device_metadata_reuses=reuses,
        pools_restored=True,
        additional_model_executables=0,
        crossed_page=True,
    )


def compile_shapes(worker, top_k):
    pool, allocator = worker.get_memory_pool()
    cases = []
    for bs in (1, 2, 4, 8, 16):
        for decode in (False, True):
            width = 1 if decode else 4
            reqs = [SimpleNamespace(req_pool_idx=None) for _ in range(bs)]
            rows = np.array(pool.alloc(reqs))
            starts = np.zeros(bs, dtype=np.int32)
            tokens = [[10, 11, 12, 13][:width] for _ in reqs]
            slots = _allocate(pool, allocator, rows, starts, np.full(bs, width))
            batch = _worker_batch(
                worker,
                0,
                rows,
                starts,
                tokens,
                slots,
                decode=decode,
                verify_buckets=None if top_k == 2 else [4, 8, 16, 32, 64],
            )
            first, _ = _predict(worker, batch, top_k=top_k)
            second, _ = _predict(worker, batch, top_k=top_k)
            np.testing.assert_array_equal(first, second)
            expected = bs if decode or top_k == 2 else bs * width
            assert first.shape[0] >= expected
            for req in reqs:
                _trim(pool, allocator, req.req_pool_idx, 0, width)
                pool.free(req)
            cases.append(
                dict(
                    bs=bs,
                    mode="decode" if decode else "extend",
                    top_k=top_k,
                    real_tokens=bs * width,
                    padded_tokens=int(batch.input_ids.shape[0]),
                    padded_bs=int(batch.seq_lens.shape[0]),
                    padding_ratio=float(batch.input_ids.shape[0] / (bs * width)),
                    selected_ids_shape=list(first.shape),
                    selected_ids=first[:expected].tolist(),
                )
            )
    return cases


def dump_dispatcher(dispatcher, directory, role):
    entries = dispatcher._cache.values()
    count = 0
    for entry in entries:
        assert isinstance(entry, tuple), "AOT silently fell back to checked JIT"
        executable = entry[0]
        for module in executable.hlo_modules():
            (directory / f"{role}-{count}.hlo.txt").write_text(module.to_string())
            count += 1
    assert count
    return count


def dump_executables(worker, directory, role):
    return dump_dispatcher(worker.model_runner._run_model_dispatcher, directory, role)


def persistent_reference(target, draft, template_req):
    """Exercise production verify/rollback over persistent KV, without a producer."""

    class Cursor:
        def __init__(self, worker):
            self.worker = worker
            self.pool, self.allocator = worker.get_memory_pool()
            self.req = SimpleNamespace(req_pool_idx=None)
            self.rows = np.array(self.pool.alloc([self.req]))
            self.length = 0

        def append(self, tokens):
            starts = np.array([self.length])
            slots = _allocate(self.pool, self.allocator, self.rows, starts, np.array([len(tokens)]))
            assert slots is not None
            work = _worker_batch(
                self.worker,
                0,
                self.rows,
                starts,
                [tokens],
                slots,
                decode=len(tokens) == 1,
            )
            self.length += len(tokens)
            ids, _ = _predict(self.worker, work)
            return int(ids[0])

        def trim(self, keep):
            _trim(self.pool, self.allocator, self.req.req_pool_idx, keep, self.length)
            self.length = keep

        def close(self):
            self.trim(0)
            self.pool.free(self.req)

    pool, allocator = target.get_memory_pool()
    draft_pool, draft_allocator = draft.get_memory_pool()
    before = (
        pool.available_size(),
        allocator.available_size(),
        draft_pool.available_size(),
        draft_allocator.available_size(),
    )
    reference, drafting = Cursor(target), Cursor(draft)
    req = copy.copy(template_req)
    req.rid, req.req_pool_idx, req.output_ids = "serial", None, []
    req.sampling_params = copy.copy(req.sampling_params)
    req.sampling_params.max_new_tokens = 100
    rows = np.array(pool.alloc([req]))
    harness = object.__new__(StandaloneWorker)
    harness.mode = "ssd"
    harness.target, harness.condition = target, threading.Condition()
    harness.stats, harness.requests = Counter(), {}
    harness.max_width, harness.draft_tokens, harness.capacity = 64, 3, 8
    harness.wait_seconds, harness.verify_buckets = 0, [1, 2, 4, 8, 16, 32, 64]
    committed, oracle, records = [10], [], []
    target_length = 0
    try:
        for round_id, forced in enumerate([None, 0, 1, 2, 3, 0, 2, 1, 3]):
            while len(oracle) < len(req.output_ids) + 4:
                oracle.append(reference.append([10 if not oracle else oracle[-1]]))
            expected = oracle[len(req.output_ids) : len(req.output_ids) + 4]
            proposal = []
            for i in range(3):
                pending = (committed + proposal)[drafting.length :]
                token = drafting.append(pending)
                if forced is not None:
                    token = expected[i]
                    if i == forced:
                        token = (token + 1) % target.model_config.vocab_size
                proposal.append(token)
            state = _TargetRequest(
                RequestKey("aot", req.rid, 1), committed.copy(), candidates=tuple(proposal)
            )
            harness.requests = {req.rid: state}
            harness.transport = SimpleNamespace(send=lambda _message: None, is_alive=lambda: True)
            assert target_length == len(committed) - 1
            assert (
                _allocate(pool, allocator, rows, np.array([target_length]), np.array([1]))
                is not None
            )
            target_length += 1
            req.seqlen = len(committed)
            info = SimpleNamespace(
                reqs=[req],
                input_ids=np.array([committed[-1]]),
                seq_lens=np.array([target_length]),
                seq_lens_sum=target_length,
                req_pool_indices=rows,
            )
            batch = SimpleNamespace(reqs_info=[info])
            _, outputs, accepted, widths, _ = harness.verify(batch)
            assert outputs[0] == expected[: len(outputs[0])]
            if forced is not None:
                assert accepted[0] == forced
            harness.finish_verify(batch, 0, len(outputs[0]), accepted[0], widths[0], outputs[0])
            target_length = int(info.seq_lens[0])
            assert target_length == len(committed) + accepted[0]
            drafting.trim(min(drafting.length, target_length))
            req.output_ids.extend(outputs[0])
            committed.extend(outputs[0])
            assert req.output_ids == oracle[: len(req.output_ids)]
            assert np.all(
                pool.req_to_token[req.req_pool_idx, target_length : target_length + 3] == 0
            )
            records.append(
                dict(
                    round=round_id,
                    forced_accept=forced,
                    accepted=accepted[0],
                    target_kv=target_length,
                    draft_kv=drafting.length,
                    output_tokens=len(req.output_ids),
                )
            )
    finally:
        _trim(pool, allocator, req.req_pool_idx, 0, target_length)
        pool.free(req)
        reference.close()
        drafting.close()
    after = (
        pool.available_size(),
        allocator.available_size(),
        draft_pool.available_size(),
        draft_allocator.available_size(),
    )
    assert before == after, (before, after)
    return dict(
        rounds=records,
        output_ids=req.output_ids,
        pools_restored=True,
        production_verify=True,
    )


def transport_lifecycle(args, target, tokenizer, template_req, mode):
    """Run one production round through the mode-specific Draft transport."""
    process_args = copy.copy(args)
    process_args.speculative_standalone_mode = mode
    process_args.speculative_ssd_wait_ms = 5000
    if mode == "serial":
        process_args.speculative_draft_device_indexes = list(range(process_args.tp_size))
    worker = StandaloneWorker(process_args, target, tokenizer)
    pool, allocator = target.get_memory_pool()
    req = copy.copy(template_req)
    req.rid = f"process-{mode}"
    req.output_ids = []
    req.req_pool_idx = None
    rows = np.array(pool.alloc([req]))
    _allocate(pool, allocator, rows, np.array([0]), np.array([1]))
    info = SimpleNamespace(
        reqs=[req],
        input_ids=np.array([10]),
        seq_lens=np.array([1]),
        seq_lens_sum=1,
        req_pool_indices=rows,
    )
    batch = SimpleNamespace(reqs_info=[info])
    try:
        worker.open(req)
        verified = worker.verify(batch)
        assert verified is not None
        _, outputs, accepted, widths, _ = verified
        req.output_ids.extend(outputs[0])
        worker.finish_verify(batch, 0, len(outputs[0]), accepted[0], widths[0], outputs[0])
        worker.commit(req, 0)
        state = worker.snapshot()
        process_isolated = state["draft_pid"] != os.getpid()
        assert process_isolated == (mode == "ssd")
        return dict(
            mode=mode,
            draft_pid=state["draft_pid"],
            process_isolated=process_isolated,
            accepted=accepted[0],
            outputs=outputs[0],
            draft=state["draft"],
        )
    finally:
        worker.close()
        _trim(pool, allocator, req.req_pool_idx, 0, int(info.seq_lens[0]))
        pool.free(req)


def ssd_repair_lifecycles(args, target, tokenizer, template_req):
    """Exercise real process repair and strict neural waits at BS1/4/16."""
    process_args = copy.copy(args)
    process_args.speculative_standalone_mode = "ssd"
    process_args.speculative_ssd_wait_ms = 0
    process_args.speculative_ssd_branch_accept_lengths = [2]
    worker = StandaloneWorker(process_args, target, tokenizer)
    pool, allocator = target.get_memory_pool()
    before = pool.available_size(), allocator.available_size()
    records = []
    try:
        for size in (1, 4, 16):
            initial = worker.snapshot()
            reqs = []
            for i in range(size):
                req = copy.copy(template_req)
                req.rid = f"repair-{size}-{i}"
                req.output_ids = []
                req.req_pool_idx = None
                req.seqlen = 1
                req.finished = lambda: False
                reqs.append(req)
            rows = np.asarray(pool.alloc(reqs), np.int32)
            assert (
                _allocate(pool, allocator, rows, np.zeros(size, np.int32), np.ones(size, np.int32))
                is not None
            )
            info = SimpleNamespace(
                reqs=reqs,
                input_ids=np.full(size, 10, np.int32),
                seq_lens=np.ones(size, np.int32),
                seq_lens_sum=size,
                req_pool_indices=rows,
            )
            batch = SimpleNamespace(reqs_info=[info])
            try:
                for req in reqs:
                    worker.open(req)
                for round_id in range(2):
                    if round_id:
                        assert (
                            _allocate(
                                pool, allocator, rows, info.seq_lens.copy(), np.ones(size, np.int32)
                            )
                            is not None
                        )
                        info.seq_lens += 1
                        info.seq_lens_sum += size
                        info.input_ids = np.array([req.output_ids[-1] for req in reqs], np.int32)
                        for req in reqs:
                            req.seqlen = 1 + len(req.output_ids)
                    verified = worker.verify(batch)
                    assert verified is not None
                    _, outputs, accepted, widths, _ = verified
                    assert accepted == [3] * size
                    assert outputs == [[0, 0, 0, 0]] * size
                    for i, req in enumerate(reqs):
                        previous = len(req.output_ids)
                        req.output_ids.extend(outputs[i])
                        if round_id == 1:
                            req.finished = lambda: True
                        worker.finish_verify(
                            batch, i, len(outputs[i]), accepted[i], widths[i], outputs[i]
                        )
                        worker.commit(req, previous)
                final = worker.snapshot()
                assert final.get("ngram_candidates", 0) == initial.get("ngram_candidates", 0)
                misses = final["draft"].get("branch_misses", 0) - initial["draft"].get(
                    "branch_misses", 0
                )
                assert misses == size
                assert final["model_candidates"] - initial.get("model_candidates", 0) == 6 * size
                assert (
                    final["ssd_neural_verify_batches"] - initial.get("ssd_neural_verify_batches", 0)
                    == 2
                )
                records.append(
                    dict(
                        bs=size,
                        rounds=2,
                        repaired_branch_misses=misses,
                        neural_candidates=6 * size,
                        ngram_candidates=0,
                        output_match=True,
                        wait_us=final.get("ssd_neural_wait_us", 0)
                        - initial.get("ssd_neural_wait_us", 0),
                    )
                )
            finally:
                for req, end in zip(reqs, info.seq_lens, strict=True):
                    worker.discard(req)
                    _trim(pool, allocator, req.req_pool_idx, 0, int(end))
                    pool.free(req)
        assert before == (pool.available_size(), allocator.available_size())
        return records
    finally:
        worker.close()


def run(directory):
    assert jax.default_backend() == "cpu" and len(jax.devices()) == 8
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="ssd-qwen3-") as model_dir:
        config = Qwen3Config(
            vocab_size=256,
            hidden_size=1024,
            intermediate_size=1024,
            num_hidden_layers=1,
            num_attention_heads=8,
            num_key_value_heads=4,
            head_dim=128,
            max_position_embeddings=128,
            architectures=["Qwen3ForCausalLM"],
        )
        config.save_pretrained(model_dir)
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=Tokenizer(WordLevel({str(i): i for i in range(256)}, unk_token="0")),
            unk_token="0",
        )
        tokenizer.save_pretrained(model_dir)
        args = ServerArgs(
            model_path=model_dir,
            device="cpu",
            tp_size=4,
            device_indexes=[0, 1, 2, 3],
            attention_backend="native",
            load_format="dummy",
            dtype="bfloat16",
            max_total_tokens=1024,
            max_running_requests=16,
            context_length=128,
            page_size=4,
            disable_precompile=True,
            skip_tokenizer_init=True,
            precompile_token_paddings=[4, 8, 16, 32, 64],
            precompile_bs_paddings=[1, 2, 4, 8, 16],
            chunked_prefill_size=64,
        )
        target_mesh = create_device_mesh([1, 4], [1, 1], device_indexes=[0, 1, 2, 3])
        with jax.set_mesh(target_mesh):
            target = ModelWorker(args, target_mesh)
        external_args = copy.copy(args)
        external_args.speculative_standalone_mode = "ssd"
        external_args.speculative_draft_device_indexes = [6, 7]
        external_args.speculative_draft_model_path = model_dir
        external = SSDDraftEngine(
            external_args,
            tokenizer.get_vocab(),
            target.model_config.hf_config.architectures,
            target.model_config.vocab_size,
        )
        try:
            target_cases = compile_shapes(target, 1)
            cached_verify_cases = compile_cached_verify_shapes(target)
            draft_cases = compile_shapes(external.draft, 2)
            split_cases = compile_split_shapes(external.draft)
        finally:
            external.close()

        split_pipeline = split_pipeline_aot(external, directory)
        params = SimpleNamespace(
            top_k=1,
            min_new_tokens=0,
            frequency_penalty=0,
            presence_penalty=0,
            repetition_penalty=1,
            logit_bias=None,
            max_new_tokens=32,
        )
        template_req = SimpleNamespace(
            rid="aot",
            sampling_params=params,
            origin_input_ids=[10],
            output_ids=[],
            grammar=None,
            return_logprob=False,
            return_output_logprob_only=False,
            return_hidden_states=False,
            return_routed_experts=False,
            to_finish=None,
            finished=lambda: False,
            seqlen=1,
            req_pool_idx=None,
        )
        persistent = persistent_reference(target, external.draft, template_req)
        transport_lifecycles = {
            mode: transport_lifecycle(external_args, target, tokenizer, template_req, mode)
            for mode in ("serial", "ssd")
        }
        repair_lifecycles = ssd_repair_lifecycles(external_args, target, tokenizer, template_req)
        report = dict(
            backend="cpu",
            target_tp=4,
            draft_tp=2,
            config=config.to_dict(),
            target_cases=target_cases,
            cached_verify_cases=cached_verify_cases,
            draft_cases=draft_cases,
            split_step_cases=split_cases,
            split_pipeline=split_pipeline,
            persistent_reference=persistent,
            transport_lifecycles=transport_lifecycles,
            ssd_repair_lifecycles=repair_lifecycles,
            target_aot_executables=dump_executables(target, directory, "target"),
            target_step_aot_executables=dump_dispatcher(
                target._ssd_target_step.dispatcher, directory, "target-step"
            ),
            draft_aot_executables=dump_executables(external.draft, directory, "draft"),
            split_step_aot_executables=dump_dispatcher(
                external.draft._ssd_step.dispatcher, directory, "draft-step"
            ),
        )
        (directory / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(
            json.dumps(
                {key: value for key, value in report.items() if key != "config"},
                indent=2,
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    run(parser.parse_args().output_dir)
