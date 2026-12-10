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
    _draft_topk,
    _predict,
    _trim,
    _worker_batch,
)
from sgl_jax.srt.speculative.standalone_protocol import RequestKey
from sgl_jax.srt.speculative.standalone_worker import StandaloneWorker, _TargetRequest
from sgl_jax.srt.utils.mesh_utils import create_device_mesh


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
                    selected_ids=first.tolist(),
                )
            )
    return cases


def dump_executables(worker, directory, role):
    entries = worker.model_runner._run_model_dispatcher._cache.values()
    count = 0
    for entry in entries:
        assert isinstance(entry, tuple), "AOT silently fell back to checked JIT"
        executable = entry[0]
        for module in executable.hlo_modules():
            (directory / f"{role}-{count}.hlo.txt").write_text(module.to_string())
            count += 1
    assert count
    return count


def selection_aot(worker, directory):
    """Compile the separate selection boundary and check it against NumPy."""
    cases = []
    for bs in (1, 2, 4, 8, 16):
        vocab = worker.model_config.vocab_size
        # Unique scores exercise cross-shard selection without tie ambiguity.
        rng = np.random.default_rng(bs)
        values = np.stack([rng.permutation(vocab) for _ in range(bs)]).astype(np.float32)
        with jax.set_mesh(worker.mesh):
            logits = jax.device_put(values, NamedSharding(worker.mesh, P("data", "tensor")))
            executable = _draft_topk.lower(logits, worker.mesh, 2).compile()
            actual = np.asarray(executable(logits))
        np.testing.assert_array_equal(actual, np.argsort(-values, axis=-1)[:, :2])
        filename = f"draft-selection-bs{bs}.hlo.txt"
        (directory / filename).write_text(executable.as_text())
        cases.append(dict(bs=bs, vocab=vocab, hlo=filename, numpy_match=True))
    return cases


def serial_reference(target, draft):
    """Single-request synchronous draft/verify reference, outside the scheduler.

    Rebuilds prefixes for clarity: this is a correctness oracle, not a timing
    baseline with production-equivalent KV reuse.
    """

    def forward(worker, tokens, all_logits=False):
        pool, allocator = worker.get_memory_pool()
        req = SimpleNamespace(req_pool_idx=None)
        rows = np.array(pool.alloc([req]))
        slots = _allocate(pool, allocator, rows, np.array([0]), np.array([len(tokens)]))
        try:
            batch = _worker_batch(
                worker,
                0,
                rows,
                np.array([0]),
                [tokens],
                slots,
                verify_buckets=[1, 2, 4, 8, 16, 32, 64] if all_logits else None,
            )
            ids, _ = _predict(worker, batch, top_k=1)
            return ids[: len(tokens)] if all_logits else ids[:1]
        finally:
            _trim(pool, allocator, req.req_pool_idx, 0, len(tokens))
            pool.free(req)

    prompt = [10]
    oracle = []
    for _ in range(4):
        oracle.append(int(forward(target, prompt + oracle)[0]))
    candidates = []
    for _ in range(3):
        candidates.append(int(forward(draft, prompt + candidates)[0]))

    cases = []
    # Natural draft plus controlled mismatch positions cover every verify window.
    proposals = [("natural", candidates)]
    for accepted in range(4):
        proposal = oracle[:3].copy()
        if accepted < 3:
            proposal[accepted] = (proposal[accepted] + 1) % target.model_config.vocab_size
        proposals.append((f"accept_{accepted}", proposal))
    for name, proposal in proposals:
        predictions = forward(target, prompt + proposal, all_logits=True).tolist()
        accepted = next((i for i in range(3) if proposal[i] != predictions[i]), 3)
        emitted = proposal[:accepted] + [predictions[accepted]]
        assert emitted == oracle[: accepted + 1]
        if name.startswith("accept_"):
            assert accepted == int(name[-1])
        cases.append(dict(case=name, accepted=accepted, emitted=emitted, target_match=True))
    return dict(
        cases=cases,
        limitation="Single round; prefix recomputation; no scheduler or throughput comparison.",
    )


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
            harness.transport = SimpleNamespace(send=lambda _message: None)
            # Mirror the scheduler: reserve the newest anchor, which has no KV yet.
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
        limitation="Single request, dummy weights, no scheduler/thread comparison.",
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
            draft_cases = compile_shapes(external.draft, 2)
            # CPU-only ablation: do not change the serving bucket policy yet.
            manager = external.draft.compilation_manager
            original_buckets = manager.token_buckets
            try:
                manager.token_buckets = [1, 2, 4, 8, 16, 32, 64]
                small_bucket_cases = compile_shapes(external.draft, 2)
            finally:
                manager.token_buckets = original_buckets
            for original, small in zip(draft_cases, small_bucket_cases, strict=True):
                assert original["selected_ids"] == small["selected_ids"]
            selection_cases = selection_aot(external.draft, directory)
            standalone_reference = serial_reference(target, external.draft)
            # Use the real producer and model forward to fill all four branches.
            params = SimpleNamespace(
                top_k=1,
                min_new_tokens=0,
                frequency_penalty=0,
                presence_penalty=0,
                repetition_penalty=1,
                logit_bias=None,
                max_new_tokens=32,
            )
            req = SimpleNamespace(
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
            external.open(req.rid, req.origin_input_ids)
            with external.condition:
                assert external.condition.wait_for(
                    lambda: external.stats["draft_failures"]
                    or (
                        len(external.requests["aot"].branches) == 4
                        and all(
                            node.stream.ahead >= 3
                            for node in external.requests["aot"].branches.values()
                        )
                    ),
                    timeout=90,
                ), "SSD branches did not become ready"
                assert external.stats["draft_failures"] == 0
            pool, allocator = target.get_memory_pool()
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
            verifier = object.__new__(StandaloneWorker)
            verifier.mode = "ssd"
            verifier.target = target
            verifier.condition = threading.Condition()
            verifier.stats = Counter()
            verifier.draft_tokens = 3
            verifier.wait_seconds = 0
            verifier.max_width = 64
            verifier.verify_buckets = [1, 2, 4, 8, 16, 32, 64]
            verifier.eligible = lambda _req: True
            verifier.transport = SimpleNamespace(send=lambda _message: None)
            verifier.requests = {
                req.rid: _TargetRequest(
                    RequestKey("aot", req.rid, 1),
                    req.origin_input_ids.copy(),
                    candidates=tuple(external.requests[req.rid].active.stream.candidates),
                )
            }
            _, outputs, accepted, widths, _ = verifier.verify(batch)
            req.output_ids.extend(outputs[0])
            verifier.finish_verify(batch, 0, len(outputs[0]), accepted[0], widths[0], outputs[0])
            external.commit(req.rid, 0, outputs[0], accepted[0], outputs[0][accepted[0]])
            assert external.stats["branch_ready_hits"] == 1
            external.discard(req.rid)
        finally:
            external.close()
        ssd_stats = external.snapshot()
        _trim(pool, allocator, req.req_pool_idx, 0, int(info.seq_lens[0]))
        pool.free(req)
        assert not external.draft_kv.references
        assert external.stats["draft_prepared_reused"] > 0

        # Reuse the loaded dual-mesh worker for one synchronous standalone round.
        external.mode = "serial"
        serial_req = copy.copy(req)
        serial_req.rid = "serial-aot"
        serial_req.output_ids = []
        serial_req.req_pool_idx = None
        external.open(serial_req.rid, serial_req.origin_input_ids)
        serial_rows = np.array(pool.alloc([serial_req]))
        _allocate(pool, allocator, serial_rows, np.array([0]), np.array([1]))
        serial_info = SimpleNamespace(
            reqs=[serial_req],
            input_ids=np.array([10]),
            seq_lens=np.array([1]),
            seq_lens_sum=1,
            req_pool_indices=serial_rows,
        )
        serial_batch = SimpleNamespace(reqs_info=[serial_info])
        serial_candidates, _ = external.generate(serial_req.rid, 0, 3)
        verifier.mode = "serial"
        verifier.requests = {
            serial_req.rid: _TargetRequest(
                RequestKey("aot", serial_req.rid, 1),
                serial_req.origin_input_ids.copy(),
                candidates=serial_candidates,
                candidate_complete=True,
                generate_requested=True,
            )
        }
        _, serial_outputs, serial_accepted, serial_widths, _ = verifier.verify(serial_batch)
        assert serial_outputs[0] == outputs[0]
        assert serial_accepted[0] == accepted[0]
        serial_req.output_ids.extend(serial_outputs[0])
        verifier.finish_verify(
            serial_batch,
            0,
            len(serial_outputs[0]),
            serial_accepted[0],
            serial_widths[0],
            serial_outputs[0],
        )
        external.commit(
            serial_req.rid,
            0,
            serial_outputs[0],
            serial_accepted[0],
            serial_outputs[0][serial_accepted[0]],
        )
        external.discard(serial_req.rid)
        _trim(pool, allocator, serial_req.req_pool_idx, 0, int(serial_info.seq_lens[0]))
        pool.free(serial_req)
        assert not external.draft_kv.references
        serial_lifecycle = dict(
            accepted=serial_accepted[0],
            outputs=serial_outputs[0],
            mode=external.snapshot()["mode"],
        )
        persistent = persistent_reference(target, external.draft, req)
        transport_lifecycles = {
            mode: transport_lifecycle(external_args, target, tokenizer, req, mode)
            for mode in ("serial", "ssd")
        }
        report = dict(
            backend="cpu",
            target_tp=4,
            draft_tp=2,
            config=config.to_dict(),
            target_cases=target_cases,
            draft_cases=draft_cases,
            draft_small_bucket_cases=small_bucket_cases,
            selection_cases=selection_cases,
            standalone_reference=standalone_reference,
            serial_lifecycle=serial_lifecycle,
            persistent_reference=persistent,
            transport_lifecycles=transport_lifecycles,
            stats=ssd_stats,
            target_aot_executables=dump_executables(target, directory, "target"),
            draft_aot_executables=dump_executables(external.draft, directory, "draft"),
            limitation="Reduced Qwen3 dummy weights and native attention; TPU kernels unverified.",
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
