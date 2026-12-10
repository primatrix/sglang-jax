"""Compile real Qwen3 SSD forwards on eight local CPU devices.

USE_DEVICE_TYPE=cpu JAX_PLATFORMS=cpu JAX_NUM_CPU_DEVICES=8 \
SGLANG_JAX_AOT_DISPATCH=1 python benchmark/ssd/cpu_aot_smoke.py --output-dir /tmp/ssd-aot

The small dummy-weight model uses native attention. This checks CPU XLA AOT,
model/metadata interfaces and disjoint meshes, not TPU Pallas lowering.
"""

import argparse
import copy
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import jax
import numpy as np
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast, Qwen3Config

from sgl_jax.srt.managers.tp_worker import ModelWorker
from sgl_jax.srt.server_args import ServerArgs
from sgl_jax.srt.speculative.external_stream_worker import (
    ExternalStreamWorker,
    _allocate,
    _predict,
    _trim,
    _worker_batch,
)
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
            cases.append(dict(bs=bs, mode="decode" if decode else "extend", top_k=top_k))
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
        external_args.speculative_draft_device_indexes = [6, 7]
        external_args.speculative_draft_model_path = model_dir
        external = ExternalStreamWorker(external_args, target, tokenizer)
        try:
            target_cases = compile_shapes(target, 1)
            draft_cases = compile_shapes(external.draft, 2)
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
            external.open(req)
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
            _, outputs, accepted, widths, _ = external.verify(batch)
            req.output_ids.extend(outputs[0])
            external.finish_verify(batch, 0, len(outputs[0]), accepted[0], widths[0], outputs[0])
            external.commit(req, 0)
            assert external.stats["branch_ready_hits"] == 1
            external.discard(req)
        finally:
            external.close()
        assert not external.draft_kv.references
        assert external.stats["draft_prepared_reused"] > 0
        report = dict(
            backend="cpu",
            target_tp=4,
            draft_tp=2,
            config=config.to_dict(),
            target_cases=target_cases,
            draft_cases=draft_cases,
            stats=external.snapshot(),
            target_aot_executables=dump_executables(target, directory, "target"),
            draft_aot_executables=dump_executables(external.draft, directory, "draft"),
            limitation="Reduced Qwen3 dummy weights and native attention; TPU kernels unverified.",
        )
        (directory / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(
            json.dumps({key: value for key, value in report.items() if key != "config"}, indent=2)
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    run(parser.parse_args().output_dir)
