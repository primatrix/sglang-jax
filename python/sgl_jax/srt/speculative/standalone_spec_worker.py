"""Full-model Draft adapter for the shared recurrent speculative decoder.

The scheduler, allocation, verification, acceptance and relay state are the
same as EAGLE3. Only prompt ingestion and the Draft's token positions differ:
a standalone language model consumes unshifted tokens and owns its weights.
"""

import copy
from functools import partial

import jax
import numpy as np
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P

from sgl_jax.srt.hf_transformers_utils import get_tokenizer
from sgl_jax.srt.model_executor.forward_batch_info import CaptureHiddenMode, ForwardMode
from sgl_jax.srt.speculative.draft_extend_fused import (
    _build_eagle3_recurrent_draft_extend,
    _make_forward_batch,
    _prepare_device_array,
    _prepare_logits_metadata,
)
from sgl_jax.srt.speculative.eagle_draft_worker import EagleDraftWorker
from sgl_jax.srt.speculative.eagle_info import EagleDraftInput
from sgl_jax.srt.speculative.eagle_worker import EAGLEWorker


class StandaloneDraftWorker(EagleDraftWorker):
    def _share_embed_head(self, target_worker):
        # Qwen3-0.6B and Qwen3-32B have different hidden sizes. Keep the full
        # Draft checkpoint, including its own embedding and output head.
        if (
            self.model_config.hf_config.architectures != ["Qwen3ForCausalLM"]
            or target_worker.model_config.hf_config.architectures != ["Qwen3ForCausalLM"]
            or self.model_config.vocab_size != target_worker.model_config.vocab_size
        ):
            raise ValueError("STANDALONE requires Qwen3 models with identical vocabularies")
        tokenizers = [
            get_tokenizer(
                path,
                tokenizer_revision=revision,
                trust_remote_code=self.server_args.trust_remote_code,
                tokenizer_backend=self.server_args.tokenizer_backend,
            )
            for path, revision in (
                (self.server_args.model_path, self.server_args.revision),
                (
                    self.server_args.speculative_draft_model_path,
                    self.server_args.speculative_draft_model_revision,
                ),
            )
        ]
        if tokenizers[0].get_vocab() != tokenizers[1].get_vocab():
            raise ValueError("STANDALONE requires identical token-ID mappings")

    @partial(jax.profiler.annotate_function, name="standalone/serial/draft/prefill")
    def draft_extend_for_prefill(self, model_worker_batch, hidden_states, next_token_ids):
        # Unlike EAGLE's shifted prompt, compute the original prompt KV. The
        # first decode consumes the sampled Target anchor after allocation.
        work = copy.copy(model_worker_batch)
        work.forward_batch = None
        work.spec_info_padded = None
        work.capture_hidden_mode = CaptureHiddenMode.NULL
        self._worker.forward_batch_generation(work, skip_sample=True)
        sel = np.asarray(model_worker_batch.logits_indices_selector)
        verified = np.asarray(jax.device_get(next_token_ids))[sel]
        model_worker_batch.spec_info_padded = EagleDraftInput(
            verified_id=verified,
            topk_index=verified[:, None],
            topk_p=np.ones((len(sel), 1), dtype=np.float32),
            hidden_states=np.zeros((len(sel), self.model_config.hidden_size), dtype=np.float32),
            allocate_lens=np.asarray(model_worker_batch.seq_lens)[sel],
            num_tokens_per_batch=np.asarray(1, dtype=np.int32),
            num_tokens_for_logprob_per_batch=np.asarray(1, dtype=np.int32),
        )

    @partial(jax.profiler.annotate_function, name="standalone/serial/draft/bootstrap_or_reuse")
    def prepare_for_fused_verify(self, model_worker_batch):
        self.padding_for_decode(model_worker_batch, map_hot_token_ids=False)
        spec = model_worker_batch.spec_info_padded
        if self._has_precomputed_recurrent_chain(spec.topk_index):
            return None

        # Bootstrap uses the SAME fused recurrent Draft executable builder as
        # steady state: one extend of the anchor, then device-resident decode.
        work = copy.copy(model_worker_batch)
        work.forward_mode = ForwardMode.EXTEND
        work.input_ids = spec.verified_id
        work.positions = np.maximum(work.seq_lens - 1, 0)
        work.extend_seq_lens = (work.seq_lens > 0).astype(np.int32)
        work.extend_prefix_lens = work.positions
        work.logits_indices = np.arange(len(work.seq_lens), dtype=np.int32)
        work.out_cache_loc = np.full(len(work.seq_lens), -1, dtype=np.int32)
        work.capture_hidden_mode = CaptureHiddenMode.FULL
        runner = self.draft_model_runner
        runner.attn_backend.forward_metadata = runner.attn_backend.get_eagle_base_metadata(work)
        forward = _make_forward_batch(work, runner)
        logits = _prepare_logits_metadata(work, self.mesh, include_accept_lens=False)
        data = NamedSharding(self.mesh, P("data"))
        allocated = _prepare_device_array(spec.allocate_lens, data)
        if not hasattr(self, "_standalone_bootstrap"):
            self._standalone_bootstrap = _build_eagle3_recurrent_draft_extend(
                self.speculative_num_steps, self.topk, standalone=True, bootstrap=True
            )
        with jax.set_mesh(self.mesh):
            hidden, chain, updates, _ = self._standalone_bootstrap(
                runner._model_def,
                runner._model_state_def,
                tuple(runner.model_state_leaves),
                forward,
                runner.memory_pools,
                logits,
                None,
                _prepare_device_array(work.logits_indices, data),
                forward.seq_lens,
                allocated,
                forward.input_ids,
                forward.seq_lens,
                None,
                None,
                None,
                None,
                num_steps=self.speculative_num_steps,
                update_relay=False,
                dp_size=work.dp_size,
            )
        runner.memory_pools.replace_all(updates)
        spec.topk_index = chain
        spec.topk_p = np.ones(chain.shape, dtype=np.float32)
        spec.hidden_states = hidden
        return None


class StandaloneSpecWorker(EAGLEWorker):
    def __init__(self, server_args, target_worker):
        if (
            server_args.speculative_eagle_topk != 1
            or server_args.speculative_num_steps < 2
            or server_args.speculative_num_draft_tokens != server_args.speculative_num_steps + 1
        ):
            raise ValueError("Serial STANDALONE requires a linear chain with at least two steps")
        super().__init__(
            server_args,
            target_worker,
            draft_worker=StandaloneDraftWorker(server_args, target_worker),
        )
