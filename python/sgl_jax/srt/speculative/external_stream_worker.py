"""Greedy drafting and verification on two disjoint native TPU meshes."""

import copy
import logging
import threading
from collections import Counter
from dataclasses import dataclass, field
from itertools import islice

import jax
import jax.numpy as jnp
import numpy as np

from sgl_jax.srt.hf_transformers_utils import get_tokenizer
from sgl_jax.srt.managers.schedule_batch import ModelWorkerBatch, acc_global_bid
from sgl_jax.srt.managers.tp_worker import ModelWorker
from sgl_jax.srt.model_executor.forward_batch_info import CaptureHiddenMode, ForwardMode
from sgl_jax.srt.speculative.external_stream_state import (
    DraftStream,
    first_released_slot,
    verify_greedy,
)
from sgl_jax.srt.utils.common_utils import pad_to_bucket
from sgl_jax.srt.utils.mesh_utils import create_device_mesh

logger = logging.getLogger(__name__)


def _pad(values, size, fill=0):
    result = np.full(size, fill, dtype=np.int32)
    result[: len(values)] = values
    return result


def _allocate(pool, allocator, rows, starts, widths):
    count = int(widths.sum())
    ends = starts + widths
    if allocator.page_size == 1:
        slots = allocator.alloc(count)
    else:
        last = [
            int(pool.req_to_token[row, start - 1]) if start else -1
            for row, start in zip(rows, starts, strict=True)
        ]
        slots = allocator.alloc_extend(starts.tolist(), ends.tolist(), last, count)
    if slots is not None:
        offset = 0
        for row, start, end, width in zip(rows, starts, ends, widths, strict=True):
            pool.write((int(row), slice(start, end)), slots[offset : offset + width])
            offset += width
    return slots


def _trim(pool, allocator, row, keep, end):
    slots = pool.req_to_token[row]
    release_from = first_released_slot(keep, allocator.page_size)
    if release_from < end:
        allocator.free(slots[release_from:end].copy())
    slots[keep:end] = 0


def _worker_batch(worker, bid, rows, starts, tokens, slots, *, decode=False, verify_buckets=None):
    pool, allocator = worker.get_memory_pool()
    token_buckets, bs_buckets, cache_buckets = worker.get_precompile_paddings()
    widths = np.array([len(ids) for ids in tokens], dtype=np.int32)
    ends = starts + widths
    count = int(widths.sum())
    batch_size, bucket = pad_to_bucket(len(rows), bs_buckets)
    if decode:
        num_tokens = batch_size
        logits_indices = None
    else:
        num_tokens, _ = pad_to_bucket(count, verify_buckets or token_buckets)
        logits_indices = (
            np.arange(num_tokens, dtype=np.int32)
            if verify_buckets
            else _pad(np.cumsum(widths) - 1, batch_size)
        )

    cache_loc = np.zeros(cache_buckets[bucket], dtype=np.int32)
    page_size = allocator.page_size
    offset = 0
    for row, end in zip(rows, ends, strict=True):
        page_starts = pool.req_to_token[row, :end:page_size]
        size = len(page_starts) * page_size
        cache_loc[offset : offset + size : page_size] = page_starts
        offset += size

    return ModelWorkerBatch(
        bid=bid,
        forward_mode=ForwardMode.DECODE if decode else ForwardMode.EXTEND,
        input_ids=_pad(np.concatenate(tokens), num_tokens),
        real_input_ids_len=count,
        seq_lens=_pad(ends, batch_size),
        out_cache_loc=_pad(slots, num_tokens, -1),
        req_pool_indices=_pad(rows, batch_size),
        sampling_info=None,
        positions=_pad(
            np.concatenate(
                [np.arange(start, end) for start, end in zip(starts, ends, strict=True)]
            ),
            num_tokens,
        ),
        cache_loc=cache_loc,
        return_logprob=False,
        return_output_logprob_only=False,
        top_logprobs_nums=None,
        token_ids_logprobs=None,
        extend_seq_lens=None if decode else _pad(widths, batch_size),
        extend_prefix_lens=None if decode else _pad(starts, batch_size),
        extend_logprob_start_lens=None,
        extend_input_logprob_token_ids=None,
        logits_indices=logits_indices,
        real_bs=len(rows),
        real_bs_per_dp=[len(rows)],
        logits_indices_selector=np.arange(len(rows), dtype=np.int32),
        per_dp_bs_size=batch_size,
        capture_hidden_mode=CaptureHiddenMode.NULL,
    )


def _predict(worker, batch):
    with jax.set_mesh(worker.mesh):
        logits, _, misses = worker.forward_batch_generation(batch, skip_sample=True)
        ids = jax.device_get(jnp.argmax(logits.next_token_logits, axis=-1))
    return np.asarray(ids), misses


@dataclass(eq=False)
class _DraftRequest:
    stream: DraftStream
    req_pool_idx: int | None = None
    processed: list[int] = field(default_factory=list)
    confirmed_len: int = 0
    generation: int = -1
    failed: bool = False


class ExternalStreamWorker:
    def __init__(self, args, target, tokenizer):
        self.target = target
        self.capacity = args.speculative_stream_buffer_tokens
        self.wait_seconds = args.speculative_stream_wait_ms / 1000
        target_token_buckets, _, _ = target.get_precompile_paddings()
        self.max_width = min(args.speculative_num_draft_tokens, target_token_buckets[-1])
        self.verify_buckets = sorted(
            {1 << power for power in range(self.max_width.bit_length())} | {self.max_width}
        )
        self.requests: dict[str, _DraftRequest] = {}
        self.stats = Counter()
        self.condition = threading.Condition()

        mesh = create_device_mesh(
            [1, args.tp_size], [1, 1], device_indexes=args.speculative_draft_device_indexes
        )
        if set(mesh.devices.flat) & set(target.mesh.devices.flat):
            raise ValueError("STANDALONE requires disjoint target and draft devices")
        if target.model_config.hf_config.architectures != ["Qwen3ForCausalLM"]:
            raise ValueError("STANDALONE currently supports Qwen3ForCausalLM")
        draft_tokenizer = get_tokenizer(
            args.speculative_draft_model_path,
            tokenizer_revision=args.speculative_draft_model_revision,
            trust_remote_code=args.trust_remote_code,
            tokenizer_backend=args.tokenizer_backend,
        )
        if tokenizer.get_vocab() != draft_tokenizer.get_vocab():
            raise ValueError("STANDALONE requires the same target and draft token-ID mapping")

        draft_args = copy.copy(args)
        draft_args.model_path = args.speculative_draft_model_path
        draft_args.revision = args.speculative_draft_model_revision
        draft_args.device_indexes = args.speculative_draft_device_indexes
        draft_args.speculative_algorithm = None
        draft_args.quantization = None
        draft_args.skip_tokenizer_init = True
        with jax.set_mesh(mesh):
            self.draft = ModelWorker(draft_args, mesh)
        if (
            self.draft.model_config.hf_config.architectures != ["Qwen3ForCausalLM"]
            or self.draft.model_config.vocab_size != target.model_config.vocab_size
        ):
            raise ValueError("STANDALONE requires a Qwen3 draft with the target vocabulary size")
        self.draft_pool, self.draft_allocator = self.draft.get_memory_pool()
        token_buckets, _, _ = self.draft.get_precompile_paddings()
        self.prefill_chunk = min(256, token_buckets[-1])
        logger.info(
            "STANDALONE target devices=%s, draft devices=%s",
            list(target.mesh.devices.flat),
            list(mesh.devices.flat),
        )
        threading.Thread(target=self._produce, name="external-draft", daemon=True).start()

    @staticmethod
    def eligible(req):
        params = req.sampling_params
        return (
            params.top_k == 1
            and params.min_new_tokens == 0
            and params.frequency_penalty == params.presence_penalty == 0
            and params.repetition_penalty == 1
            and not params.logit_bias
            and req.grammar is None
            and not req.return_logprob
            and not req.return_output_logprob_only
            and not req.return_hidden_states
            and not req.return_routed_experts
            and req.to_finish is None
        )

    def open(self, req):
        if self.eligible(req):
            with self.condition:
                if req.rid not in self.requests:
                    prefix = list(req.origin_input_ids) + req.output_ids
                    self.requests[req.rid] = _DraftRequest(DraftStream(prefix, self.capacity))
                    self.condition.notify_all()

    def commit(self, req, previous_output_len):
        with self.condition:
            state = self.requests.get(req.rid)
            if state is None:
                return
            if req.finished():
                del self.requests[req.rid]
            elif not state.failed:
                generation = state.stream.generation
                state.stream.commit(req.output_ids[previous_output_len:])
                self.stats["draft_resets"] += int(state.stream.generation != generation)
            self.condition.notify_all()

    def discard(self, req):
        with self.condition:
            self.requests.pop(req.rid, None)
            self.condition.notify_all()

    def _produce(self):
        owned = set()
        while True:
            with self.condition:
                retired = owned.difference(self.requests.values())
                selected = next(
                    (
                        (rid, state)
                        for rid, state in self.requests.items()
                        if not state.failed and state.stream.ahead < self.capacity
                    ),
                    None,
                )
                if selected is None and not retired:
                    self.condition.wait()
                    continue
                if selected is not None:
                    rid, state = selected
                    self.requests[rid] = self.requests.pop(rid)
                    stream = state.stream
                    generation = stream.generation
                    committed_len = len(stream.committed)
                    position = committed_len + stream.ahead
                    # Previously committed tokens survive every rollback. In
                    # steady state copy only the new input, not the prompt.
                    start = len(state.processed)
                    if generation != state.generation:
                        start = min(start, state.confirmed_len, position - 1)
                    start = max(0, start)
                    end = min(position, start + max(self.prefill_chunk, self.capacity + 1))
                    suffix = stream.committed[start:end] + list(
                        islice(
                            stream.candidates,
                            max(0, start - committed_len),
                            max(0, end - committed_len),
                        )
                    )

            for old in retired:
                self._free_draft(old)
            owned.difference_update(retired)
            if selected is None:
                continue

            owned.add(state)
            try:
                with jax.profiler.TraceAnnotation("standalone_draft", request_id=rid):
                    token = self._draft_step(
                        state, start, suffix, committed_len, position, generation
                    )
            except Exception:
                logger.exception("Standalone draft failed for request %s", rid)
                self._free_draft(state)
                with self.condition:
                    state.failed = True
                    state.stream.candidates.clear()
                    self.stats["draft_failures"] += 1
                    self.condition.notify_all()
                continue
            if token is not None:
                with self.condition:
                    if self.requests.get(rid) is state and stream.publish(
                        generation, position, token
                    ):
                        self.stats["draft_published"] += 1
                        self.condition.notify_all()
                    else:
                        self.stats["draft_discarded"] += 1

    def _free_draft(self, state):
        if state.req_pool_idx is not None:
            _trim(
                self.draft_pool, self.draft_allocator, state.req_pool_idx, 0, len(state.processed)
            )
            self.draft_pool.free(state)
            state.processed.clear()

    def _draft_step(self, state, start, suffix, committed_len, position, generation):
        if not suffix or position >= self.draft.max_req_len:
            raise ValueError("Draft context exhausted")
        if state.req_pool_idx is None and self.draft_pool.alloc([state]) is None:
            raise RuntimeError("Draft request pool exhausted")
        row = state.req_pool_idx
        if state.generation != generation:
            keep = start
            compare_len = min(len(suffix), position - start - 1)
            for old, new in zip(state.processed[start:], suffix[:compare_len]):
                if old != new:
                    break
                keep += 1
            _trim(self.draft_pool, self.draft_allocator, row, keep, len(state.processed))
            del state.processed[keep:]
            state.generation = generation

        consumed = len(state.processed) - start
        ids = suffix[consumed : consumed + self.prefill_chunk]
        start += consumed
        rows = np.array([row], dtype=np.int32)
        starts = np.array([start], dtype=np.int32)
        slots = _allocate(self.draft_pool, self.draft_allocator, rows, starts, np.array([len(ids)]))
        if slots is None:
            raise RuntimeError("Draft KV exhausted")
        state.processed.extend(ids)
        state.confirmed_len = min(committed_len, len(state.processed))
        batch = _worker_batch(
            self.draft, 0, rows, starts, [ids], slots, decode=start > 0 and len(ids) == 1
        )
        predictions, _ = _predict(self.draft, batch)
        return int(predictions[0]) if len(state.processed) == position else None

    def verify(self, batch):
        info = batch.reqs_info[0]
        reqs = info.reqs
        if not reqs or len(reqs) > self.max_width or any(not self.eligible(req) for req in reqs):
            return None
        with self.condition:
            states = [self.requests.get(req.rid) for req in reqs]
            if len(states) == 1 and states[0] is not None and self.wait_seconds > 0:
                state = states[0]
                self.condition.wait_for(
                    lambda: state.failed or bool(state.stream.candidates),
                    timeout=self.wait_seconds,
                )
            budget = self.max_width - len(reqs)
            candidates = []
            for req, state in zip(reqs, states, strict=True):
                remaining = req.sampling_params.max_new_tokens - len(req.output_ids)
                limit = max(0, min(remaining, budget + 1, self.target.max_req_len - req.seqlen))
                ready = list(islice(state.stream.candidates, limit)) if state else []
                candidates.append(ready)
                budget -= max(0, len(ready) - 1)
            if not any(candidates):
                self.stats["target_only_steps"] += 1
                return None

        # The scheduler already reserved the anchor. [anchor, d1, ..., d(K-1)]
        # produces K predictions and lets the stream continue across all-match windows.
        widths = np.array([max(1, len(ids)) for ids in candidates], dtype=np.int32)
        rows = info.req_pool_indices
        pool, allocator = self.target.get_memory_pool()
        starts = info.seq_lens.copy()
        if _allocate(pool, allocator, rows, starts, widths - 1) is None:
            with self.condition:
                self.stats["target_kv_fallbacks"] += 1
            return None
        inputs = [
            [int(anchor), *ids[:-1]] for anchor, ids in zip(info.input_ids, candidates, strict=True)
        ]
        slots = np.concatenate(
            [
                pool.req_to_token[row, start - 1 : start + width - 1]
                for row, start, width in zip(rows, starts, widths, strict=True)
            ]
        )
        decode = bool(np.all(widths == 1))
        work = _worker_batch(
            self.target,
            acc_global_bid(),
            rows,
            starts - 1,
            inputs,
            slots,
            decode=decode,
            verify_buckets=self.verify_buckets,
        )
        with jax.profiler.TraceAnnotation("standalone_target_verify"):
            predictions, misses = _predict(self.target, work)

        offset = 0
        outputs, accepted = [], []
        for ids, width in zip(candidates, widths, strict=True):
            selected = predictions[offset : offset + width]
            tokens, count = verify_greedy(ids, selected) if ids else ([int(selected[0])], 0)
            outputs.append(tokens)
            accepted.append(count)
            offset += width
        with self.condition:
            self.stats["verify_steps"] += 1
            self.stats["verified_candidates"] += sum(map(len, candidates))
        return work.bid, outputs, accepted, widths, misses

    def finish_verify(self, batch, index, committed_count, accepted_count, width):
        info = batch.reqs_info[0]
        req = info.reqs[index]
        start = int(info.seq_lens[index])
        keep = start + committed_count - 1
        pool, allocator = self.target.get_memory_pool()
        _trim(pool, allocator, req.req_pool_idx, keep, start + width - 1)
        info.seq_lens[index] = keep
        info.seq_lens_sum += committed_count - 1
        req.kv_committed_len = req.kv_allocated_len = keep
        with self.condition:
            self.stats["accepted_candidates"] += min(committed_count, accepted_count)

    def snapshot(self):
        with self.condition:
            return {
                **self.stats,
                "active_requests": len(self.requests),
                "queued_candidates": sum(state.stream.ahead for state in self.requests.values()),
            }
