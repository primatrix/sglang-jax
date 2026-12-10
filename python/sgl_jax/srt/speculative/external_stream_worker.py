"""Greedy drafting and verification on two disjoint native TPU meshes."""

import copy
import logging
import threading
from collections import Counter
from dataclasses import dataclass
from functools import partial
from itertools import islice

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import PartitionSpec as P

from sgl_jax.srt.hf_transformers_utils import get_tokenizer
from sgl_jax.srt.managers.schedule_batch import ModelWorkerBatch, acc_global_bid
from sgl_jax.srt.managers.tp_worker import ModelWorker
from sgl_jax.srt.model_executor.forward_batch_info import CaptureHiddenMode, ForwardMode
from sgl_jax.srt.speculative.external_stream_kv import DraftKV
from sgl_jax.srt.speculative.external_stream_state import (
    DraftNode,
    DraftRequest,
    DraftStream,
    first_released_slot,
    ngram_proposals,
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


@partial(jax.jit, static_argnames=("mesh", "count"))
def _draft_topk(logits, mesh, count):
    """Exchange only local winners across vocabulary shards."""

    # Both gathers give every TP rank identical values and global token IDs.
    @partial(
        jax.shard_map,
        mesh=mesh,
        in_specs=P("data", "tensor"),
        out_specs=P("data", None),
        check_vma=False,
    )
    def select(local_logits):
        values, ids = jax.lax.top_k(local_logits, min(count, local_logits.shape[-1]))
        ids += jax.lax.axis_index("tensor") * local_logits.shape[-1]
        values = jax.lax.all_gather(values, "tensor", axis=1, tiled=True)
        ids = jax.lax.all_gather(ids, "tensor", axis=1, tiled=True)
        _, winners = jax.lax.top_k(values, count)
        return jnp.take_along_axis(ids, winners, axis=1)

    return select(logits)


def _predict_async(worker, batch, top_k=1):
    with jax.set_mesh(worker.mesh):
        logits, _, misses = worker.forward_batch_generation(batch, skip_sample=True)
        if top_k == 1:
            ids = jnp.argmax(logits.next_token_logits, axis=-1)
        else:
            top_k = min(top_k, logits.next_token_logits.shape[-1])
            ids = _draft_topk(logits.next_token_logits, worker.mesh, top_k)
    ids.copy_to_host_async()
    return ids, misses


def _predict(worker, batch, top_k=1):
    ids, misses = _predict_async(worker, batch, top_k)
    return np.asarray(jax.device_get(ids)), misses


@dataclass
class _PreparedDraft:
    selected: list
    work: ModelWorkerBatch
    starts: np.ndarray

    @property
    def nodes(self):
        return [item[2] for item in self.selected]

    def cancel(self, kv):
        kv.cancel(self.nodes, self.starts, np.ones(len(self.selected), dtype=np.int32))

    def matches(self, selected):
        return len(self.selected) == len(selected) and all(
            old[0] == new[0] and old[1] is new[1] and old[2] is new[2] and old[3:] == new[3:]
            for old, new in zip(self.selected, selected, strict=True)
        )


class ExternalStreamWorker:
    def __init__(self, args, target, tokenizer):
        self.target = target
        self.capacity = args.speculative_stream_buffer_tokens
        self.draft_tokens = args.speculative_num_draft_tokens - 1
        self.wait_seconds = args.speculative_stream_wait_ms / 1000
        target_token_buckets, _, _ = target.get_precompile_paddings()
        self.max_width = target_token_buckets[-1]
        self.verify_buckets = sorted(
            {1 << power for power in range(self.max_width.bit_length())} | {self.max_width}
        )
        self.requests: dict[str, DraftRequest] = {}
        self.stats = Counter()
        self.condition = threading.Condition()
        self.stopping = False

        mesh = create_device_mesh(
            [1, len(args.speculative_draft_device_indexes)],
            [1, 1],
            device_indexes=args.speculative_draft_device_indexes,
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
        draft_args.tp_size = len(args.speculative_draft_device_indexes)
        draft_args.max_running_requests = (args.max_running_requests or 32) * (
            self.draft_tokens + 2
        )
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
        self.draft_kv = DraftKV(self.draft_pool, self.draft_allocator)
        token_buckets, bs_buckets, _ = self.draft.get_precompile_paddings()
        self.draft_batch_limit = bs_buckets[-1]
        self.draft_token_limit = token_buckets[-1]
        self.prefill_chunk = min(256, token_buckets[-1])
        logger.info(
            "STANDALONE target devices=%s, draft devices=%s",
            list(target.mesh.devices.flat),
            list(mesh.devices.flat),
        )
        self.producer = threading.Thread(target=self._produce, name="external-draft", daemon=True)
        self.producer.start()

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
                    self.requests[req.rid] = DraftRequest(
                        DraftNode(DraftStream(prefix, self.capacity))
                    )
                    self.condition.notify_all()

    def commit(self, req, previous_output_len):
        with self.condition:
            state = self.requests.get(req.rid)
            if state is None:
                return
            if req.finished():
                del self.requests[req.rid]
            else:
                self.stats[state.commit(req.output_ids[previous_output_len:])] += 1
            self.condition.notify_all()

    def discard(self, req):
        with self.condition:
            self.requests.pop(req.rid, None)
            self.condition.notify_all()

    def close(self):
        with self.condition:
            self.stopping = True
            self.condition.notify_all()
        self.producer.join()

    def _live_nodes(self):
        live = set()
        for state in self.requests.values():
            for node in state.nodes():
                while node is not None and node not in live:
                    live.add(node)
                    node = node.source
        return live

    def _prepare_next_decode(self, selected):
        """Prepare only rows whose next input is the pending forward's prediction."""
        continuation = []
        with self.condition:
            for rid, state, node, end, position in selected:
                limit = (
                    len(state.window) + 1
                    if node is state.active and state.window is not None
                    else self.draft_tokens + 1
                )
                if (
                    self.requests.get(rid) is state
                    and node in state.nodes()
                    and end == position
                    and position == len(node.stream.committed) + node.stream.ahead
                    and node.stream.ahead + 1 < limit
                    and end < self.draft.max_req_len
                ):
                    continuation.append((rid, state, node, end + 1, position + 1))
        if not continuation:
            return None
        nodes = [item[2] for item in continuation]
        starts = np.array([len(node.processed) for node in nodes], dtype=np.int32)
        slots = self.draft_kv.reserve(nodes, [1] * len(nodes))
        if slots is None:
            self.stats["draft_prepare_kv_pressure"] += 1
            return None
        try:
            work = _worker_batch(
                self.draft,
                0,
                np.array([node.req_pool_idx for node in nodes], dtype=np.int32),
                starts,
                [[0] for _ in nodes],
                slots,
                decode=True,
            )
        except Exception:
            self.draft_kv.cancel(nodes, starts, [1] * len(nodes))
            raise
        return _PreparedDraft(continuation, work, starts)

    def _produce(self):
        owned = set()
        prepared = None
        while True:
            with self.condition:
                if self.stopping:
                    if prepared is not None:
                        prepared.cancel(self.draft_kv)
                    for node in owned:
                        self.draft_kv.free(node)
                    return
                for state in self.requests.values():
                    active = state.active
                    if state.window is None and active.stream.ahead >= self.draft_tokens:
                        state.plan(list(islice(active.stream.candidates, self.draft_tokens)))
                    self.stats["branches_created"] += state.prepare_branches(self.capacity)
                live = self._live_nodes()
                # Cancel before reclaiming any row referenced by the reservation.
                if prepared is not None and any(node not in live for node in prepared.nodes):
                    prepared.cancel(self.draft_kv)
                    prepared = None
                    self.stats["draft_prepared_discarded"] += 1
                for node in owned - live:
                    self.draft_kv.free(node)
                owned.intersection_update(live)
                selected, inputs = [], []
                budget = self.draft_token_limit
                for rid, state in list(self.requests.items()):
                    # Advance every ready branch at the same autoregressive depth.
                    # The active chain also predicts the all-accepted bonus.
                    for node in state.nodes():
                        limit = (
                            len(state.window) + 1
                            if node is state.active and state.window is not None
                            else self.draft_tokens + 1
                        )
                        if node.failed or node.stream.ahead >= limit:
                            continue
                        if len(selected) >= self.draft_batch_limit or budget == 0:
                            break
                        if not self.draft_kv.initialize(node):
                            self.stats["draft_row_pressure"] += 1
                            continue
                        owned.add(node)
                        prefix = node.stream.committed
                        position = len(prefix) + node.stream.ahead
                        start = len(node.processed)
                        if start >= self.draft.max_req_len or start >= position:
                            continue
                        # Score every candidate position, including n-gram inputs.
                        width = (
                            min(self.prefill_chunk, len(prefix) - start)
                            if start < len(prefix)
                            else 1
                        )
                        end = min(start + width, start + budget, self.draft.max_req_len)
                        inputs.append(
                            prefix[start:end]
                            + list(
                                islice(
                                    node.stream.candidates,
                                    max(0, start - len(prefix)),
                                    max(0, end - len(prefix)),
                                )
                            )
                        )
                        selected.append((rid, state, node, end, position))
                        budget -= end - start
                for rid in dict.fromkeys(item[0] for item in selected):
                    self.requests[rid] = self.requests.pop(rid)
                if prepared is not None and not prepared.matches(selected):
                    prepared.cancel(self.draft_kv)
                    prepared = None
                    self.stats["draft_prepared_discarded"] += 1
                if not selected:
                    self.condition.wait()
                    continue

            nodes = [item[2] for item in selected]
            starts = np.array([len(node.processed) for node in nodes], dtype=np.int32)
            try:
                if prepared is not None:
                    work = prepared.work
                    # The token is the only unknown field in a prepared decode.
                    work.input_ids[: len(nodes)] = [ids[0] for ids in inputs]
                    for node, ids in zip(nodes, inputs, strict=True):
                        node.processed.extend(ids)
                    prepared = None
                    self.stats["draft_prepared_reused"] += 1
                else:
                    slots = self.draft_kv.allocate(nodes, inputs)
                    if slots is None:
                        raise RuntimeError("Draft KV exhausted")
                    rows = np.array([node.req_pool_idx for node in nodes], dtype=np.int32)
                    work = _worker_batch(
                        self.draft,
                        0,
                        rows,
                        starts,
                        inputs,
                        slots,
                        decode=all(len(ids) == 1 for ids in inputs),
                    )
                with jax.profiler.TraceAnnotation("ssd_draft_submit", rows=len(nodes)):
                    pending, _ = _predict_async(self.draft, work, top_k=2)
                try:
                    with jax.profiler.TraceAnnotation("ssd_draft_prepare_next"):
                        prepared = self._prepare_next_decode(selected)
                finally:
                    # Always drain submitted work before permitting KV reclamation,
                    # including when host preparation raises an exception.
                    with jax.profiler.TraceAnnotation("ssd_draft_collect"):
                        predictions = np.asarray(jax.device_get(pending))
            except Exception:
                logger.exception("SSD draft batch failed")
                if prepared is not None:
                    prepared.cancel(self.draft_kv)
                    prepared = None
                with self.condition:
                    for node in nodes:
                        node.failed = True
                    self.stats["draft_failures"] += 1
                    self.condition.notify_all()
                continue

            with self.condition:
                for (rid, state, node, end, position), ranked in zip(selected, predictions):
                    current = self.requests.get(rid)
                    if current is not state or node not in state.nodes():
                        self.stats["draft_discarded"] += 1
                        continue
                    node.predictions[end] = tuple(int(token) for token in ranked)
                    if end == position:
                        if node.stream.publish(0, position, int(ranked[0])):
                            self.stats["draft_published"] += 1
                        else:
                            self.stats["draft_discarded"] += 1
                self.stats["draft_forwards"] += 1
                self.stats["draft_rows"] += len(nodes)
                self.condition.notify_all()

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
                    lambda: state.active.failed or bool(state.active.stream.candidates),
                    timeout=self.wait_seconds,
                )
            budget = self.max_width - len(reqs)
            candidates = []
            for req, state in zip(reqs, states, strict=True):
                remaining = req.sampling_params.max_new_tokens - len(req.output_ids)
                limit = max(
                    0,
                    min(
                        self.draft_tokens,
                        remaining - 1,
                        budget,
                        self.target.max_req_len - req.seqlen,
                    ),
                )
                ready = list(islice(state.active.stream.candidates, limit)) if state else []
                if state is not None:
                    if not ready and limit:
                        ready = ngram_proposals(state.active.stream.committed, limit)
                        if ready and not state.active.failed:
                            state.active.stream.candidates.extend(ready)
                        self.stats["ngram_candidates"] += len(ready)
                    state.plan(ready)
                    self.stats["branches_created"] += state.prepare_branches(self.capacity)
                candidates.append(ready)
                budget -= len(ready)
            self.condition.notify_all()
            if not any(candidates):
                self.stats["target_only_steps"] += 1
                return None

        # [anchor, d1, ..., dK] produces K candidate predictions plus a bonus.
        widths = np.array([len(ids) + 1 for ids in candidates], dtype=np.int32)
        rows = info.req_pool_indices
        pool, allocator = self.target.get_memory_pool()
        starts = info.seq_lens.copy()
        if _allocate(pool, allocator, rows, starts, widths - 1) is None:
            with self.condition:
                self.stats["target_kv_fallbacks"] += 1
            return None
        inputs = [
            [int(anchor), *ids] for anchor, ids in zip(info.input_ids, candidates, strict=True)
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
        with jax.profiler.TraceAnnotation("ssd_target_verify"):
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

    def finish_verify(
        self, batch, index, committed_count, accepted_count, width, output_tokens=None
    ):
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
            state = self.requests.get(req.rid)
            if state is not None and output_tokens is not None and committed_count > accepted_count:
                state.pending_outcome = (accepted_count, int(output_tokens[accepted_count]))
            self.stats["accepted_candidates"] += min(committed_count, accepted_count)

    def snapshot(self):
        with self.condition:
            return {
                **self.stats,
                "active_requests": len(self.requests),
                "queued_candidates": sum(
                    state.active.stream.ahead for state in self.requests.values()
                ),
            }
