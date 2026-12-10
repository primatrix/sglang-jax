"""Draft model execution and SSD branch advancement in the Draft process."""

from __future__ import annotations

import copy
import logging
import threading
from collections import Counter
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from itertools import islice
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import PartitionSpec as P

from sgl_jax.srt.hf_transformers_utils import get_tokenizer
from sgl_jax.srt.managers.schedule_batch import ModelWorkerBatch
from sgl_jax.srt.managers.tp_worker import ModelWorker
from sgl_jax.srt.model_executor.forward_batch_info import CaptureHiddenMode, ForwardMode
from sgl_jax.srt.speculative.standalone_draft_kv import DraftKV
from sgl_jax.srt.speculative.standalone_draft_state import (
    DraftNode,
    DraftRequest,
    DraftStream,
    first_released_slot,
)
from sgl_jax.srt.utils.common_utils import pad_to_bucket
from sgl_jax.srt.utils.mesh_utils import create_device_mesh

if TYPE_CHECKING:
    from sgl_jax.srt.server_args import ServerArgs

logger = logging.getLogger(__name__)

type RequestKey = Hashable
type DraftSelection = tuple[RequestKey, DraftRequest, DraftNode, int, int]
type PublishCallback = Callable[[Any, int, Sequence[int], bool, bool], None]


def _pad(
    values: Sequence[int] | np.ndarray,
    size: int,
    fill: int = 0,
) -> np.ndarray:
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
        # Draft and verify forwards request logits directly and skip sampling.
        sampling_info=None,  # type: ignore[arg-type]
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
    selected: list[DraftSelection]
    work: ModelWorkerBatch
    starts: np.ndarray

    @property
    def nodes(self) -> list[DraftNode]:
        return [item[2] for item in self.selected]

    def cancel(self, kv: DraftKV) -> None:
        kv.cancel(self.nodes, self.starts, np.ones(len(self.selected), dtype=np.int32))

    def matches(self, selected: Sequence[DraftSelection]) -> bool:
        return len(self.selected) == len(selected) and all(
            old[0] == new[0] and old[1] is new[1] and old[2] is new[2] and old[3:] == new[3:]
            for old, new in zip(self.selected, selected, strict=True)
        )


class _DraftEngine:
    mode: str

    def __init__(
        self,
        args: ServerArgs,
        target_vocab: Mapping[str, int],
        target_architectures: Sequence[str],
        target_vocab_size: int,
        publish: PublishCallback | None = None,
    ) -> None:
        self.capacity = args.speculative_standalone_buffer_tokens
        self.draft_tokens = args.speculative_num_draft_tokens - 1
        self.requests: dict[RequestKey, DraftRequest] = {}
        self.stats: Counter[str] = Counter()
        self.condition = threading.Condition()
        self.stopping = False
        self.publish = publish or (lambda *_args: None)

        draft_device_indexes = args.speculative_draft_device_indexes
        if not draft_device_indexes:
            raise ValueError("STANDALONE requires Draft device indexes")
        draft_model_path = args.speculative_draft_model_path
        if not draft_model_path:
            raise ValueError("STANDALONE requires a Draft model path")

        mesh = create_device_mesh(
            [1, len(draft_device_indexes)],
            [1, 1],
            device_indexes=draft_device_indexes,
        )
        if list(target_architectures) != ["Qwen3ForCausalLM"]:
            raise ValueError("STANDALONE currently supports Qwen3ForCausalLM")
        draft_tokenizer: Any = get_tokenizer(
            draft_model_path,
            tokenizer_revision=args.speculative_draft_model_revision,
            trust_remote_code=args.trust_remote_code,
            tokenizer_backend=args.tokenizer_backend,
        )
        if target_vocab != draft_tokenizer.get_vocab():
            raise ValueError("STANDALONE requires the same target and draft token-ID mapping")

        draft_args = copy.copy(args)
        draft_args.model_path = draft_model_path
        draft_args.revision = args.speculative_draft_model_revision
        draft_args.device_indexes = draft_device_indexes
        draft_args.tp_size = len(draft_device_indexes)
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
            or self.draft.model_config.vocab_size != target_vocab_size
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
            sorted(args.device_indexes or []),
            list(mesh.devices.flat),
        )
        self.producer = None
        if self.mode == "ssd":
            self.producer = threading.Thread(
                target=self._produce,
                name="standalone-draft-producer",
                daemon=True,
            )
            self.producer.start()
        logger.info("STANDALONE draft mode=%s", self.mode)

    def open(self, request_key: RequestKey, prefix: Sequence[int]) -> None:
        with self.condition:
            if request_key not in self.requests:
                self.requests[request_key] = DraftRequest(
                    DraftNode(DraftStream(list(prefix), self.capacity))
                )
                self.condition.notify_all()

    def plan(
        self,
        request_key: RequestKey,
        round_id: int,
        candidates: Sequence[int],
    ) -> None:
        with self.condition:
            state = self.requests.get(request_key)
            if state is None or state.round_id != round_id:
                return
            if candidates and not state.active.stream.candidates:
                state.active.stream.candidates.extend(candidates)
            state.plan(list(candidates))
            self.stats["branches_created"] += state.prepare_branches(self.capacity)
            self.condition.notify_all()

    def generate(
        self,
        request_key: RequestKey,
        round_id: int,
        count: int,
    ) -> tuple[tuple[int, ...], bool]:
        with self.condition:
            state = self.requests.get(request_key)
            if state is None or state.round_id != round_id:
                return (), True
            self._serial_generate(state, max(0, count - state.active.stream.ahead))
            return tuple(islice(state.active.stream.candidates, count)), state.active.failed

    def commit(
        self,
        request_key: RequestKey,
        round_id: int,
        tokens: Sequence[int],
        accepted_length: int | None = None,
        recovery_token: int | None = None,
        finished: bool = False,
    ) -> None:
        with self.condition:
            state = self.requests.get(request_key)
            if state is None:
                return
            if state.round_id != round_id:
                self.stats["stale_outcomes"] += 1
                return
            if accepted_length is not None and recovery_token is not None:
                state.pending_outcome = (accepted_length, recovery_token)
            tokens = list(tokens)
            if self.mode == "serial":
                accepted = state.pending_outcome[0] if state.pending_outcome is not None else 0
                keep = len(state.active.stream.committed) + accepted
                self.draft_kv.truncate(state.active, keep)
                state.active.stream.commit(tokens)
                state.window = None
                state.pending_outcome = None
                self.stats["serial_commits"] += 1
                if finished:
                    self.draft_kv.free(state.active)
                    del self.requests[request_key]
                else:
                    state.round_id += 1
                return
            if finished:
                del self.requests[request_key]
            else:
                self.stats[state.commit(tokens)] += 1
                state.round_id += 1
            self.condition.notify_all()

    def discard(self, request_key: RequestKey) -> None:
        with self.condition:
            state = self.requests.pop(request_key, None)
            if self.mode == "serial" and state is not None:
                self.draft_kv.free(state.active)
            self.condition.notify_all()

    def close(self) -> None:
        with self.condition:
            self.stopping = True
            if self.mode == "serial":
                for state in self.requests.values():
                    self.draft_kv.free(state.active)
                self.requests.clear()
            self.condition.notify_all()
        if self.producer is not None:
            self.producer.join()

    def _serial_generate(self, state: DraftRequest, count: int) -> None:
        """Synchronously extend the active standalone Draft stream."""
        node = state.active
        for _ in range(count):
            prefix = node.stream.committed + list(node.stream.candidates)
            position = len(prefix)
            if position >= self.draft.max_req_len:
                break
            if not self.draft_kv.initialize(node):
                self.stats["draft_row_pressure"] += 1
                break
            start = len(node.processed)
            if start >= position:
                break
            inputs = [prefix[start:position]]
            slots = self.draft_kv.reserve([node], [len(inputs[0])])
            if slots is None:
                self.stats["draft_row_pressure"] += 1
                break
            try:
                work = _worker_batch(
                    self.draft,
                    0,
                    np.array([node.req_pool_idx], dtype=np.int32),
                    np.array([start], dtype=np.int32),
                    inputs,
                    slots,
                    decode=len(inputs[0]) == 1,
                )
                prediction, _ = _predict(self.draft, work)
            except Exception:
                self.draft_kv.cancel([node], np.array([start]), [len(inputs[0])])
                raise
            node.processed.extend(inputs[0])
            token = int(prediction[0])
            node.predictions[position] = (token,)
            node.stream.candidates.append(token)
            self.stats["draft_published"] += 1
            self.stats["draft_forwards"] += 1
            self.stats["draft_rows"] += 1

    def _live_nodes(self) -> set[DraftNode]:
        live: set[DraftNode] = set()
        for state in self.requests.values():
            for node in state.nodes():
                ancestor: DraftNode | None = node
                while ancestor is not None and ancestor not in live:
                    live.add(ancestor)
                    ancestor = ancestor.source
        return live

    def _prepare_next_decode(self, selected: Sequence[DraftSelection]) -> _PreparedDraft | None:
        """Prepare only rows whose next input is the pending forward's prediction."""
        continuation = []
        with self.condition:
            for request_key, state, node, end, position in selected:
                limit = (
                    len(state.window) + 1
                    if node is state.active and state.window is not None
                    else self.draft_tokens + 1
                )
                if (
                    self.requests.get(request_key) is state
                    and node in state.nodes()
                    and end == position
                    and position == len(node.stream.committed) + node.stream.ahead
                    and node.stream.ahead + 1 < limit
                    and end < self.draft.max_req_len
                ):
                    continuation.append((request_key, state, node, end + 1, position + 1))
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

    def _produce(self) -> None:
        owned: set[DraftNode] = set()
        prepared: _PreparedDraft | None = None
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
                selected: list[DraftSelection] = []
                inputs: list[list[int]] = []
                budget = self.draft_token_limit
                for request_key, state in list(self.requests.items()):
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
                        selected.append((request_key, state, node, end, position))
                        budget -= end - start
                for request_key in dict.fromkeys(item[0] for item in selected):
                    self.requests[request_key] = self.requests.pop(request_key)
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
                    failed = [
                        (request_key, state.round_id)
                        for request_key, state, node, _end, _position in selected
                        if self.requests.get(request_key) is state and node is state.active
                    ]
                for request_key, round_id in failed:
                    self.publish(request_key, round_id, (), False, True)
                continue

            publications = []
            with self.condition:
                for (request_key, state, node, end, position), ranked in zip(selected, predictions):
                    current = self.requests.get(request_key)
                    if current is not state or node not in state.nodes():
                        self.stats["draft_discarded"] += 1
                        continue
                    node.predictions[end] = tuple(int(token) for token in ranked)
                    if end == position:
                        if node.stream.publish(0, position, int(ranked[0])):
                            self.stats["draft_published"] += 1
                            if node is state.active:
                                publications.append(
                                    (
                                        request_key,
                                        state.round_id,
                                        tuple(
                                            islice(
                                                node.stream.candidates,
                                                self.draft_tokens,
                                            )
                                        ),
                                    )
                                )
                        else:
                            self.stats["draft_discarded"] += 1
                self.stats["draft_forwards"] += 1
                self.stats["draft_rows"] += len(nodes)
                self.condition.notify_all()
            for request_key, round_id, candidates in publications:
                self.publish(request_key, round_id, candidates, False, False)

    def snapshot(self) -> dict[str, Any]:
        with self.condition:
            return {
                "mode": self.mode,
                **self.stats,
                "active_requests": len(self.requests),
                "queued_candidates": sum(
                    state.active.stream.ahead for state in self.requests.values()
                ),
            }


class SerialDraftEngine(_DraftEngine):
    mode = "serial"


class SSDDraftEngine(_DraftEngine):
    mode = "ssd"
