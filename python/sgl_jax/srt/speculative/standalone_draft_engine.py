"""Draft model execution and SSD branch advancement in the Draft process."""

from __future__ import annotations

import copy
import logging
import threading
import time
from collections import Counter
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from itertools import islice
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding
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


@partial(jax.profiler.annotate_function, name="standalone/host/prepare_model_batch")
def _worker_batch(
    worker,
    bid,
    rows,
    starts,
    tokens,
    slots,
    *,
    decode=False,
    verify_buckets=None,
    allocated_ends=None,
):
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
    for row, end in zip(rows, ends if allocated_ends is None else allocated_ends, strict=True):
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
@jax.named_scope("standalone/draft/rank_candidates")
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


@partial(jax.profiler.annotate_function, name="standalone/host/submit_model")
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


@partial(jax.profiler.annotate_function, name="standalone/ssd/draft/prepare_and_submit_recurrent")
def _predict_recurrent_async(worker, batch, allocated_lens, steps):
    """Use the shared EAGLE3 recurrence for an independent SSD Draft batch."""
    from sgl_jax.srt.speculative.draft_extend_fused import (
        _build_eagle3_recurrent_draft_extend,
        _count_pjit_cpp_cache_miss,
        _make_forward_batch,
        _prepare_device_array,
        _prepare_logits_metadata,
    )
    from sgl_jax.srt.speculative.eagle_info import EagleDraftInput

    runner = worker.model_runner
    batch.forward_mode = ForwardMode.EXTEND
    if batch.extend_seq_lens is None:
        batch.extend_seq_lens = (batch.seq_lens > 0).astype(np.int32)
        batch.extend_prefix_lens = np.maximum(batch.seq_lens - 1, 0)
        batch.logits_indices = np.arange(len(batch.seq_lens), dtype=np.int32)
    batch.capture_hidden_mode = CaptureHiddenMode.FULL
    batch.spec_info_padded = EagleDraftInput()
    runner.attn_backend.forward_metadata = runner.attn_backend.get_eagle_base_metadata(batch)
    forward = _make_forward_batch(batch, runner)
    metadata = _prepare_logits_metadata(batch, worker.mesh, include_accept_lens=False)
    data = NamedSharding(worker.mesh, P("data"))
    if not hasattr(worker, "_ssd_recurrent"):
        worker._ssd_recurrent = _build_eagle3_recurrent_draft_extend(
            steps,
            1,
            standalone=True,
            bootstrap=True,
            candidate_ranker=lambda logits: _draft_topk(logits, worker.mesh, 2),
        )
    with jax.set_mesh(worker.mesh), _count_pjit_cpp_cache_miss() as count:
        _, chain, updates, _ = worker._ssd_recurrent(
            runner._model_def,
            runner._model_state_def,
            tuple(runner.model_state_leaves),
            forward,
            runner.memory_pools,
            metadata,
            None,
            _prepare_device_array(batch.logits_indices, data),
            forward.seq_lens,
            _prepare_device_array(allocated_lens, data),
            forward.input_ids,
            forward.seq_lens,
            None,
            None,
            None,
            None,
            num_steps=steps,
            update_relay=False,
            dp_size=1,
        )
    runner.memory_pools.replace_all(updates)
    chain.copy_to_host_async()
    return chain, count()


@partial(jax.jit, donate_argnums=(0,))
@jax.named_scope("standalone/ssd/kv/copy_private_pages")
def _copy_draft_pages(buffers, sources, destinations):
    """Batch private-tail copies across layers, retaining the KV sharding."""
    return [
        buffer.at[destinations].set(
            buffer.at[sources].get(
                out_sharding=NamedSharding(
                    jax.typeof(buffer).sharding.mesh,
                    P(None, *jax.typeof(buffer).sharding.spec[1:]),
                )
            ),
            out_sharding=jax.typeof(buffer).sharding,
        )
        for buffer in buffers
    ]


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
        publish_branch: Callable | None = None,
    ) -> None:
        self.capacity = args.speculative_standalone_buffer_tokens
        self.draft_tokens = args.speculative_num_draft_tokens - 1
        lengths = args.speculative_ssd_branch_accept_lengths
        self.branch_accept_lengths = tuple(lengths) if lengths is not None else None
        self.use_recurrent = self.mode == "ssd"
        self.requests: dict[RequestKey, DraftRequest] = {}
        self.stats: Counter[str] = Counter()
        self.condition = threading.Condition()
        self.stopping = False
        self.publish = publish or (lambda *_args: None)
        self.publish_branch = publish_branch or (lambda *_args: None)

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
            self.draft_tokens + 2 if self.mode == "ssd" else 1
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
        self.pending_page_copies: list[tuple[int, int]] = []
        self.draft_kv = DraftKV(
            self.draft_pool,
            self.draft_allocator,
            self._queue_page_copy,
        )
        token_buckets, bs_buckets, _ = self.draft.get_precompile_paddings()
        self.draft_batch_limit = bs_buckets[-1]
        self.draft_token_limit = token_buckets[-1]
        self.prefill_chunk = min(256, token_buckets[-1])
        if not args.disable_precompile:
            self._precompile_draft()
            if self.use_recurrent:
                self._precompile_recurrent()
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

    def _queue_page_copy(self, source: int, destination: int) -> None:
        # Resolve dependencies when a child inherits its parent's queued copy.
        for original, copied in reversed(self.pending_page_copies):
            if source == copied:
                source = original
        self.pending_page_copies.append((source, destination))

    @partial(jax.profiler.annotate_function, name="standalone/draft/precompile_model")
    def _precompile_draft(self) -> None:
        """Warm the skip-sampling path before an asynchronous Target can outrun it."""
        token_buckets, bs_buckets, _ = self.draft.get_precompile_paddings()
        top_k = 2 if self.mode == "ssd" else 1
        for batch_size in bs_buckets:
            shapes = [None] + [
                count
                for count in token_buckets
                if batch_size <= count <= batch_size * self.prefill_chunk
            ]
            for count in shapes:
                nodes = [DraftNode(DraftStream([], self.capacity)) for _ in range(batch_size)]
                try:
                    for node in nodes:
                        if not self.draft_kv.initialize(node):
                            raise RuntimeError("Insufficient Draft rows for precompile")
                    total = batch_size if count is None else count
                    widths = [
                        total // batch_size + (i < total % batch_size) for i in range(batch_size)
                    ]
                    inputs = [[0] * width for width in widths]
                    slots = self.draft_kv.allocate(nodes, inputs)
                    if slots is None:
                        raise RuntimeError("Insufficient Draft KV for precompile")
                    work = _worker_batch(
                        self.draft,
                        0,
                        np.array([node.req_pool_idx for node in nodes], dtype=np.int32),
                        np.zeros(batch_size, dtype=np.int32),
                        inputs,
                        slots,
                        decode=count is None,
                    )
                    _predict(self.draft, work, top_k=top_k)
                finally:
                    for node in nodes:
                        self.draft_kv.free(node)
                logger.info(
                    "STANDALONE Draft warmed bs=%d tokens=%s", batch_size, count or batch_size
                )

    @partial(jax.profiler.annotate_function, name="standalone/ssd/draft/precompile_recurrent")
    def _precompile_recurrent(self) -> None:
        """Compile fixed-width decode chains before asynchronous serving."""
        tokens, buckets, _ = self.draft.get_precompile_paddings()
        steps = min(self.capacity, self.draft_tokens + 1)
        for batch_size in buckets:
            for width in [1, 2] if 2 * batch_size <= tokens[0] else [1]:
                nodes = [DraftNode(DraftStream([], self.capacity)) for _ in range(batch_size)]
                try:
                    for node in nodes:
                        if not self.draft_kv.initialize(node):
                            raise RuntimeError("Insufficient Draft rows for recurrent precompile")
                    inputs = [[0] * width for _ in nodes]
                    slots = self.draft_kv.allocate(nodes, inputs)
                    extra = self.draft_kv.allocate(nodes, [[0] * (steps - 1) for _ in nodes])
                    if slots is None or extra is None:
                        raise RuntimeError("Insufficient Draft KV for recurrent precompile")
                    work = _worker_batch(
                        self.draft,
                        0,
                        np.array([node.req_pool_idx for node in nodes], dtype=np.int32),
                        np.zeros(batch_size, dtype=np.int32),
                        inputs,
                        slots,
                        decode=width == 1,
                        allocated_ends=[width + steps - 1] * batch_size,
                    )
                    pending, _ = _predict_recurrent_async(
                        self.draft,
                        work,
                        np.full(batch_size, width + steps - 1, dtype=np.int32),
                        steps,
                    )
                    jax.block_until_ready(pending)
                finally:
                    for node in nodes:
                        self.draft_kv.free(node)
                logger.info("SSD recurrent Draft warmed bs=%d steps=%d", batch_size, steps)

    @partial(jax.profiler.annotate_function, name="standalone/draft/open_request")
    def open(self, request_key: RequestKey, prefix: Sequence[int]) -> None:
        with self.condition:
            if request_key not in self.requests:
                self.requests[request_key] = DraftRequest(
                    DraftNode(DraftStream(list(prefix), self.capacity)),
                    branch_accept_lengths=self.branch_accept_lengths,
                )
                self.condition.notify_all()

    @partial(jax.profiler.annotate_function, name="standalone/ssd/draft/receive_plan")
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
            state.plan(list(candidates))
            self.stats["branches_created"] += state.prepare_branches(self.capacity)
            self.condition.notify_all()

    def generate(
        self,
        request_key: RequestKey,
        round_id: int,
        count: int,
    ) -> tuple[tuple[int, ...], bool]:
        return self.generate_batch([(request_key, round_id, count)])[0]

    @partial(jax.profiler.annotate_function, name="standalone/serial/draft/generate_batch")
    def generate_batch(
        self, requests: Sequence[tuple[RequestKey, int, int]]
    ) -> list[tuple[tuple[int, ...], bool]]:
        """Advance all serial requests together at each autoregressive depth."""
        with self.condition:
            states = [self.requests.get(key) for key, _round_id, _count in requests]
            states = [
                state if state is not None and state.round_id == round_id else None
                for state, (_key, round_id, _count) in zip(states, requests, strict=True)
            ]
            self._serial_generate_batch(
                [
                    (state, max(0, count - state.active.stream.ahead))
                    for state, (_key, _round_id, count) in zip(states, requests, strict=True)
                    if state is not None
                ]
            )
            return [
                (
                    (tuple(islice(state.active.stream.candidates, count)), state.active.failed)
                    if state is not None
                    else ((), True)
                )
                for state, (_key, _round_id, count) in zip(states, requests, strict=True)
            ]

    @partial(jax.profiler.annotate_function, name="standalone/draft/apply_target_outcome")
    def commit(
        self,
        request_key: RequestKey,
        round_id: int,
        tokens: Sequence[int],
        accepted_length: int | None = None,
        recovery_token: int | None = None,
        finished: bool = False,
    ) -> None:
        publication = None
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
                if state.active.stream.candidates and not state.active.external_candidates:
                    publication = (
                        request_key,
                        state.round_id,
                        tuple(islice(state.active.stream.candidates, self.draft_tokens)),
                    )
                    self.stats["branch_candidate_publications"] += 1
            self.condition.notify_all()
        if publication is not None:
            self.publish(*publication, False, False)

    @partial(jax.profiler.annotate_function, name="standalone/draft/discard_request")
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
        self._serial_generate_batch([(state, count)])

    def _serial_generate_batch(self, requests: Sequence[tuple[DraftRequest, int]]) -> None:
        pending = [(state.active, count) for state, count in requests if count > 0]
        while pending:
            remaining = []
            selected = []
            inputs = []
            budget = self.draft_token_limit
            for node, count in pending:
                if node.failed:
                    continue
                prefix = node.stream.committed + list(node.stream.candidates)
                position = len(prefix)
                if position >= self.draft.max_req_len:
                    continue
                if len(selected) >= self.draft_batch_limit or budget == 0:
                    remaining.append((node, count))
                    continue
                if not self.draft_kv.initialize(node):
                    self.stats["draft_row_pressure"] += 1
                    node.failed = True
                    continue
                start = len(node.processed)
                if start >= position:
                    continue
                end = min(position, start + self.prefill_chunk, start + budget)
                selected.append((node, count, end == position))
                inputs.append(prefix[start:end])
                budget -= end - start
            if not selected:
                break
            nodes = [node for node, _count, _last in selected]
            starts = np.array([len(node.processed) for node in nodes], dtype=np.int32)
            widths = [len(ids) for ids in inputs]
            slots = self.draft_kv.reserve(nodes, widths)
            if slots is None:
                raise RuntimeError("Serial Draft KV exhausted")
            try:
                work = _worker_batch(
                    self.draft,
                    0,
                    np.array([node.req_pool_idx for node in nodes], dtype=np.int32),
                    starts,
                    inputs,
                    slots,
                    decode=all(width == 1 for width in widths),
                )
                started = time.perf_counter()
                prediction, misses = _predict(self.draft, work)
                self.stats["draft_forward_us"] += int((time.perf_counter() - started) * 1e6)
                self.stats["draft_compile_misses"] += misses
            except Exception:
                self.draft_kv.cancel(nodes, starts, widths)
                raise
            for (node, count, last), ids, token in zip(
                selected, inputs, prediction[: len(nodes)], strict=True
            ):
                node.processed.extend(ids)
                if last:
                    token = int(token)
                    node.predictions[len(node.processed)] = (token,)
                    node.stream.candidates.append(token)
                    self.stats["draft_published"] += 1
                    count -= 1
                if count:
                    remaining.append((node, count))
            self.stats["draft_forwards"] += 1
            self.stats["draft_rows"] += len(nodes)
            self.stats["draft_max_batch"] = max(self.stats["draft_max_batch"], len(nodes))
            pending = remaining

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
            with jax.profiler.TraceAnnotation("standalone/ssd/draft/schedule"), self.condition:
                if self.stopping:
                    if prepared is not None:
                        prepared.cancel(self.draft_kv)
                    self.draft_kv.free_many(owned)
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
                self.draft_kv.free_many(owned - live)
                owned.intersection_update(live)
                selected: list[DraftSelection] = []
                inputs: list[list[int]] = []
                budget = self.draft_token_limit
                request_nodes = [
                    (key, state, state.nodes()) for key, state in self.requests.items()
                ]
                # Give every request a main-path row before spending rows on branches.
                for depth in range(max((len(nodes) for _, _, nodes in request_nodes), default=0)):
                    for request_key, state, nodes in request_nodes:
                        if depth >= len(nodes):
                            continue
                        node = nodes[depth]
                        limit = min(self.capacity, self.draft_tokens + 1)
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
                    self.producer_phase = "idle"
                    with jax.profiler.TraceAnnotation("standalone/ssd/draft/wait_for_work"):
                        self.condition.wait()
                    continue

            nodes = [item[2] for item in selected]
            starts = np.array([len(node.processed) for node in nodes], dtype=np.int32)
            steps = 1
            chain_width = min(self.capacity, self.draft_tokens + 1)
            if (
                getattr(self, "use_recurrent", False)
                and (
                    all(len(ids) == 1 for ids in inputs)
                    or sum(map(len, inputs)) <= self.draft.get_precompile_paddings()[0][0]
                )
                and all(
                    end == position
                    and node.stream.ahead + chain_width <= self.capacity
                    and end + chain_width - 1 <= self.draft.max_req_len
                    for _, _, node, end, position in selected
                )
            ):
                steps = chain_width
            try:
                with jax.profiler.TraceAnnotation("standalone/ssd/draft/prepare_batch"):
                    copies = getattr(self, "pending_page_copies", [])
                    with jax.profiler.TraceAnnotation("standalone/ssd/draft/copy_kv"):
                        if copies:
                            from sgl_jax.srt.speculative.draft_extend_fused import (
                                _count_pjit_cpp_cache_miss,
                            )

                            # Only the producer mutates KV. Previous forwards have been
                            # drained, and source pages stay live through initialization.
                            runner = self.draft.model_runner
                            bucket = 1 << (len(copies) - 1).bit_length()
                            padded = copies + [(0, 0)] * (bucket - len(copies))
                            sources, destinations = np.asarray(padded, dtype=np.int32).T
                            with (
                                jax.set_mesh(self.draft.mesh),
                                _count_pjit_cpp_cache_miss() as count,
                            ):
                                buffers = _copy_draft_pages(
                                    runner.token_to_kv_pool.kv_buffer, sources, destinations
                                )
                            runner.memory_pools.replace_all(buffers)
                            self.stats["draft_compile_misses"] += count()
                            self.stats["draft_copied_tail_pages"] += len(copies)
                            copies.clear()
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
                        if steps > 1:
                            extra = self.draft_kv.allocate(
                                nodes, [[0] * (steps - 1) for _ in nodes]
                            )
                            if extra is None:
                                steps = 1
                        rows = np.array([node.req_pool_idx for node in nodes], dtype=np.int32)
                        work = _worker_batch(
                            self.draft,
                            0,
                            rows,
                            starts,
                            inputs,
                            slots,
                            decode=all(len(ids) == 1 for ids in inputs),
                            allocated_ends=[len(node.processed) for node in nodes],
                        )
                started = time.perf_counter()
                self.producer_phase = "forward"
                with jax.profiler.TraceAnnotation("standalone/ssd/draft/submit", rows=len(nodes)):
                    if steps > 1:
                        allocated = _pad(
                            [len(node.processed) for node in nodes], len(work.seq_lens)
                        )
                        pending, misses = _predict_recurrent_async(
                            self.draft, work, allocated, steps
                        )
                        self.stats["draft_recurrent_batches"] += 1
                    else:
                        pending, misses = _predict_async(self.draft, work, top_k=2)
                try:
                    with jax.profiler.TraceAnnotation("standalone/ssd/draft/prepare_next"):
                        if not getattr(self, "use_recurrent", False):
                            prepared = self._prepare_next_decode(selected)
                finally:
                    # Always drain submitted work before permitting KV reclamation,
                    # including when host preparation raises an exception.
                    with jax.profiler.TraceAnnotation("standalone/ssd/draft/collect"):
                        self.producer_phase = "collect"
                        predictions = np.asarray(jax.device_get(pending))
                        if steps == 1:
                            predictions = predictions[:, None, :]
                        for node, ranked in zip(nodes, predictions):
                            if steps > 1:
                                node.processed[-(steps - 1) :] = ranked[:-1, 0].tolist()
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

            with jax.profiler.TraceAnnotation("standalone/ssd/draft/accept_predictions"):
                publications = []
                branch_publications = []
                with self.condition:
                    for (request_key, state, node, end, position), ranked in zip(
                        selected, predictions
                    ):
                        current = self.requests.get(request_key)
                        if current is not state:
                            self.stats["draft_discarded"] += 1
                            continue
                        for depth, tokens in enumerate(ranked):
                            node.predictions[end + depth] = tuple(int(token) for token in tokens)
                            if end == position:
                                if node.stream.publish(0, position + depth, int(tokens[0])):
                                    self.stats["draft_published"] += 1
                                else:
                                    self.stats["draft_discarded"] += 1
                        if node not in state.nodes():
                            self.stats["draft_discarded"] += 1
                            if not state.rebase_inflight(node):
                                continue
                            self.stats["draft_rebased_inflight"] += 1
                            node = state.active
                        if (
                            end == position
                            and node is state.active
                            and not node.external_candidates
                        ):
                            publications.append(
                                (
                                    request_key,
                                    state.round_id,
                                    tuple(islice(node.stream.candidates, self.draft_tokens)),
                                )
                            )
                        elif end == position and node is not state.active:
                            branch_publications.append(
                                (
                                    request_key,
                                    state.round_id,
                                    tuple(
                                        node.stream.committed[len(state.active.stream.committed) :]
                                    ),
                                    tuple(islice(node.stream.candidates, self.draft_tokens)),
                                )
                            )
                    self.stats["draft_forwards"] += steps
                    self.stats["draft_rows"] += len(nodes) * steps
                    self.stats["draft_max_batch"] = max(self.stats["draft_max_batch"], len(nodes))
                    self.stats["draft_compile_misses"] += misses
                    self.stats["draft_forward_us"] += int((time.perf_counter() - started) * 1e6)
                    self.condition.notify_all()
            with jax.profiler.TraceAnnotation("standalone/ssd/draft/publish_candidates"):
                for request_key, round_id, candidates in publications:
                    self.publish(request_key, round_id, candidates, False, False)
                for publication in branch_publications:
                    self.publish_branch(*publication)
                    self.stats["eager_branch_publications"] += 1

    def snapshot(self) -> dict[str, Any]:
        with self.condition:
            return {
                "mode": self.mode,
                "producer_phase": getattr(self, "producer_phase", "serial"),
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
