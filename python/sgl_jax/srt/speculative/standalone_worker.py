"""Target-side client for serial and process-isolated standalone Draft execution."""

from __future__ import annotations

import itertools
import logging
import os
import queue
import threading
import time
from collections import Counter, deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, Any

import jax
import numpy as np

from sgl_jax.srt.managers.schedule_batch import Req, ScheduleBatch, acc_global_bid
from sgl_jax.srt.speculative import standalone_timing as timing
from sgl_jax.srt.speculative.standalone_draft_engine import (
    _allocate,
    _predict,
    _predict_async,
    _trim,
    _worker_batch,
)
from sgl_jax.srt.speculative.standalone_draft_state import (
    ngram_proposals,
    verify_greedy,
)
from sgl_jax.srt.speculative.standalone_protocol import (
    BranchCandidateMessage,
    CandidateMessage,
    DiscardRequest,
    ErrorMessage,
    GenerateBatchRequest,
    GenerateRequest,
    OpenRequest,
    OutcomeBatchMessage,
    OutcomeMessage,
    PlanBatchRequest,
    PlanRequest,
    ProfileRequest,
    ProfileResult,
    ReadyMessage,
    RequestKey,
    SnapshotMessage,
    SnapshotRequest,
    StoppedMessage,
)
from sgl_jax.srt.speculative.standalone_transport import (
    DraftProcessTransport,
    DraftTransport,
    SerialDraftTransport,
    ShardedDraftTransport,
)
from sgl_jax.srt.speculative.standalone_verify import (
    can_use_packed_verify,
    predict_fused_verify,
    predict_fused_verify_overlap,
    prepare_overlap_branch_table,
    prepare_overlap_branch_table_batch,
)

if TYPE_CHECKING:
    from sgl_jax.srt.managers.tp_worker import ModelWorker
    from sgl_jax.srt.server_args import ServerArgs

logger = logging.getLogger(__name__)
_DEFAULT_PREDICT = _predict

# Small SSD batches require complete neural proposals, including after a
# missed outcome. Larger batches retain the bounded-wait policy.
SSD_NEURAL_WAIT_MAX_BATCH_SIZE = 16

type VerifyResult = tuple[
    int,
    list[list[int]],
    list[int],
    np.ndarray,
    Any,
]


@dataclass
class _TargetRequest:
    key: RequestKey
    committed: list[int]
    round_id: int = 0
    candidates: tuple[int, ...] = ()
    candidate_complete: bool = False
    failed: bool = False
    generate_requested: bool = False
    pending_outcome: tuple[int, int] | None = None
    # The result processor can send the outcome as soon as Target verification
    # trims KV. commit() still advances the request state later, but must not
    # send the same round twice.
    outcome_sent_round: int | None = None
    plan_sent_round: int | None = None
    plan_sent_candidates: tuple[int, ...] = ()
    overlap_window: deque[int] = field(default_factory=lambda: deque(maxlen=16))
    overlap_cooldown: int = 0
    round_starts: dict[int, int] = field(default_factory=dict)
    branch_candidates: dict[tuple[int, ...], tuple[int, ...]] = field(default_factory=dict)

    def receive_branch(self, event: BranchCandidateMessage) -> bool:
        if event.round_id == self.round_id:
            old = self.branch_candidates.get(event.outcome_tokens, ())
            if len(event.candidates) >= len(old):
                self.branch_candidates[event.outcome_tokens] = event.candidates
            return True
        start = self.round_starts.get(event.round_id)
        if start is None or len(self.committed) - start < len(event.outcome_tokens):
            return False
        return self.receive_candidates(
            CandidateMessage(
                event.key,
                event.round_id,
                event.outcome_tokens + event.candidates,
            )
        )

    def receive_candidates(self, event: CandidateMessage) -> bool:
        if event.round_id == self.round_id:
            candidates = event.candidates
        else:
            start = self.round_starts.get(event.round_id)
            if start is None or event.failed:
                return False
            confirmed = tuple(self.committed[start:])
            if event.candidates[: len(confirmed)] != confirmed:
                return False
            candidates = event.candidates[len(confirmed) :]
            if not candidates:
                return False
        # A delayed shorter publication must not replace a longer usable chain.
        if len(candidates) >= len(self.candidates):
            self.candidates = candidates
        if event.round_id == self.round_id:
            self.candidate_complete = event.complete
            self.failed = event.failed
        return True


@dataclass
class _PendingOverlap:
    """In-flight speculative Round N+1 Target verify launched while Round N runs."""

    rid: str
    round_id: int
    prev_start: int
    width: int
    draft_tokens: int
    selected_branches: dict[tuple[int, int], tuple[int, ...]]
    ids: Any
    misses: int
    bid: int
    row: int
    base_slot: int
    slot_table: np.ndarray
    extra_page_base: int | None = None
    # For BS=2 Overlap-1: per-row (rid, round_id, prev_start, row, selected_branches, slot_table).
    batch_rows: (
        tuple[tuple[str, int, int, int, dict[tuple[int, int], tuple[int, ...]], np.ndarray], ...]
        | None
    ) = None


def _extract_overlap_branches(
    branch_candidates: dict[tuple[int, ...], tuple[int, ...]],
    prev_candidates: Sequence[int],
    draft_tokens: int,
) -> dict[tuple[int, int], tuple[int, ...]]:
    """Convert outcome-token-keyed branches into ``(acc_len, recovery) -> cands``."""
    prev = tuple(prev_candidates)
    extracted: dict[tuple[int, int], tuple[int, ...]] = {}
    for outcome, cands in branch_candidates.items():
        acc_len = len(outcome) - 1
        if (
            0 <= acc_len <= draft_tokens
            and len(cands) >= draft_tokens
            and outcome[:acc_len] == prev[:acc_len]
        ):
            extracted[(acc_len, int(outcome[-1]))] = tuple(int(t) for t in cands[:draft_tokens])
    return extracted


class StandaloneWorker:
    """Verify candidates on Target and exchange typed messages with Draft."""

    def __init__(
        self,
        args: ServerArgs,
        target: ModelWorker,
        tokenizer: Any,
        transport: DraftTransport | None = None,
        client_id: str | None = None,
    ) -> None:
        self.mode = args.speculative_standalone_mode
        self.target = target
        self.draft_tokens = args.speculative_num_draft_tokens - 1
        self.wait_seconds = args.speculative_ssd_wait_ms / 1000
        target_token_buckets, _, _ = target.get_precompile_paddings()
        self.max_width = target_token_buckets[-1]
        self.verify_buckets = sorted(
            {1 << power for power in range(self.max_width.bit_length())} | {self.max_width}
        )
        self.requests: dict[str, _TargetRequest] = {}
        self.request_generations = itertools.count(1)
        self.stats: Counter[str] = Counter()
        self.condition = threading.Condition()
        self.snapshots: dict[int, dict[str, Any]] = {}
        self.snapshot_tickets = itertools.count()
        self.profile_results: dict[int, str | None] = {}
        self.stopping = False
        self.closed = False
        self.client_id = client_id or f"target-{os.getpid()}-{id(self):x}"
        self.enable_target_overlap = (
            self.mode == "ssd" and os.getenv("SGLANG_SSD_TARGET_OVERLAP", "1") != "0"
        )
        self._pending_overlap: _PendingOverlap | None = None

        architectures = target.model_config.hf_config.architectures
        if architectures != ["Qwen3ForCausalLM"]:
            raise ValueError("STANDALONE currently supports Qwen3ForCausalLM")
        if transport is None:
            if self.mode == "serial":
                transport_cls = SerialDraftTransport
            elif getattr(args, "speculative_ssd_draft_dp_size", 1) > 1:
                transport_cls = ShardedDraftTransport
            else:
                transport_cls = DraftProcessTransport
            transport = transport_cls(
                args,
                tokenizer.get_vocab(),
                architectures,
                target.model_config.vocab_size,
            )
        self.transport = transport
        try:
            ready = self.transport.receive(timeout=1800)
        except queue.Empty as exc:
            self.transport.close()
            raise TimeoutError("Standalone Draft did not become ready within 1800 seconds") from exc
        if isinstance(ready, ErrorMessage):
            self.transport.close()
            raise RuntimeError(f"Standalone Draft failed during {ready.operation}:\n{ready.detail}")
        if not isinstance(ready, ReadyMessage):
            self.transport.close()
            raise RuntimeError(f"Unexpected standalone Draft startup event: {ready!r}")
        if ready.mode != self.mode:
            self.transport.close()
            raise RuntimeError(f"Standalone Draft mode mismatch: {ready.mode} != {self.mode}")
        self.draft_pid = ready.pid
        self.receiver = threading.Thread(
            target=self._receive_events,
            name="standalone-draft-events",
            daemon=True,
        )
        self.receiver.start()
        logger.info("STANDALONE mode=%s draft_pid=%d", self.mode, self.draft_pid)

    def _next_candidate_count(self, req: Req) -> int:
        """Return the per-request candidate capacity for the next round."""
        if getattr(req, "finished", lambda: False)():
            return 0
        params = getattr(req, "sampling_params", None)
        max_new_tokens = getattr(params, "max_new_tokens", None)
        if max_new_tokens is None:
            return self.draft_tokens
        output_ids = getattr(req, "output_ids", ())
        max_req_len = getattr(self.target, "max_req_len", None)
        seqlen = getattr(req, "seqlen", None)
        context_remaining = (
            self.draft_tokens if max_req_len is None or seqlen is None else max_req_len - seqlen
        )
        return max(
            0,
            min(
                self.draft_tokens,
                max_new_tokens - len(output_ids) - 1,
                context_remaining,
            ),
        )

    @staticmethod
    def eligible(req: Req) -> bool:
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

    def _receive_events(self) -> None:
        while True:
            try:
                event = self.transport.receive(timeout=1)
            except queue.Empty:
                if self.stopping:
                    return
                continue
            except (EOFError, OSError, ValueError):
                if self.stopping:
                    return
                logger.exception("Standalone Draft event receiver stopped")
                with self.condition:
                    self.stopping = True
                    self.condition.notify_all()
                return
            if timing.enabled() and isinstance(event, (CandidateMessage, BranchCandidateMessage)):
                timing.event(
                    "target.receive",
                    **timing.identity(event.key, event.round_id),
                    message=type(event).__name__,
                    count=len(event.candidates),
                    outcome_tokens=getattr(event, "outcome_tokens", ()),
                )
            with jax.profiler.TraceAnnotation("standalone/ssd/target/apply_event"), self.condition:
                if isinstance(event, BranchCandidateMessage):
                    state = self.requests.get(event.key.rid)
                    if state is not None and state.key == event.key and state.receive_branch(event):
                        self.stats["eager_branch_messages"] += 1
                    else:
                        self.stats["stale_branch_messages"] += 1
                elif isinstance(event, CandidateMessage):
                    state = self.requests.get(event.key.rid)
                    if (
                        state is not None
                        and state.key == event.key
                        and state.receive_candidates(event)
                    ):
                        self.stats["model_candidate_messages"] += 1
                        if event.round_id != state.round_id:
                            self.stats["rebased_candidate_messages"] += 1
                    else:
                        self.stats["stale_candidate_messages"] += 1
                elif isinstance(event, SnapshotMessage):
                    self.snapshots[event.ticket] = event.values
                elif isinstance(event, ProfileResult):
                    self.profile_results[event.ticket] = event.error
                elif isinstance(event, ErrorMessage):
                    self.stats["draft_process_errors"] += 1
                    if event.key is not None:
                        state = self.requests.get(event.key.rid)
                        if (
                            state is not None
                            and state.key == event.key
                            and (event.round_id is None or event.round_id == state.round_id)
                        ):
                            state.failed = True
                            state.candidate_complete = True
                    logger.error(
                        "Standalone Draft failed during %s:\n%s",
                        event.operation,
                        event.detail,
                    )
                    if event.fatal:
                        self.stopping = True
                elif isinstance(event, StoppedMessage):
                    self.stopping = True
                    self.condition.notify_all()
                    return
                else:
                    self.stats["unknown_draft_messages"] += 1
                self.condition.notify_all()

    @partial(jax.profiler.annotate_function, name="standalone/target/open_request")
    def open(self, req: Req) -> None:
        if req.rid in self.requests or not self.eligible(req):
            return
        if self.mode == "ssd" and getattr(self, "_pending_early_outcomes", None):
            self._flush_early_outcomes()
        command = None
        with self.condition:
            if req.rid not in self.requests:
                key = RequestKey(self.client_id, req.rid, next(self.request_generations))
                prefix = list(req.origin_input_ids) + req.output_ids
                self.requests[req.rid] = _TargetRequest(key, prefix.copy())
                command = OpenRequest(key, tuple(prefix))
        if command is not None:
            self.transport.send(command)

    @partial(jax.profiler.annotate_function, name="standalone/target/commit_and_send_outcome")
    def commit(self, req: Req, previous_output_len: int) -> None:
        if self.mode == "ssd" and getattr(self, "_pending_early_outcomes", None):
            self._flush_early_outcomes()
        command = None
        with self.condition:
            state = self.requests.get(req.rid)
            if state is None:
                return
            tokens = tuple(int(token) for token in req.output_ids[previous_output_len:])
            already_sent = state.outcome_sent_round == state.round_id
            if not already_sent:
                accepted, recovery = state.pending_outcome or (None, None)
                command = OutcomeMessage(
                    state.key,
                    state.round_id,
                    tokens,
                    accepted,
                    recovery,
                    req.finished(),
                    self._next_candidate_count(req),
                )
            if req.finished():
                del self.requests[req.rid]
                drain_overlap = (
                    self._pending_overlap is not None and self._pending_overlap.rid == req.rid
                )
            else:
                drain_overlap = False
                state.round_starts[state.round_id] = len(state.committed)
                if len(state.round_starts) > 32:
                    del state.round_starts[min(state.round_starts)]
                state.committed.extend(tokens)
                state.round_id += 1
                state.candidates = (
                    state.candidates[len(tokens) :]
                    if state.candidates[: len(tokens)] == tokens
                    else ()
                )
                branch = state.branch_candidates.get(tokens, ())
                if len(branch) > len(state.candidates):
                    state.candidates = branch
                    self.stats["eager_branch_hits"] += 1
                state.branch_candidates.clear()
                state.candidate_complete = False
                state.failed = False
                state.generate_requested = False
                state.pending_outcome = None
                state.outcome_sent_round = None
        if command is not None:
            if timing.enabled():
                timing.event(
                    "target.outcome_send",
                    **timing.identity(command.key, command.round_id),
                    accepted_length=command.accepted_length,
                    bonus=command.recovery_token,
                )
            self.transport.send(command)
        if drain_overlap:
            self._drain_pending_overlap()

    def _drain_pending_overlap(self) -> None:
        pending = getattr(self, "_pending_overlap", None)
        if pending is None:
            return
        self._pending_overlap = None
        jax.block_until_ready(pending.ids)
        if pending.extra_page_base is not None:
            _, allocator = self.target.get_memory_pool()
            allocator.free(np.array([pending.extra_page_base], dtype=np.int32))

    @partial(jax.profiler.annotate_function, name="standalone/target/discard_request")
    def discard(self, req: Req) -> None:
        if getattr(self, "_pending_overlap", None) is not None and (
            self._pending_overlap.rid == req.rid
        ):
            self._drain_pending_overlap()
        with self.condition:
            state = self.requests.pop(req.rid, None)
        if state is not None:
            self.transport.send(DiscardRequest(state.key))

    def close(self) -> None:
        self._drain_pending_overlap()
        with self.condition:
            if self.closed:
                return
            self.closed = True
            self.stopping = True
            self.condition.notify_all()
        self.transport.close()
        self.receiver.join(timeout=5)

    @partial(jax.profiler.annotate_function, name="standalone/serial/target/wait_candidates")
    def _wait_for_serial(self, states: Sequence[_TargetRequest | None]) -> None:
        with self.condition:
            while any(
                state is not None and not state.candidate_complete and not state.failed
                for state in states
            ):
                if self.stopping or not self.transport.is_alive():
                    raise RuntimeError("Standalone Draft stopped while generating candidates")
                self.condition.wait(timeout=0.1)

    @partial(jax.profiler.annotate_function, name="standalone/ssd/target/wait_neural_candidates")
    def _wait_for_ssd_neural(
        self,
        states: Sequence[_TargetRequest | None],
        limits: Sequence[int],
        *,
        min_ready: int | None = None,
        min_per_req: int | None = None,
    ) -> None:
        """Wait until at least min_ready (default: all) active requests have full proposals,
        and (when min_per_req is set) every active request has at least min_per_req candidates."""
        with self.condition:
            expected = []
            for state, limit in zip(states, limits, strict=True):
                if limit == 0:
                    continue
                if state is None:
                    raise RuntimeError("SSD neural verification requires an open Draft request")
                expected.append((state, state.round_id, limit))
            target_ready = len(expected) if min_ready is None else min(min_ready, len(expected))
            started = None
            try:
                while expected:
                    if getattr(self, "stopping", False) or not self.transport.is_alive():
                        raise RuntimeError(
                            "Standalone Draft stopped while waiting for neural candidates"
                        )
                    for state, round_id, _limit in expected:
                        if (
                            self.requests.get(state.key.rid) is not state
                            or state.round_id != round_id
                        ):
                            raise RuntimeError(
                                "SSD request changed while waiting for neural candidates"
                            )
                        if state.failed:
                            raise RuntimeError(
                                "Standalone Draft failed while repairing neural candidates"
                            )
                    pending = [
                        state for state, _, limit in expected if len(state.candidates) < limit
                    ]
                    floor_ok = min_per_req is None or all(
                        len(state.candidates) >= min(min_per_req, limit)
                        for state, _, limit in expected
                    )
                    if len(expected) - len(pending) >= target_ready and floor_ok:
                        return
                    if started is None:
                        started = time.perf_counter()
                        self.stats["ssd_neural_wait_batches"] += 1
                        self.stats["ssd_neural_wait_requests"] += len(pending)
                    elif time.perf_counter() - started > 30.0:
                        details = [
                            (
                                st.key.rid,
                                st.round_id,
                                len(st.candidates),
                                lim,
                                len(st.committed),
                                len(st.branch_candidates),
                            )
                            for st, _, lim in expected
                            if len(st.candidates) < lim
                        ]
                        logger.error(
                            "SSD neural wait timed out after %.1fs (transport_alive=%s): "
                            "pending(rid,round,have,need,committed,branches)=%s",
                            time.perf_counter() - started,
                            self.transport.is_alive(),
                            details,
                        )
                        raise TimeoutError(
                            f"SSD neural wait timed out for {len(details)} request(s): {details}"
                        )
                    self.condition.wait(timeout=0.1)
            finally:
                if started is not None:
                    self.stats["ssd_neural_wait_us"] += int((time.perf_counter() - started) * 1e6)

    def _candidate_limits(self, reqs: Sequence[Req]) -> list[int]:
        capacities = [self._next_candidate_count(req) for req in reqs]
        limits = [0] * len(reqs)
        budget = self.max_width - len(reqs)
        for depth in range(self.draft_tokens):
            for index, capacity in enumerate(capacities):
                if budget == 0:
                    return limits
                if capacity > depth:
                    limits[index] += 1
                    budget -= 1
        return limits

    def _maybe_launch_overlap(
        self,
        req: Req,
        state: _TargetRequest,
        prev_candidates: Sequence[int],
        prev_start: int,
        row: int,
        base_slot: int,
        width: int,
        prev_ids: Any,
        *,
        wait_budget_s: float = 0.0072,
    ) -> None:
        """Speculatively enqueue Round N+1 while Round N is executing on TPU."""
        from sgl_jax.srt.mem_cache.allocator import PagedTokenToKVPoolAllocator

        if (
            not getattr(self, "enable_target_overlap", False)
            or getattr(self, "_pending_overlap", None) is not None
            or _predict is not _DEFAULT_PREDICT
            or not can_use_packed_verify(self.target)
            or width != self.draft_tokens + 1
        ):
            return
        if state.overlap_cooldown > 0:
            state.overlap_cooldown -= 1
            self.stats["ssd_overlap_paused"] += 1
            return
        remaining = req.sampling_params.max_new_tokens - len(req.output_ids)
        if remaining < 2 * width:
            return
        max_req_len = getattr(self.target, "max_req_len", None)
        if (
            max_req_len is not None
            and getattr(req, "seqlen", prev_start) + 2 * width >= max_req_len
        ):
            return
        pool, allocator = self.target.get_memory_pool()
        page_size = allocator.page_size
        if page_size <= 1:
            return
        cache = getattr(self.target, "_standalone_verify_metadata_cache", None)
        if cache is None:
            return

        # Round N already allocated up to prev_start + width - 2.
        round_n_last_pos = prev_start + width - 2
        max_next_pos = prev_start + 2 * width - 2
        round_n_last_page = round_n_last_pos // page_size
        max_next_page = max_next_pos // page_size
        if max_next_page - round_n_last_page > 1:
            return
        needs_extra_page = max_next_page > round_n_last_page
        if needs_extra_page and type(allocator) is not PagedTokenToKVPoolAllocator:
            return

        expected_round = state.round_id
        extra_page_base: int | None = None
        if needs_extra_page:
            extra_slots = allocator.alloc(page_size)
            if extra_slots is None:
                return
            extra_page_base = int(extra_slots[0])

        launched = False
        try:
            # Pre-build slot_table and upload packed_base BEFORE sleeping for
            # Draft so that waking up only needs the tiny branch_table upload +
            # overlap_jit_dispatch (~0.35 ms off the post-Draft critical path).
            slot_len = 2 * width - 1
            slot_table = np.empty(slot_len, dtype=np.int32)
            req_to_token = pool.req_to_token
            for idx in range(slot_len):
                pos = prev_start + idx
                if pos <= round_n_last_pos:
                    slot_table[idx] = int(req_to_token[row, pos])
                elif pos // page_size == round_n_last_page:
                    slot_table[idx] = int(req_to_token[row, round_n_last_pos]) + (
                        pos - round_n_last_pos
                    )
                else:
                    assert extra_page_base is not None
                    slot_table[idx] = extra_page_base + (pos % page_size)

            base_end = prev_start + width
            existing_pages = (base_end + page_size - 1) // page_size
            needed_pages = max_next_page + 1
            extra_page_id = (
                (extra_page_base // page_size)
                if (extra_page_base is not None and needed_pages > existing_pages)
                else None
            )
            rows = np.array([row], dtype=np.int32)
            next_starts = np.array([prev_start], dtype=np.int32)
            next_widths = np.array([width], dtype=np.int32)
            patch_slot = extra_page_base is not None and needed_pages == existing_pages
            if patch_slot:
                req_to_token[row, max_next_page * page_size] = extra_page_base
            try:
                direct_base = cache.prepare_packed_target_direct(
                    self.target,
                    rows,
                    next_starts,
                    next_widths,
                    [[0] * width],
                    slot_table[:width],
                    self.verify_buckets,
                    extra_page_id=extra_page_id,
                )
            finally:
                if patch_slot:
                    req_to_token[row, max_next_page * page_size] = 0
            if direct_base is None:
                return
            prepared, _, logits_metadata, packed_base = direct_base

            deadline = time.perf_counter() + wait_budget_s
            max_branches = max(16, width)
            extracted: dict[tuple[int, int], tuple[int, ...]] = {}
            all_acc_ready_at: float | None = None
            with self.condition:
                while True:
                    if (
                        self.stopping
                        or self.requests.get(req.rid) is not state
                        or state.round_id != expected_round
                        or state.failed
                    ):
                        return
                    extracted = _extract_overlap_branches(
                        state.branch_candidates, prev_candidates, self.draft_tokens
                    )
                    covered_acc = len({acc for acc, _ in extracted})
                    if len(extracted) >= max_branches and covered_acc >= width:
                        break
                    if covered_acc >= width:
                        now = time.perf_counter()
                        if all_acc_ready_at is None:
                            all_acc_ready_at = now
                        elif now - all_acc_ready_at >= 0.0003:
                            break
                    if hasattr(prev_ids, "is_ready") and prev_ids.is_ready():
                        return
                    left = deadline - time.perf_counter()
                    if left <= 0:
                        break
                    self.condition.wait(timeout=min(left, 0.0003))

            # Never launch with a partial branch table or after Round N already finished.
            if len({acc for acc, _ in extracted}) < width:
                return
            if hasattr(prev_ids, "is_ready") and prev_ids.is_ready():
                return

            table_dev, selected_branches = prepare_overlap_branch_table(
                self.target, prev_candidates, extracted, self.draft_tokens, slot_table
            )
            if len({acc for acc, _ in selected_branches}) < width:
                return
            next_bid = acc_global_bid()
            next_ids, next_misses = predict_fused_verify_overlap(
                self.target,
                prepared,
                logits_metadata,
                packed_base,
                prev_ids,
                table_dev,
                width=width,
            )
            launched = True
        finally:
            if not launched and extra_page_base is not None:
                allocator.free(np.array([extra_page_base], dtype=np.int32))
        self._pending_overlap = _PendingOverlap(
            rid=req.rid,
            round_id=expected_round + 1,
            prev_start=prev_start,
            width=width,
            draft_tokens=self.draft_tokens,
            selected_branches=selected_branches,
            ids=next_ids,
            misses=next_misses,
            bid=next_bid,
            row=row,
            base_slot=base_slot,
            slot_table=slot_table,
            extra_page_base=extra_page_base,
        )
        self.stats["ssd_overlap_launches"] += 1

    def _maybe_launch_overlap_batch(
        self,
        reqs: Sequence[Req],
        states: Sequence[_TargetRequest | None],
        prev_candidates_list: Sequence[Sequence[int]],
        prev_starts: np.ndarray,
        rows: np.ndarray,
        widths: np.ndarray,
        prev_ids: Any,
        *,
        wait_budget_s: float = 0.0095,
    ) -> None:
        """Speculatively enqueue Round N+1 for a packed batch while Round N runs."""
        num_reqs = len(reqs)
        width = self.draft_tokens + 1
        if (
            num_reqs < 2
            or num_reqs > 8
            or not getattr(self, "enable_target_overlap", False)
            or getattr(self, "_pending_overlap", None) is not None
            or _predict is not _DEFAULT_PREDICT
            or not can_use_packed_verify(self.target)
            or any(int(w) != width for w in widths)
            or any(st is None for st in states)
        ):
            return
        st_list: list[_TargetRequest] = [st for st in states if st is not None]
        if any(st.overlap_cooldown > 0 for st in st_list):
            for st in st_list:
                if st.overlap_cooldown > 0:
                    st.overlap_cooldown -= 1
            self.stats["ssd_overlap_paused"] += 1
            return
        pool, allocator = self.target.get_memory_pool()
        page_size = allocator.page_size
        if page_size <= 1:
            return
        cache = getattr(self.target, "_standalone_verify_metadata_cache", None)
        if cache is None:
            return
        max_req_len = getattr(self.target, "max_req_len", None)
        slot_len = 2 * width - 1
        req_to_token = pool.req_to_token
        slot_tables: list[np.ndarray] = []
        expected_rounds: list[int] = []
        for r in range(num_reqs):
            req = reqs[r]
            st = st_list[r]
            s_prev = int(prev_starts[r])
            row = int(rows[r])
            if req.sampling_params.max_new_tokens - len(req.output_ids) < 2 * width:
                return
            if (
                max_req_len is not None
                and getattr(req, "seqlen", s_prev) + 2 * width >= max_req_len
            ):
                return
            round_n_last_pos = s_prev + width - 2
            max_next_pos = s_prev + 2 * width - 2
            # Keep BS=2 Overlap-1 strictly intra-page (covers ~94% of steps with zero page swap).
            if max_next_pos // page_size != round_n_last_pos // page_size:
                return
            stbl = np.empty(slot_len, dtype=np.int32)
            base_slot_last = int(req_to_token[row, round_n_last_pos])
            for idx in range(slot_len):
                pos = s_prev + idx
                if pos <= round_n_last_pos:
                    stbl[idx] = int(req_to_token[row, pos])
                else:
                    stbl[idx] = base_slot_last + (pos - round_n_last_pos)
            slot_tables.append(stbl)
            expected_rounds.append(st.round_id)

        _, target_bs_buckets, _ = self.target.get_precompile_paddings()
        bs_bucket = next((b for b in target_bs_buckets if b >= num_reqs), target_bs_buckets[-1])
        target_verify_tokens = min(self.verify_buckets[-1], bs_bucket * width)
        pinned_bucket = next(
            (b for b in self.verify_buckets if b >= target_verify_tokens), self.verify_buckets[-1]
        )
        direct_base = cache.prepare_packed_target_direct(
            self.target,
            np.asarray(rows, dtype=np.int32),
            np.asarray(prev_starts, dtype=np.int32),
            np.full(num_reqs, width, dtype=np.int32),
            [[0] * width for _ in range(num_reqs)],
            np.concatenate([stbl[:width] for stbl in slot_tables]),
            [pinned_bucket],
        )
        if direct_base is None:
            return
        prepared, _, logits_metadata, packed_base = direct_base

        deadline = time.perf_counter() + wait_budget_s
        max_branches = max(16, width)
        extracted_list: list[dict[tuple[int, int], tuple[int, ...]]] = [{} for _ in range(num_reqs)]
        all_acc_ready_at: float | None = None
        with self.condition:
            while True:
                for r in range(num_reqs):
                    if (
                        self.stopping
                        or self.requests.get(reqs[r].rid) is not st_list[r]
                        or st_list[r].round_id != expected_rounds[r]
                        or st_list[r].failed
                    ):
                        return
                    extracted_list[r] = _extract_overlap_branches(
                        st_list[r].branch_candidates, prev_candidates_list[r], self.draft_tokens
                    )
                all_covered = all(len({acc for acc, _ in ext}) >= width for ext in extracted_list)
                if all_covered and all(len(ext) >= max_branches for ext in extracted_list):
                    break
                if all_covered:
                    now = time.perf_counter()
                    if all_acc_ready_at is None:
                        all_acc_ready_at = now
                    elif now - all_acc_ready_at >= 0.0003:
                        break
                if hasattr(prev_ids, "is_ready") and prev_ids.is_ready():
                    return
                left = deadline - time.perf_counter()
                if left <= 0:
                    break
                self.condition.wait(timeout=min(left, 0.0003))

        if not all(len({acc for acc, _ in ext}) >= width for ext in extracted_list):
            return
        if hasattr(prev_ids, "is_ready") and prev_ids.is_ready():
            return

        table_dev, selected_per_req = prepare_overlap_branch_table_batch(
            self.target,
            [list(c) for c in prev_candidates_list],
            extracted_list,
            self.draft_tokens,
            slot_tables,
        )
        if not all(len({acc for acc, _ in sel}) >= width for sel in selected_per_req):
            return
        next_bid = acc_global_bid()
        next_ids, next_misses = predict_fused_verify_overlap(
            self.target,
            prepared,
            logits_metadata,
            packed_base,
            prev_ids,
            table_dev,
            width=width,
            num_reqs=num_reqs,
        )
        batch_rows = tuple(
            (
                reqs[r].rid,
                expected_rounds[r] + 1,
                int(prev_starts[r]),
                int(rows[r]),
                selected_per_req[r],
                slot_tables[r],
            )
            for r in range(num_reqs)
        )
        self._pending_overlap = _PendingOverlap(
            rid=reqs[0].rid,
            round_id=expected_rounds[0] + 1,
            prev_start=int(prev_starts[0]),
            width=width,
            draft_tokens=self.draft_tokens,
            selected_branches=selected_per_req[0],
            ids=next_ids,
            misses=next_misses,
            bid=next_bid,
            row=int(rows[0]),
            base_slot=int(slot_tables[0][0]),
            slot_table=slot_tables[0],
            extra_page_base=None,
            batch_rows=batch_rows,
        )
        self.stats["ssd_overlap_launches"] += 1

    def _flush_early_outcomes(self) -> None:
        pending = getattr(self, "_pending_early_outcomes", None)
        if not pending:
            return
        outcomes = tuple(pending)
        pending.clear()
        if len(outcomes) == 1:
            self.transport.send(outcomes[0])
        else:
            self.transport.send(OutcomeBatchMessage(outcomes))

    @partial(jax.profiler.annotate_function, name="standalone/ssd/target/round")
    def verify(self, batch: ScheduleBatch, *, on_submitted=None) -> VerifyResult | None:
        self._flush_early_outcomes()
        info = batch.reqs_info[0]
        reqs = info.reqs
        if not reqs or len(reqs) > self.max_width or any(not self.eligible(req) for req in reqs):
            self._drain_pending_overlap()
            return None
        require_neural = self.mode == "ssd" and len(reqs) <= SSD_NEURAL_WAIT_MAX_BATCH_SIZE
        timing_rows = []
        if timing.enabled():
            with self.condition:
                timing_rows = [
                    timing.identity(self.requests[r.rid].key, self.requests[r.rid].round_id)
                    for r in reqs
                    if r.rid in self.requests
                ]
            timing.event("target.round_start", rows=timing_rows)
        with (
            jax.profiler.TraceAnnotation("standalone/ssd/target/select_candidates"),
            timing.span("target.select_candidates", rows=timing_rows),
        ):
            limits = self._candidate_limits(reqs)
            commands = []
            with self.condition:
                states = [self.requests.get(req.rid) for req in reqs]
                if self.mode == "serial":
                    for state, limit in zip(states, limits, strict=True):
                        if state is not None and limit and not state.generate_requested:
                            state.generate_requested = True
                            commands.append(GenerateRequest(state.key, state.round_id, limit))
            if commands:
                self.transport.send(GenerateBatchRequest(tuple(commands)))
                self._wait_for_serial(
                    [state for state, limit in zip(states, limits, strict=True) if limit]
                )
            with self.condition:
                if self.mode == "ssd":
                    # Snapshot readiness before any wait: was the active-path
                    # candidate present in time for this verify round?
                    for state, limit in zip(states, limits, strict=True):
                        if limit == 0:
                            continue
                        if state is not None and len(state.candidates) >= limit:
                            self.stats["ssd_active_ready_before_verify"] += 1
                        else:
                            self.stats["ssd_active_not_ready_before_verify"] += 1
                partial_fallback = False
                if require_neural:
                    active_pairs = [
                        (state, limit)
                        for state, limit in zip(states, limits, strict=True)
                        if state is not None and limit > 0
                    ]
                    ready_count = sum(
                        1 for state, limit in active_pairs if len(state.candidates) >= limit
                    )
                    # For BS <= 3 (including BS=1 and BS=2 Overlap-1), synchronize
                    # all active requests to full limit so every row has uniform width.
                    # For BS = 4..8, use Partial-K Ready Launch: require >= 50% full-ready
                    # AND every active request >= 1 neural candidate (zero phase-shift!),
                    # avoiding multi-ms stalls waiting for a single straggler's d2/d3.
                    # For BS >= 9, use quorum partial fallback.
                    n_active = len(active_pairs)
                    if n_active >= 9:
                        quorum = (n_active * 5 + 7) // 8
                        partial_fallback = True
                        if ready_count < quorum:
                            with timing.span("target.wait_candidates", rows=timing_rows):
                                self._wait_for_ssd_neural(states, limits, min_ready=quorum)
                        unready = [
                            (state, limit)
                            for state, limit in active_pairs
                            if len(state.candidates) < limit
                        ]
                        if unready:
                            if all(len(state.candidates) > 0 for state, _ in unready):
                                micro_wait = (
                                    min(self.wait_seconds, 0.001)
                                    if self.wait_seconds > 0
                                    else 0.001
                                )
                                self.condition.wait_for(
                                    lambda: self.stopping
                                    or all(
                                        state.failed or len(state.candidates) >= limit
                                        for state, limit in unready
                                    ),
                                    timeout=micro_wait,
                                )
                            if any(len(state.candidates) < limit for state, limit in unready):
                                self.stats["ssd_saguaro_fallbacks"] += 1
                    elif n_active >= (4 if self.draft_tokens >= 4 else 6):
                        quorum = (n_active + 1) // 2
                        partial_fallback = True
                        min_k = min(2, self.draft_tokens)
                        with timing.span("target.wait_candidates", rows=timing_rows):
                            self._wait_for_ssd_neural(
                                states, limits, min_ready=quorum, min_per_req=min_k
                            )
                        unready = [
                            (state, limit)
                            for state, limit in active_pairs
                            if len(state.candidates) < limit
                        ]
                        if unready:
                            self.condition.wait_for(
                                lambda: self.stopping
                                or all(
                                    state.failed or len(state.candidates) >= limit
                                    for state, limit in unready
                                ),
                                timeout=0.0003,
                            )
                            if any(len(state.candidates) < limit for state, limit in unready):
                                self.stats["ssd_partial_k_launches"] += 1
                    else:
                        with timing.span("target.wait_candidates", rows=timing_rows):
                            self._wait_for_ssd_neural(states, limits)
                waiting = [
                    state
                    for state, limit in zip(states, limits, strict=True)
                    if state is not None and limit
                ]
                if self.mode == "ssd" and not require_neural and waiting and self.wait_seconds > 0:
                    self.condition.wait_for(
                        lambda: all(state.failed or state.candidates for state in waiting),
                        timeout=self.wait_seconds,
                    )
                candidates = []
                plans = []
                for state, limit in zip(states, limits, strict=True):
                    ready = list(state.candidates[:limit]) if state is not None else []
                    self.stats["model_candidates"] += len(ready)
                    if require_neural and not partial_fallback and len(ready) != limit:
                        raise RuntimeError("SSD neural proposal changed before verification")
                    if not require_neural and state is not None and not ready and limit:
                        ready = ngram_proposals(state.committed, limit)
                        self.stats["ngram_candidates"] += len(ready)
                    candidates.append(ready)
                    if state is not None and self.mode == "ssd":
                        ready_tuple = tuple(ready)
                        if not (
                            state.plan_sent_round == state.round_id
                            and state.plan_sent_candidates == ready_tuple
                        ):
                            plans.append(PlanRequest(state.key, state.round_id, ready_tuple))
                if not any(candidates):
                    self._drain_pending_overlap()
                    self.stats["target_only_steps"] += 1
                    return None

        plan_sent = False

        def _send_plans():
            nonlocal plan_sent
            if plans and not plan_sent:
                plan_sent = True
                timing.event("target.plan_send", rows=timing_rows)
                self.transport.send(PlanBatchRequest(tuple(plans)))

        def _post_submit():
            _send_plans()
            if on_submitted is not None:
                on_submitted()

        # Dispatch PlanBatchRequest immediately BEFORE Target prepare + jit_dispatch
        # (~1.4-1.6 ms head start for Draft's branch cohort on every non-overlap step).
        _send_plans()
        prep_t0 = time.perf_counter()
        with (
            jax.profiler.TraceAnnotation("standalone/ssd/target/prepare_verify"),
            timing.span("target.prepare_verify", rows=timing_rows),
        ):
            widths = np.array([len(ids) + 1 for ids in candidates], dtype=np.int32)
            rows = info.req_pool_indices
            pool, allocator = self.target.get_memory_pool()
            starts = info.seq_lens.copy()
            pending = getattr(self, "_pending_overlap", None)
            self._pending_overlap = None
            overlap_hit = False
            acc_prev = -1
            acc_prevs: list[int] = []
            if pending is not None:
                if pending.batch_rows is not None:
                    if len(reqs) == len(pending.batch_rows) and all(
                        int(w) == pending.width for w in widths
                    ):
                        matched_all = True
                        for r, (p_rid, p_round, p_start, p_row, p_sel, _p_stbl) in enumerate(
                            pending.batch_rows
                        ):
                            st_r = states[r]
                            if (
                                reqs[r].rid != p_rid
                                or st_r is None
                                or st_r.round_id != p_round
                                or int(rows[r]) != p_row
                            ):
                                matched_all = False
                                break
                            acc_r = int(starts[r]) - 1 - p_start
                            key_r = (acc_r, int(info.input_ids[r]))
                            if key_r not in p_sel or tuple(candidates[r]) != p_sel[key_r]:
                                matched_all = False
                                break
                            acc_prevs.append(acc_r)
                        if matched_all:
                            overlap_hit = True
                elif (
                    len(reqs) == 1
                    and reqs[0].rid == pending.rid
                    and states[0] is not None
                    and states[0].round_id == pending.round_id
                    and int(widths[0]) == pending.width
                    and int(rows[0]) == pending.row
                ):
                    s_cur = int(starts[0])
                    acc_prev = s_cur - 1 - pending.prev_start
                    key_prev = (acc_prev, int(info.input_ids[0]))
                    if (
                        key_prev in pending.selected_branches
                        and tuple(candidates[0]) == pending.selected_branches[key_prev]
                    ):
                        overlap_hit = True
                if not overlap_hit:
                    jax.block_until_ready(pending.ids)
                    if pending.extra_page_base is not None:
                        allocator.free(np.array([pending.extra_page_base], dtype=np.int32))
                    self.stats["ssd_overlap_misses"] += 1
                if states[0] is not None:
                    win = states[0].overlap_window
                    win.append(1 if overlap_hit else 0)
                    if not overlap_hit and len(win) >= 12 and (sum(win) / len(win)) < 0.70:
                        # Only pause Overlap-1 when sustained hit rate drops below 70%.
                        states[0].overlap_cooldown = 4

            if overlap_hit:
                assert pending is not None
                _send_plans()
                if pending.batch_rows is not None:
                    for r, (_p_rid, _p_round, _p_start, p_row, _p_sel, p_stbl) in enumerate(
                        pending.batch_rows
                    ):
                        s_cur = int(starts[r])
                        acc_r = acc_prevs[r]
                        used_slots = p_stbl[acc_r : acc_r + pending.width]
                        pool.write((p_row, slice(s_cur, s_cur + pending.width - 1)), used_slots[1:])
                else:
                    row0 = int(rows[0])
                    s_cur = int(starts[0])
                    used_slots = pending.slot_table[acc_prev : acc_prev + pending.width]
                    actual_anchor = int(pool.req_to_token[row0, s_cur - 1])
                    extra_consumed = False
                    if pending.extra_page_base is not None:
                        extra_page_id = pending.extra_page_base // allocator.page_size
                        if any(
                            int(sl) // allocator.page_size == extra_page_id for sl in used_slots
                        ):
                            extra_consumed = True
                            if actual_anchor != int(used_slots[0]):
                                allocator.free(np.array([actual_anchor], dtype=np.int32))
                                pool.write((row0, slice(s_cur - 1, s_cur)), used_slots[:1])
                    pool.write((row0, slice(s_cur, s_cur + pending.width - 1)), used_slots[1:])
                    if pending.extra_page_base is not None and not extra_consumed:
                        allocator.free(np.array([pending.extra_page_base], dtype=np.int32))
            else:
                if _allocate(pool, allocator, rows, starts, widths - 1) is None:
                    with self.condition:
                        self.stats["target_kv_fallbacks"] += 1
                    return None

            direct_packed = None
            work = None
            if not overlap_hit:
                inputs = [
                    [int(anchor), *ids]
                    for anchor, ids in zip(info.input_ids, candidates, strict=True)
                ]
                if len(rows) == 1:
                    s0 = int(starts[0])
                    slots = pool.req_to_token[int(rows[0]), s0 - 1 : s0 + int(widths[0]) - 1]
                else:
                    slots = np.concatenate(
                        [
                            pool.req_to_token[row, start - 1 : start + width - 1]
                            for row, start, width in zip(rows, starts, widths, strict=True)
                        ]
                    )
                bid = acc_global_bid()
                # Pin each bs_bucket to a single verify token bucket
                # (bs_bucket * (draft_tokens + 1)) to avoid O(bs_buckets * token_buckets)
                # XLA compilations as concurrent batches drain from BS=32 down to BS=1.
                _, target_bs_buckets, _ = self.target.get_precompile_paddings()
                bs_bucket = next(
                    (b for b in target_bs_buckets if b >= len(rows)), target_bs_buckets[-1]
                )
                target_verify_tokens = min(
                    self.verify_buckets[-1],
                    max(int(widths.sum()), bs_bucket * (self.draft_tokens + 1)),
                )
                pinned_bucket = next(
                    (b for b in self.verify_buckets if b >= target_verify_tokens),
                    self.verify_buckets[-1],
                )
                step_verify_buckets = [pinned_bucket]
                if _predict is _DEFAULT_PREDICT and can_use_packed_verify(self.target):
                    cache = getattr(self.target, "_standalone_verify_metadata_cache", None)
                    if cache is not None:
                        with timing.span("target.prepare_metadata"):
                            direct_packed = cache.prepare_packed_target_direct(
                                self.target,
                                rows,
                                starts - 1,
                                widths,
                                inputs,
                                slots,
                                step_verify_buckets,
                            )
                work = (
                    None
                    if direct_packed is not None
                    else _worker_batch(
                        self.target,
                        bid,
                        rows,
                        starts - 1,
                        inputs,
                        slots,
                        decode=bool(np.all(widths == 1)),
                        verify_buckets=step_verify_buckets,
                    )
                )
        self.stats["target_prepare_us"] += int((time.perf_counter() - prep_t0) * 1e6)
        with (
            jax.profiler.TraceAnnotation("standalone/ssd/target/execute_verify"),
            timing.span("target.execute_verify", rows=timing_rows),
        ):
            if overlap_hit:
                assert pending is not None
                bid = pending.bid
                self.stats["ssd_overlap_hits"] += 1
                _post_submit()
                if len(reqs) == 1 and states[0] is not None:
                    s0 = int(starts[0])
                    self._maybe_launch_overlap(
                        reqs[0],
                        states[0],
                        candidates[0],
                        s0,
                        int(rows[0]),
                        int(pool.req_to_token[int(rows[0]), s0 - 1]),
                        int(widths[0]),
                        pending.ids,
                    )
                elif 2 <= len(reqs) <= 8:
                    self._maybe_launch_overlap_batch(
                        reqs, states, candidates, starts, rows, widths, pending.ids
                    )
                collect_t0 = time.perf_counter()
                with (
                    jax.profiler.TraceAnnotation("standalone/host/collect_predictions"),
                    timing.span("model.collect", batch_id=bid),
                ):
                    predictions = np.asarray(jax.device_get(pending.ids))
                self.stats["target_collect_us"] += int((time.perf_counter() - collect_t0) * 1e6)
                misses = pending.misses
            elif direct_packed is not None:
                prepared, _, logits_metadata, packed_inputs = direct_packed
                sub_t0 = time.perf_counter()
                with timing.span("model.submit", batch_id=bid):
                    ids, misses = predict_fused_verify(
                        self.target, prepared, logits_metadata, packed_inputs
                    )
                self.stats["target_submit_us"] += int((time.perf_counter() - sub_t0) * 1e6)
                _post_submit()
                if len(reqs) == 1 and states[0] is not None:
                    s0 = int(starts[0])
                    self._maybe_launch_overlap(
                        reqs[0],
                        states[0],
                        candidates[0],
                        s0,
                        int(rows[0]),
                        int(pool.req_to_token[int(rows[0]), s0 - 1]),
                        int(widths[0]),
                        ids,
                    )
                elif 2 <= len(reqs) <= 8:
                    self._maybe_launch_overlap_batch(
                        reqs, states, candidates, starts, rows, widths, ids
                    )
                collect_t0 = time.perf_counter()
                with (
                    jax.profiler.TraceAnnotation("standalone/host/collect_predictions"),
                    timing.span("model.collect", batch_id=bid),
                ):
                    predictions = np.asarray(jax.device_get(ids))
                self.stats["target_collect_us"] += int((time.perf_counter() - collect_t0) * 1e6)
            elif on_submitted is not None and _predict is _DEFAULT_PREDICT:
                with timing.span("model.submit", batch_id=bid):
                    ids, misses = _predict_async(self.target, work, cache_metadata=True)
                _post_submit()
                with (
                    jax.profiler.TraceAnnotation("standalone/host/collect_predictions"),
                    timing.span("model.collect", batch_id=bid),
                ):
                    predictions = np.asarray(jax.device_get(ids))
            else:
                _send_plans()
                predictions, misses = _predict(self.target, work, cache_metadata=True)
            self.stats["target_compile_misses"] += misses

        with (
            jax.profiler.TraceAnnotation("standalone/ssd/target/accept_predictions"),
            timing.span("target.accept_predictions", rows=timing_rows),
        ):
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
                if require_neural:
                    self.stats["ssd_neural_verify_batches"] += 1
                self.stats["verified_candidates"] += sum(map(len, candidates))
                self.stats["verified_requests"] += len(accepted)
                for count in accepted:
                    # Unlike framework accept_length, this excludes Target's bonus.
                    self.stats[f"accepted_draft_length_{count}"] += 1
        return bid, outputs, accepted, widths, misses

    @partial(jax.profiler.annotate_function, name="standalone/ssd/target/trim_rejected_kv")
    def finish_verify(
        self,
        batch: ScheduleBatch,
        index: int,
        committed_count: int,
        accepted_count: int,
        width: int,
        output_tokens: Sequence[int] | None = None,
    ) -> None:
        info = batch.reqs_info[0]
        req = info.reqs[index]
        start = int(info.seq_lens[index])
        keep = start + committed_count - 1
        pool, allocator = self.target.get_memory_pool()
        _trim(pool, allocator, req.req_pool_idx, keep, start + width - 1)
        info.seq_lens[index] = keep
        info.seq_lens_sum += committed_count - 1
        req.kv_committed_len = req.kv_allocated_len = keep
        early_command = None
        with self.condition:
            state = self.requests.get(req.rid)
            if state is not None and output_tokens is not None:
                if committed_count > accepted_count:
                    state.pending_outcome = (accepted_count, int(output_tokens[accepted_count]))
                # Target has already produced the complete output token list at
                # this point. Send the outcome while the scheduler is still
                # processing this batch so Draft can start repair/promotion
                # before the later commit bookkeeping runs.
                if self.mode == "ssd" and state.outcome_sent_round != state.round_id:
                    tokens_tuple = tuple(int(token) for token in output_tokens)
                    next_limit = self._next_candidate_count(req)
                    req_finished = getattr(req, "finished", lambda: False)()
                    plan_cands: tuple[int, ...] | None = None
                    if not req_finished and next_limit > 0:
                        next_cands = (
                            state.candidates[len(tokens_tuple) :]
                            if state.candidates[: len(tokens_tuple)] == tokens_tuple
                            else ()
                        )
                        branch = state.branch_candidates.get(tokens_tuple, ())
                        if len(branch) > len(next_cands):
                            next_cands = branch
                        if len(next_cands) >= next_limit:
                            plan_cands = tuple(next_cands[:next_limit])
                            state.plan_sent_round = state.round_id + 1
                            state.plan_sent_candidates = plan_cands
                    early_command = OutcomeMessage(
                        state.key,
                        state.round_id,
                        tokens_tuple,
                        state.pending_outcome[0] if state.pending_outcome is not None else None,
                        state.pending_outcome[1] if state.pending_outcome is not None else None,
                        req_finished,
                        next_limit,
                        plan_cands,
                    )
                    state.outcome_sent_round = state.round_id
            self.stats["accepted_candidates"] += min(committed_count, accepted_count)
        if early_command is not None:
            self.stats["ssd_early_outcome_sends"] += 1
            if early_command.next_plan_candidates is not None:
                self.stats["ssd_early_plan_sends"] = self.stats.get("ssd_early_plan_sends", 0) + 1
            if timing.enabled():
                timing.event(
                    "target.outcome_send",
                    **timing.identity(early_command.key, early_command.round_id),
                    accepted_length=early_command.accepted_length,
                    bonus=early_command.recovery_token,
                    bundled_plan=early_command.next_plan_candidates is not None,
                )
            if len(info.reqs) <= 1:
                self.transport.send(early_command)
            else:
                buf = getattr(self, "_pending_early_outcomes", None)
                if buf is None:
                    buf = self._pending_early_outcomes = []
                buf.append(early_command)
                if index >= len(info.reqs) - 1:
                    self._flush_early_outcomes()

    def profile_draft(
        self,
        output_dir: str | None,
        host_tracer_level: int | None = None,
        python_tracer_level: int | None = None,
    ) -> None:
        """Wait for the isolated profiler to initialize or finish flushing."""
        if self.mode != "ssd":
            return
        if output_dir is None:
            timing.stop()
        ticket = next(self.snapshot_tickets)
        self.transport.send(
            ProfileRequest(ticket, output_dir, host_tracer_level, python_tracer_level)
        )
        with self.condition:
            ready = self.condition.wait_for(
                lambda: ticket in self.profile_results or self.stopping, timeout=120
            )
            if not ready or ticket not in self.profile_results:
                raise RuntimeError("Draft profiler did not acknowledge the request")
            error = self.profile_results.pop(ticket)
        if error is not None:
            raise RuntimeError(f"Draft profiler failed:\n{error}")
        if output_dir is not None:
            timing.start(output_dir, "target")

    def snapshot(self) -> dict[str, Any]:
        ticket = next(self.snapshot_tickets)
        try:
            self.transport.send(SnapshotRequest(ticket))
        except RuntimeError:
            draft = {"status": "stopped"}
        else:
            with self.condition:
                self.condition.wait_for(
                    lambda: ticket in self.snapshots or self.stopping,
                    timeout=1,
                )
                draft = self.snapshots.pop(ticket, {"status": "unavailable"})
        with self.condition:
            return {
                "mode": self.mode,
                "draft_pid": self.draft_pid,
                **self.stats,
                "verify_metadata": dict(
                    getattr(
                        getattr(self.target, "_standalone_verify_metadata_cache", None), "stats", {}
                    )
                ),
                "active_requests": len(self.requests),
                "queued_candidates": sum(len(state.candidates) for state in self.requests.values()),
                "draft": draft,
            }


def create_standalone_worker(
    args: ServerArgs,
    target: ModelWorker,
    tokenizer: Any,
) -> StandaloneWorker:
    return StandaloneWorker(args, target, tokenizer)
