"""Target-side client for serial and process-isolated standalone Draft execution."""

from __future__ import annotations

import itertools
import logging
import os
import queue
import threading
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import jax
import numpy as np

from sgl_jax.srt.managers.schedule_batch import Req, ScheduleBatch, acc_global_bid
from sgl_jax.srt.speculative.standalone_draft_engine import (
    _allocate,
    _predict,
    _trim,
    _worker_batch,
)
from sgl_jax.srt.speculative.standalone_draft_state import (
    ngram_proposals,
    verify_greedy,
)
from sgl_jax.srt.speculative.standalone_protocol import (
    CandidateMessage,
    DiscardRequest,
    ErrorMessage,
    GenerateRequest,
    OpenRequest,
    OutcomeMessage,
    PlanRequest,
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
)

if TYPE_CHECKING:
    from sgl_jax.srt.managers.tp_worker import ModelWorker
    from sgl_jax.srt.server_args import ServerArgs

logger = logging.getLogger(__name__)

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
        self.stopping = False
        self.closed = False
        self.client_id = client_id or f"target-{os.getpid()}-{id(self):x}"

        architectures = target.model_config.hf_config.architectures
        if architectures != ["Qwen3ForCausalLM"]:
            raise ValueError("STANDALONE currently supports Qwen3ForCausalLM")
        if transport is None:
            transport_cls = SerialDraftTransport if self.mode == "serial" else DraftProcessTransport
            transport = transport_cls(
                args,
                tokenizer.get_vocab(),
                architectures,
                target.model_config.vocab_size,
            )
        self.transport = transport
        try:
            ready = self.transport.receive(timeout=600)
        except queue.Empty as exc:
            self.transport.close()
            raise TimeoutError("Standalone Draft did not become ready within 600 seconds") from exc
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
            with self.condition:
                if isinstance(event, CandidateMessage):
                    state = self.requests.get(event.key.rid)
                    if (
                        state is not None
                        and state.key == event.key
                        and state.round_id == event.round_id
                    ):
                        state.candidates = event.candidates
                        state.candidate_complete = event.complete
                        state.failed = event.failed
                    else:
                        self.stats["stale_candidate_messages"] += 1
                elif isinstance(event, SnapshotMessage):
                    self.snapshots[event.ticket] = event.values
                elif isinstance(event, ErrorMessage):
                    self.stats["draft_process_errors"] += 1
                    if event.key is not None:
                        state = self.requests.get(event.key.rid)
                        if state is not None and state.key == event.key:
                            state.failed = True
                            state.candidate_complete = True
                    logger.error(
                        "Standalone Draft failed during %s:\n%s",
                        event.operation,
                        event.detail,
                    )
                elif isinstance(event, StoppedMessage):
                    self.stopping = True
                    self.condition.notify_all()
                    return
                else:
                    self.stats["unknown_draft_messages"] += 1
                self.condition.notify_all()

    def open(self, req: Req) -> None:
        if not self.eligible(req):
            return
        command = None
        with self.condition:
            if req.rid not in self.requests:
                key = RequestKey(self.client_id, req.rid, next(self.request_generations))
                prefix = list(req.origin_input_ids) + req.output_ids
                self.requests[req.rid] = _TargetRequest(key, prefix.copy())
                command = OpenRequest(key, tuple(prefix))
        if command is not None:
            self.transport.send(command)

    def commit(self, req: Req, previous_output_len: int) -> None:
        command = None
        with self.condition:
            state = self.requests.get(req.rid)
            if state is None:
                return
            tokens = tuple(int(token) for token in req.output_ids[previous_output_len:])
            accepted, recovery = state.pending_outcome or (None, None)
            command = OutcomeMessage(
                state.key,
                state.round_id,
                tokens,
                accepted,
                recovery,
                req.finished(),
            )
            if req.finished():
                del self.requests[req.rid]
            else:
                state.committed.extend(tokens)
                state.round_id += 1
                state.candidates = ()
                state.candidate_complete = False
                state.failed = False
                state.generate_requested = False
                state.pending_outcome = None
        self.transport.send(command)

    def discard(self, req: Req) -> None:
        with self.condition:
            state = self.requests.pop(req.rid, None)
        if state is not None:
            self.transport.send(DiscardRequest(state.key))

    def close(self) -> None:
        with self.condition:
            if self.closed:
                return
            self.closed = True
            self.stopping = True
            self.condition.notify_all()
        self.transport.close()
        self.receiver.join(timeout=5)

    def _wait_for_serial(self, states: Sequence[_TargetRequest | None]) -> None:
        with self.condition:
            while any(
                state is not None and not state.candidate_complete and not state.failed
                for state in states
            ):
                if self.stopping or not self.transport.is_alive():
                    raise RuntimeError("Standalone Draft stopped while generating candidates")
                self.condition.wait(timeout=0.1)

    def _candidate_limits(self, reqs: Sequence[Req]) -> list[int]:
        capacities = [
            max(
                0,
                min(
                    self.draft_tokens,
                    req.sampling_params.max_new_tokens - len(req.output_ids) - 1,
                    self.target.max_req_len - req.seqlen,
                ),
            )
            for req in reqs
        ]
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

    def verify(self, batch: ScheduleBatch) -> VerifyResult | None:
        info = batch.reqs_info[0]
        reqs = info.reqs
        if not reqs or len(reqs) > self.max_width or any(not self.eligible(req) for req in reqs):
            return None
        limits = self._candidate_limits(reqs)
        commands = []
        with self.condition:
            states = [self.requests.get(req.rid) for req in reqs]
            if self.mode == "serial":
                for state, limit in zip(states, limits, strict=True):
                    if state is not None and limit and not state.generate_requested:
                        state.generate_requested = True
                        commands.append(GenerateRequest(state.key, state.round_id, limit))
        for command in commands:
            self.transport.send(command)
        if commands:
            self._wait_for_serial(states)

        with self.condition:
            waiting = [
                state
                for state, limit in zip(states, limits, strict=True)
                if state is not None and limit
            ]
            if self.mode == "ssd" and waiting and self.wait_seconds > 0:
                self.condition.wait_for(
                    lambda: all(state.failed or state.candidates for state in waiting),
                    timeout=self.wait_seconds,
                )
            candidates = []
            plans = []
            for state, limit in zip(states, limits, strict=True):
                ready = list(state.candidates[:limit]) if state is not None else []
                if state is not None and not ready and limit:
                    ready = ngram_proposals(state.committed, limit)
                    self.stats["ngram_candidates"] += len(ready)
                candidates.append(ready)
                if state is not None and self.mode == "ssd":
                    plans.append(PlanRequest(state.key, state.round_id, tuple(ready)))
            if not any(candidates):
                self.stats["target_only_steps"] += 1
                return None
        for command in plans:
            self.transport.send(command)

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
        work = _worker_batch(
            self.target,
            acc_global_bid(),
            rows,
            starts - 1,
            inputs,
            slots,
            decode=bool(np.all(widths == 1)),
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
        with self.condition:
            state = self.requests.get(req.rid)
            if state is not None and output_tokens is not None and committed_count > accepted_count:
                state.pending_outcome = (accepted_count, int(output_tokens[accepted_count]))
            self.stats["accepted_candidates"] += min(committed_count, accepted_count)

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
