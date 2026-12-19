"""Messages exchanged by standalone Target and Draft processes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class RequestKey:
    client_id: str
    rid: str
    generation: int


@dataclass(frozen=True, slots=True)
class OpenRequest:
    key: RequestKey
    prefix: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class GenerateRequest:
    key: RequestKey
    round_id: int
    count: int


@dataclass(frozen=True, slots=True)
class GenerateBatchRequest:
    requests: tuple[GenerateRequest, ...]


@dataclass(frozen=True, slots=True)
class PlanRequest:
    key: RequestKey
    round_id: int
    candidates: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class PlanBatchRequest:
    requests: tuple[PlanRequest, ...]


@dataclass(frozen=True, slots=True)
class OutcomeMessage:
    key: RequestKey
    round_id: int
    tokens: tuple[int, ...]
    accepted_length: int | None
    recovery_token: int | None
    finished: bool
    next_candidate_count: int | None = None
    next_plan_candidates: tuple[int, ...] | None = None


@dataclass(frozen=True, slots=True)
class OutcomeBatchMessage:
    outcomes: tuple[OutcomeMessage, ...]


@dataclass(frozen=True, slots=True)
class DiscardRequest:
    key: RequestKey


@dataclass(frozen=True, slots=True)
class SnapshotRequest:
    ticket: int


@dataclass(frozen=True, slots=True)
class ProfileRequest:
    ticket: int
    output_dir: str | None
    host_tracer_level: int | None = None
    python_tracer_level: int | None = None


@dataclass(frozen=True, slots=True)
class ShutdownRequest:
    pass


type DraftCommand = (
    OpenRequest
    | GenerateRequest
    | GenerateBatchRequest
    | PlanRequest
    | PlanBatchRequest
    | OutcomeMessage
    | OutcomeBatchMessage
    | DiscardRequest
    | SnapshotRequest
    | ProfileRequest
    | ShutdownRequest
)


@dataclass(frozen=True, slots=True)
class CandidateMessage:
    key: RequestKey
    round_id: int
    candidates: tuple[int, ...]
    complete: bool = False
    failed: bool = False


@dataclass(frozen=True, slots=True)
class BranchCandidateMessage:
    key: RequestKey
    round_id: int
    outcome_tokens: tuple[int, ...]
    candidates: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class ReadyMessage:
    mode: str
    pid: int


@dataclass(frozen=True, slots=True)
class SnapshotMessage:
    ticket: int
    values: dict[str, Any]


@dataclass(frozen=True, slots=True)
class ProfileResult:
    ticket: int
    error: str | None = None


@dataclass(frozen=True, slots=True)
class ErrorMessage:
    operation: str
    detail: str
    fatal: bool = False
    key: RequestKey | None = None
    round_id: int | None = None


@dataclass(frozen=True, slots=True)
class StoppedMessage:
    pass


type DraftEvent = (
    CandidateMessage
    | BranchCandidateMessage
    | ReadyMessage
    | SnapshotMessage
    | ProfileResult
    | ErrorMessage
    | StoppedMessage
)
