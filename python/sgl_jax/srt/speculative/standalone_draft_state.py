"""Draft-side request state for serial and SSD standalone modes."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field

BranchKey = tuple[int, int]


@dataclass
class DraftStream:
    committed: list[int]
    capacity: int
    candidates: deque[int] = field(default_factory=deque)
    generation: int = 0

    def commit(self, tokens: list[int]) -> None:
        """Keep the queued suffix while it agrees with target output."""
        for token in tokens:
            if not self.candidates or self.candidates.popleft() != token:
                self.candidates.clear()
                self.generation += 1
                break
        self.committed.extend(tokens)

    def publish(self, generation: int, position: int, token: int) -> bool:
        if generation != self.generation or position != len(self.committed) + len(self.candidates):
            return False
        if len(self.candidates) >= self.capacity:
            raise RuntimeError("Draft producer exceeded its capacity")
        self.candidates.append(token)
        return True

    @property
    def ahead(self) -> int:
        return len(self.candidates)


@dataclass(eq=False)
class DraftNode:
    """KV is owned and mutated exclusively by the producer thread."""

    stream: DraftStream
    source: DraftNode | None = None
    req_pool_idx: int | None = None
    processed: list[int] = field(default_factory=list)
    predictions: dict[int, tuple[int, ...]] = field(default_factory=dict)
    failed: bool = False


@dataclass
class DraftRequest:
    active: DraftNode
    round_id: int = 0
    branches: dict[BranchKey, DraftNode] = field(default_factory=dict)
    window: tuple[int, ...] | None = None
    pending_outcome: BranchKey | None = None

    def plan(self, candidates: Sequence[int]) -> None:
        window = tuple(candidates)
        if self.window != window:
            self.branches.clear()
            self.window = window

    def prepare_branches(self, capacity: int) -> int:
        """Use top-2 for corrections and top-1 for the all-accepted bonus."""
        if self.window is None or self.active.failed:
            return 0
        created = 0
        prefix = self.active.stream.committed
        existing = {key[0] for key in self.branches}
        for accepted in range(len(self.window) + 1):
            if accepted in existing:
                continue
            ranked = self.active.predictions.get(len(prefix) + accepted, ())
            excluded = self.window[accepted] if accepted < len(self.window) else None
            bonus = next((token for token in ranked if token != excluded), None)
            if bonus is None:
                continue
            key = (accepted, bonus)
            self.branches[key] = DraftNode(
                DraftStream([*prefix, *self.window[:accepted], bonus], capacity),
                source=self.active,
            )
            created += 1
        return created

    def commit(self, tokens: list[int]) -> str:
        """Select a matching outcome without mutating an in-flight node."""
        if not tokens:
            return "empty_commits"
        prefix = self.active.stream.committed + tokens
        branch = self.branches.get(self.pending_outcome)
        status = "branch_misses"
        if branch is not None and not branch.failed and branch.stream.committed == prefix:
            self.active = branch
            status = "branch_ready_hits" if branch.stream.ahead else "branch_pending_hits"
        else:
            self.active = DraftNode(
                DraftStream(prefix, self.active.stream.capacity), source=self.active
            )
        self.branches.clear()
        self.window = None
        self.pending_outcome = None
        return status

    def nodes(self) -> list[DraftNode]:
        return [self.active, *self.branches.values()]


def verify_greedy(candidates: Sequence[int], predictions: Sequence[int]) -> tuple[list[int], int]:
    """Verify a window, including a target bonus when provided."""
    if len(predictions) not in (len(candidates), len(candidates) + 1):
        raise ValueError("Verification requires one prediction per candidate and optional bonus")
    for index, candidate in enumerate(candidates):
        if candidate != predictions[index]:
            return [*candidates[:index], int(predictions[index])], index
    tokens = list(candidates)
    if len(predictions) > len(candidates):
        tokens.append(int(predictions[-1]))
    return tokens, len(candidates)


def ngram_proposals(history: list[int], count: int) -> list[int]:
    """Copy a continuation from the latest matching confirmed suffix."""
    for width in range(min(4, len(history) - 1), 0, -1):
        suffix = history[-width:]
        for end in range(len(history) - 1, width - 1, -1):
            if history[end - width : end] == suffix:
                return history[end : min(end + count, len(history))]
    return []


def first_released_slot(keep: int, page_size: int) -> int:
    """Keep the partial page containing the end of the live prefix."""
    return (keep + page_size - 1) // page_size * page_size
