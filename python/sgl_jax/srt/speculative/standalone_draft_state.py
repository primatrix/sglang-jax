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
    external_candidates: bool = False
    # Prefix-only branch, waiting for the complete cohort before scheduling.
    prefetched: bool = False


@dataclass
class DraftRequest:
    active: DraftNode
    round_id: int = 0
    branches: dict[BranchKey, DraftNode] = field(default_factory=dict)
    window: tuple[int, ...] | None = None
    pending_outcome: BranchKey | None = None
    # Target may finish verification while a Draft cohort is still in flight.
    # Keep the outcome attached to that cohort until its futures are collected
    # so branch promotion cannot retire rows that the device still owns.
    deferred_outcome: (
        tuple[
            int,
            tuple[int, ...],
            int | None,
            int | None,
            bool,
            int | None,
        ]
        | None
    ) = None
    inflight_cohorts: int = 0
    # Nodes from the previous logical round whose device futures are still
    # being drained.  They must remain KV-live, but they must not be selected
    # for a new host scheduled forward or publish candidates for the new round.
    retained_nodes: set[DraftNode] = field(default_factory=set)
    branch_accept_lengths: tuple[int, ...] | None = None
    # Wall-clock set when a Target outcome leaves the active path without a
    # ready candidate, cleared once the repaired active produces one. Owned by
    # the producer thread; used only to measure outcome-to-ready latency.
    repair_started_at: float | None = None

    def plan(self, candidates: Sequence[int]) -> None:
        window = tuple(candidates)
        if self.window != window:
            self.branches.clear()
            self.window = window

    def active_ready_for_branches(self) -> bool:
        """Report whether branch expansion can run without starving repair.

        Branch nodes feed the next round; the active path feeds the current
        verify. While the active path is still short of its planned window and
        has not failed, defer branch expansion so the shared forward budget
        repairs the active candidate first. A later scheduling pass expands the
        branches once the active window is complete.
        """
        if self.window is None or self.active.failed:
            return True
        return self.active.stream.ahead >= len(self.window)

    def prepare_branches(self, capacity: int, *, defer_execution: bool = False) -> int:
        """Use top-2 for corrections and top-1 for the all-accepted bonus."""
        if self.window is None or self.active.failed:
            return 0
        created = 0
        prefix = self.active.stream.committed
        existing = {accepted: node for (accepted, _), node in self.branches.items()}
        own_candidates = tuple(self.active.stream.candidates)
        for accepted in range(len(self.window) + 1):
            if own_candidates[:accepted] != self.window[:accepted]:
                break
            if (
                self.branch_accept_lengths is not None
                and accepted not in self.branch_accept_lengths
            ):
                continue
            if accepted in existing:
                if not defer_execution:
                    existing[accepted].prefetched = False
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
                prefetched=defer_execution,
            )
            created += 1
        return created

    def commit(self, tokens: list[int], preserve_inflight: bool = False) -> str:
        """Select a matching outcome without mutating an in-flight node."""
        if not tokens:
            return "empty_commits"
        old_nodes = tuple(self.nodes())
        prefix = self.active.stream.committed + tokens
        branch = self.branches.get(self.pending_outcome)
        status = "branch_misses"
        if branch is not None and not branch.failed and branch.stream.committed == prefix:
            self.active = branch
            # An actual outcome no longer waits for the other possible branches.
            branch.prefetched = False
            status = "branch_ready_hits" if branch.stream.ahead else "branch_pending_hits"
        else:
            old = self.active
            remaining = list(old.stream.candidates)
            remaining = [] if remaining[: len(tokens)] != tokens else remaining[len(tokens) :]
            self.active = DraftNode(
                DraftStream(prefix, old.stream.capacity, deque(remaining)),
                source=old,
                external_candidates=bool(remaining) and old.external_candidates,
            )
            if remaining:
                self.active.predictions = {
                    position: ranked
                    for position, ranked in old.predictions.items()
                    if len(prefix) <= position <= len(prefix) + len(remaining)
                }
                status = "continuation_hits"
        self.branches.clear()
        if preserve_inflight:
            # The selected branch becomes the new active path immediately.
            # Every other old node may still be the producer's source for an
            # outstanding device future, so keep it alive until the cohort
            # wrapper drains those futures.
            self.retained_nodes.update(node for node in old_nodes if node is not self.active)
        self.window = None
        self.pending_outcome = None
        return status

    def nodes(self) -> list[DraftNode]:
        return [self.active, *self.branches.values()]

    def schedulable_nodes(self) -> list[DraftNode]:
        return [node for node in self.nodes() if not node.prefetched]

    def all_nodes(self) -> list[DraftNode]:
        """Return all current nodes plus rows retained for in-flight futures."""
        return [*self.nodes(), *self.retained_nodes]

    def rebase_inflight(self, node: DraftNode) -> bool:
        """Retain a completed ancestor's suffix only after exact prefix validation."""
        ancestor = self.active.source
        while ancestor is not None and ancestor is not node:
            ancestor = ancestor.source
        if ancestor is None or node.external_candidates or node.failed:
            return False
        prefix = node.stream.committed
        current = self.active.stream
        if current.committed[: len(prefix)] != prefix:
            return False
        confirmed = current.committed[len(prefix) :]
        candidates = list(node.stream.candidates)
        if candidates[: len(confirmed)] != confirmed:
            return False
        remaining = candidates[len(confirmed) :]
        if len(remaining) <= current.ahead:
            return False
        current.candidates = deque(remaining)
        self.active.external_candidates = False
        self.active.predictions = {
            position: ranked
            for position, ranked in node.predictions.items()
            if len(current.committed) <= position <= len(current.committed) + len(remaining)
        }
        return True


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
