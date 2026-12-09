"""Host state for one greedy, linear external draft stream."""

from collections import deque
from dataclasses import dataclass, field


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


def verify_greedy(candidates, predictions) -> tuple[list[int], int]:
    """Return the target-confirmed span and the number supplied by the draft."""
    for index, (candidate, prediction) in enumerate(zip(candidates, predictions, strict=True)):
        if candidate != prediction:
            return [*candidates[:index], int(prediction)], index
    return list(candidates), len(candidates)


def first_released_slot(keep: int, page_size: int) -> int:
    """Keep the partial page containing the end of the live prefix."""
    return (keep + page_size - 1) // page_size * page_size
