"""Producer-owned reference counts for standalone Draft KV pages."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Collection, Sequence
from functools import partial
from typing import Any

import jax
import numpy as np

from sgl_jax.srt.mem_cache.allocator import (
    BaseTokenToKVPoolAllocator,
    PagedTokenToKVPoolAllocator,
)
from sgl_jax.srt.speculative.standalone_draft_state import DraftNode


class DraftKV:
    def __init__(
        self,
        pool: Any,
        allocator: BaseTokenToKVPoolAllocator,
        copy_pages: Callable[[int, int], None] | None = None,
        copy_page_tokens: Callable[[int, int, int], None] | None = None,
    ) -> None:
        self.pool = pool
        self.allocator = allocator
        self.references: Counter[int] = Counter()
        self.copy_pages = copy_pages
        self.copy_page_tokens = copy_page_tokens

    @partial(jax.profiler.annotate_function, name="standalone/draft/kv/inherit_prefix")
    def initialize(self, node: DraftNode) -> bool:
        if node.req_pool_idx is not None:
            return True
        if self.pool.alloc([node]) is None:
            return False
        source = node.source
        while source is not None and (source.failed or source.req_pool_idx is None):
            source = source.source
        if source is not None:
            prefix = node.stream.committed + list(node.stream.candidates)
            # Recompute the last input to recover its logits. Shared complete
            # pages are read-only; a partial tail is replayed into private KV.
            limit = min(len(source.processed), max(0, len(prefix) - 1))
            if limit > 0 and source.processed[:limit] == prefix[:limit]:
                common = limit
            else:
                common = 0
                for old, new in zip(source.processed, prefix[:-1]):
                    if old != new:
                        break
                    common += 1
            size = self.allocator.page_size
            keep = common // size * size
            if keep > 0:
                slots = self.pool.req_to_token[source.req_pool_idx, :keep]
                self.pool.write((node.req_pool_idx, slice(0, keep)), slots)
                self.references.update(int(slot) // size for slot in slots[::size])
            # Complete pages remain shared and read-only. Copy the partial page
            # on device instead of replaying up to page_size - 1 model inputs.
            if (self.copy_pages is not None or self.copy_page_tokens is not None) and common > keep:
                if isinstance(self.allocator, PagedTokenToKVPoolAllocator):
                    page_slots = self.allocator.alloc(size)
                    if page_slots is None:
                        node.processed = source.processed[:keep]
                        self.free(node)
                        return False
                    self.pool.write(
                        (node.req_pool_idx, slice(keep, common)), page_slots[: common - keep]
                    )
                    dest_page = int(page_slots[0]) // size
                    self.references[dest_page] += 1
                    source_page = int(self.pool.req_to_token[source.req_pool_idx, keep]) // size
                    if self.copy_page_tokens is not None:
                        self.copy_page_tokens(source_page, dest_page, common - keep)
                    elif self.copy_pages is not None:
                        self.copy_pages(source_page, dest_page)
                    node.processed = source.processed[:common]
                else:
                    node.processed = source.processed[:keep]
                    tail = self.reserve([node], [common - keep])
                    if tail is None:
                        self.free(node)
                        return False
                    source_page = int(self.pool.req_to_token[source.req_pool_idx, keep]) // size
                    dest_page = int(tail[0]) // size
                    if self.copy_page_tokens is not None:
                        self.copy_page_tokens(source_page, dest_page, common - keep)
                    elif self.copy_pages is not None:
                        self.copy_pages(source_page, dest_page)
                    node.processed = source.processed[:common]
            else:
                node.processed = source.processed[:keep]
        node.source = None
        return True

    def allocate(
        self,
        nodes: Sequence[DraftNode],
        tokens: Sequence[Sequence[int]],
    ) -> np.ndarray | None:
        slots = self.reserve(nodes, [len(ids) for ids in tokens])
        if slots is not None:
            for node, ids in zip(nodes, tokens, strict=True):
                node.processed.extend(ids)
        return slots

    @partial(jax.profiler.annotate_function, name="standalone/draft/kv/reserve_slots")
    def reserve(
        self,
        nodes: Sequence[DraftNode],
        widths: Sequence[int] | np.ndarray,
    ) -> np.ndarray | None:
        """Reserve slots without claiming that their input KV has been computed."""
        starts = np.array([len(node.processed) for node in nodes], dtype=np.int32)
        widths = np.asarray(widths, dtype=np.int32)
        size = self.allocator.page_size
        count = int(widths.sum())
        if (
            isinstance(self.allocator, PagedTokenToKVPoolAllocator)
            and np.all(starts > 0)
            and np.all((starts - 1) // size == (starts + widths - 1) // size)
        ):
            # These slots already belong to private partial pages. No page
            # allocation or reference-count changes are needed.
            rows = np.asarray([node.req_pool_idx for node in nodes], dtype=np.int32)
            base_slots = self.pool.req_to_token[rows, starts - 1]
            if np.all(widths == 1):
                slots = base_slots + 1
                self.pool.write((rows, starts), slots)
                return slots
            out = np.empty(count, dtype=np.int32)
            offset = 0
            for row, start, width, base in zip(
                rows.tolist(), starts.tolist(), widths.tolist(), base_slots.tolist(), strict=True
            ):
                owned = np.arange(base + 1, base + 1 + width, dtype=np.int32)
                self.pool.write((row, slice(start, start + width)), owned)
                out[offset : offset + width] = owned
                offset += width
            return out
        if size == 1:
            slots = self.allocator.alloc(count)
        else:
            last = [
                int(self.pool.req_to_token[node.req_pool_idx, start - 1]) if start else -1
                for node, start in zip(nodes, starts, strict=True)
            ]
            slots = self.allocator.alloc_extend(
                starts.tolist(), (starts + widths).tolist(), last, count
            )
        if slots is None:
            return None
        offset = 0
        for node, start, width in zip(nodes, starts, widths, strict=True):
            owned = slots[offset : offset + width]
            self.pool.write((node.req_pool_idx, slice(start, start + width)), owned)
            for index, slot in enumerate(owned, start=int(start)):
                if index % size == 0:
                    self.references[int(slot) // size] += 1
            offset += width
        return slots

    @partial(jax.profiler.annotate_function, name="standalone/draft/kv/cancel_reservation")
    def cancel(
        self,
        nodes: Sequence[DraftNode],
        starts: Sequence[int] | np.ndarray,
        widths: Sequence[int] | np.ndarray,
    ) -> None:
        """Undo unsubmitted reservations, including new pages at a boundary."""
        size = self.allocator.page_size
        for node, start, width in zip(nodes, starts, widths, strict=True):
            slots = self.pool.req_to_token[node.req_pool_idx]
            release_from = (int(start) + size - 1) // size * size
            release = slots[release_from : start + width : size].copy()
            for slot in release:
                page = int(slot) // size
                self.references[page] -= 1
                if self.references[page] != 0:
                    raise RuntimeError("Unsubmitted draft page was shared")
                del self.references[page]
            self.allocator.free(release)
            slots[start : start + width] = 0

    @partial(jax.profiler.annotate_function, name="standalone/draft/kv/trim_suffix")
    def truncate(self, node: DraftNode, keep: int) -> None:
        """Rollback a node while preserving the complete pages in its live prefix."""
        if node.req_pool_idx is None or keep >= len(node.processed):
            return
        size = self.allocator.page_size
        slots = self.pool.req_to_token[node.req_pool_idx]
        release_from = (int(keep) + size - 1) // size * size
        release = slots[release_from : len(node.processed) : size].copy()
        freed = []
        for slot in release:
            page = int(slot) // size
            self.references[page] -= 1
            if self.references[page] == 0:
                del self.references[page]
                freed.append(int(slot))
        if freed:
            self.allocator.free(np.asarray(freed, dtype=np.int32))
        slots[keep : len(node.processed)] = 0
        del node.processed[keep:]

    @partial(jax.profiler.annotate_function, name="standalone/draft/kv/release_pages")
    def free(self, node: DraftNode) -> None:
        if node.req_pool_idx is None:
            return
        size = self.allocator.page_size
        slots = self.pool.req_to_token[node.req_pool_idx, : len(node.processed)]
        release = []
        for slot in slots[::size]:
            page = int(slot) // size
            self.references[page] -= 1
            if self.references[page] == 0:
                del self.references[page]
                release.append(int(slot))
        if release:
            self.allocator.free(np.array(release, dtype=np.int32))
        slots[:] = 0
        self.pool.free(node)
        node.processed.clear()

    @partial(jax.profiler.annotate_function, name="standalone/draft/kv/release_batch")
    def free_many(self, nodes: Collection[DraftNode]) -> None:
        """Release dead branches with one allocator merge instead of one per row.

        Reference counts still change per node, so live siblings keep shared
        pages. Only the allocator's de-duplication/free-list updates are batched.
        No allocation may occur until the enclosing free group has ended.
        """
        if not nodes:
            return
        owns_group = self.allocator.is_not_in_free_group
        if owns_group:
            self.allocator.free_group_begin()
        try:
            for node in nodes:
                self.free(node)
        finally:
            if owns_group:
                self.allocator.free_group_end()
