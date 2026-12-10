"""Producer-owned reference counts for SSD's shared immutable KV pages."""

from collections import Counter

import numpy as np


class DraftKV:
    def __init__(self, pool, allocator):
        self.pool = pool
        self.allocator = allocator
        self.references = Counter()

    def initialize(self, node):
        if node.req_pool_idx is not None:
            return True
        if self.pool.alloc([node]) is None:
            return False
        source = node.source
        while source is not None and (source.failed or source.req_pool_idx is None):
            source = source.source
        if source is not None:
            prefix = node.stream.committed
            common = 0
            # Recompute the last input to recover its logits. Shared complete
            # pages are read-only; a partial tail is replayed into private KV.
            for old, new in zip(source.processed, prefix[:-1]):
                if old != new:
                    break
                common += 1
            size = self.allocator.page_size
            keep = common // size * size
            slots = self.pool.req_to_token[source.req_pool_idx, :keep]
            self.pool.write((node.req_pool_idx, slice(0, keep)), slots)
            self.references.update(int(slot) // size for slot in slots[::size])
            node.processed = source.processed[:keep]
        node.source = None
        return True

    def allocate(self, nodes, tokens):
        starts = np.array([len(node.processed) for node in nodes], dtype=np.int32)
        widths = np.array([len(ids) for ids in tokens], dtype=np.int32)
        size = self.allocator.page_size
        count = int(widths.sum())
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
        for node, start, ids in zip(nodes, starts, tokens, strict=True):
            owned = slots[offset : offset + len(ids)]
            self.pool.write((node.req_pool_idx, slice(start, start + len(ids))), owned)
            for index, slot in enumerate(owned, start=int(start)):
                if index % size == 0:
                    self.references[int(slot) // size] += 1
            node.processed.extend(ids)
            offset += len(ids)
        return slots

    def free(self, node):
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
