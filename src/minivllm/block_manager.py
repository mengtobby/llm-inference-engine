"""Allocate interchangeable blocks without depending on tensor libraries."""

from collections import deque
from collections.abc import Iterable


def blocks_needed(num_tokens: int, block_size: int) -> int:
    """Count blocks needed to hold the given number of tokens."""
    if type(num_tokens) is not int or num_tokens < 0:
        raise ValueError("num_tokens must be a non-negative integer")
    if type(block_size) is not int or block_size < 1:
        raise ValueError("block_size must be a positive integer")
    return (num_tokens + block_size - 1) // block_size


class BlockAllocator:
    """Use a free list: block tables let any free block serve any request.

    Shared blocks and reference counts arrive in Phase 6.
    """

    def __init__(self, num_blocks: int) -> None:
        if type(num_blocks) is not int or num_blocks < 1:
            raise ValueError("num_blocks must be a positive integer")
        self._num_blocks = num_blocks
        self._free = deque(range(num_blocks))
        self._allocated: set[int] = set()

    @property
    def num_blocks(self) -> int:
        """Return the pool capacity in blocks."""
        return self._num_blocks

    @property
    def num_free(self) -> int:
        """Return the number of available blocks."""
        return len(self._free)

    @property
    def num_used(self) -> int:
        """Return the number of allocated blocks."""
        return len(self._allocated)

    def allocate(self, count: int) -> tuple[int, ...] | None:
        """Take blocks in FIFO order, or leave the pool unchanged if full."""
        if type(count) is not int or count < 0:
            raise ValueError("count must be a non-negative integer")
        if count > self.num_free:
            return None
        result = tuple(self._free.popleft() for _ in range(count))
        self._allocated.update(result)
        return result

    def free(self, block_ids: Iterable[int]) -> None:
        """Return allocated blocks after validating the entire collection."""
        ids = tuple(block_ids)
        seen: set[int] = set()
        for block in ids:
            if type(block) is not int or block not in self._allocated or block in seen:
                raise ValueError("block ids must be distinct allocated integers")
            seen.add(block)
        self._allocated.difference_update(seen)
        self._free.extend(ids)
