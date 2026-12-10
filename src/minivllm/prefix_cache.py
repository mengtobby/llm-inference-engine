"""Hash complete prefixes and share their blocks without tensor dependencies."""

import hashlib
import struct
from collections import OrderedDict
from collections.abc import Sequence

GENESIS = bytes(32)


def block_hashes(
    token_ids: Sequence[int], block_size: int, parent: bytes = GENESIS
) -> tuple[bytes, ...]:
    """Chain hashes because each block's K/V depends on its entire preceding prefix.

    Chaining costs only O(block) per block. SHA-256 avoids Python's randomized,
    64-bit hash: a collision could produce wrong output and leak another user's K/V.
    """
    if type(block_size) is not int or block_size < 1:
        raise ValueError("block_size must be a positive integer")
    if not isinstance(parent, bytes) or len(parent) != 32:
        raise ValueError("parent must be 32 bytes")
    if any(type(token) is not int or not 0 <= token < 2**63 for token in token_ids):
        raise ValueError("token ids must be non-negative signed 64-bit integers")
    result = []
    for start in range(0, len(token_ids) - block_size + 1, block_size):
        payload = b"".join(
            struct.pack("<q", token) for token in token_ids[start : start + block_size]
        )
        parent = hashlib.sha256(parent + payload).digest()
        result.append(parent)
    return tuple(result)


class PrefixCachingAllocator:
    """Remember free cached blocks until allocation lazily evicts them.

    The free queue is LRU-like: recently released blocks go to the back, while
    tail blocks of a released request go first because they are less shareable.
    """

    def __init__(self, num_blocks: int) -> None:
        if type(num_blocks) is not int or num_blocks < 1:
            raise ValueError("num_blocks must be a positive integer")
        self._num_blocks = num_blocks
        self._refcount = [0] * num_blocks
        self._free: OrderedDict[int, None] = OrderedDict.fromkeys(range(num_blocks))
        self._cached: dict[bytes, int] = {}
        self._digest: dict[int, bytes] = {}

    @property
    def num_blocks(self) -> int:
        return self._num_blocks

    @property
    def num_free(self) -> int:
        return len(self._free)

    @property
    def num_used(self) -> int:
        return self.num_blocks - self.num_free

    @property
    def num_cached(self) -> int:
        return len(self._cached)

    def _check_ids(self, block_ids: Sequence[int]) -> tuple[int, ...]:
        ids = tuple(block_ids)
        if any(type(b) is not int or not 0 <= b < self.num_blocks for b in ids):
            raise ValueError("block ids must be integers in range")
        if len(set(ids)) != len(ids):
            raise ValueError("block ids must be distinct")
        return ids

    def allocate(self, count: int) -> tuple[int, ...] | None:
        """Evict from the front only when free memory is actually needed."""
        if type(count) is not int or count < 0:
            raise ValueError("count must be a non-negative integer")
        if count > self.num_free:
            return None
        blocks = []
        for _ in range(count):
            block, _ = self._free.popitem(last=False)
            digest = self._digest.pop(block, None)
            if digest is not None:
                del self._cached[digest]
            self._refcount[block] = 1
            blocks.append(block)
        return tuple(blocks)

    def free(self, block_ids: Sequence[int]) -> None:
        """Release all references atomically and queue newly free tails first."""
        ids = self._check_ids(block_ids)
        if any(self._refcount[b] == 0 for b in ids):
            raise ValueError("blocks must be in use")
        for block in ids:
            self._refcount[block] -= 1
        for block in reversed(ids):
            if self._refcount[block] == 0:
                self._free[block] = None

    def lookup(self, digests: Sequence[bytes]) -> tuple[int, ...]:
        """Stop at the first miss because later blocks depend on that prefix."""
        blocks = []
        for digest in digests:
            if digest not in self._cached:
                break
            blocks.append(self._cached[digest])
        return tuple(blocks)

    def revive_cost(self, block_ids: Sequence[int]) -> int:
        """Count free blocks that acquiring these references would reserve."""
        ids = self._check_ids(block_ids)
        return sum(self._refcount[block] == 0 for block in ids)

    def acquire(self, block_ids: Sequence[int]) -> None:
        """Share live blocks or revive remembered blocks from the free queue."""
        ids = self._check_ids(block_ids)
        if any(self._refcount[b] == 0 and b not in self._digest for b in ids):
            raise ValueError("free blocks must be cached before acquisition")
        for block in ids:
            if self._refcount[block] == 0:
                del self._free[block]
            self._refcount[block] += 1

    def register(self, block_id: int, digest: bytes) -> None:
        """Keep the first completed copy of a digest for future requests."""
        self._check_ids((block_id,))
        if self._refcount[block_id] == 0:
            raise ValueError("block must be in use")
        if not isinstance(digest, bytes) or len(digest) != 32:
            raise ValueError("digest must be 32 bytes")
        if digest not in self._cached and block_id not in self._digest:
            self._cached[digest] = block_id
            self._digest[block_id] = digest

    def refcount(self, block_id: int) -> int:
        """Return the number of holders of a block."""
        self._check_ids((block_id,))
        return self._refcount[block_id]
