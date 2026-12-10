import hashlib
import random
import struct

import pytest

from minivllm.prefix_cache import GENESIS, PrefixCachingAllocator, block_hashes


def test_hashes_chain_and_full_blocks():
    expected = hashlib.sha256(GENESIS + struct.pack("<qq", 1, 2)).digest()
    hashes = block_hashes([1, 2, 3, 4, 5], 2)
    assert hashes[0] == expected
    assert hashes == block_hashes([1, 2, 3, 4], 2)
    assert hashes[1] != block_hashes([0, 2, 3, 4], 2)[1]
    assert all(
        a != b for a, b in zip(hashes, block_hashes([1, 2, 3, 4], 2, b"x" * 32), strict=True)
    )


@pytest.mark.parametrize(
    "tokens,size,parent",
    [
        ([1], 0, GENESIS),
        ([True], 1, GENESIS),
        ([-1], 2, GENESIS),
        ([2**63], 1, GENESIS),
        ([], True, GENESIS),
        ([], 1, b"x"),
    ],
)
def test_hash_validation(tokens, size, parent):
    with pytest.raises(ValueError):
        block_hashes(tokens, size, parent)


def test_eviction_sharing_and_first_writer():
    a = PrefixCachingAllocator(3)
    ids = a.allocate(3)
    assert ids == (0, 1, 2)
    hashes = block_hashes([1, 2, 3], 1)
    for block, digest in zip(ids, hashes, strict=True):
        a.register(block, digest)
    a.register(1, b"x" * 32)
    a.register(2, hashes[0])
    assert a.lookup((hashes[0], b"x" * 32, hashes[2])) == (0,)
    a.acquire([0])
    a.free(ids)
    assert a.refcount(0) == 1
    assert a.revive_cost([0, 1, 2]) == 2
    a.acquire([1])
    assert a.num_free == 1
    assert a.allocate(2) is None
    assert a.allocate(1) == (2,)
    assert a.lookup(hashes) == (0, 1)
    a.free([0, 1, 2])
    assert a.num_free == 3
    assert a.allocate(3) == (2, 1, 0)
    assert a.num_cached == 0


def test_validation_is_atomic():
    for bad in (0, -1, True):
        with pytest.raises(ValueError):
            PrefixCachingAllocator(bad)
    a = PrefixCachingAllocator(2)
    assert a.allocate(1) == (0,)
    for bad in (-1, True, 1.5):
        with pytest.raises(ValueError):
            a.allocate(bad)
    for ids in ([0, 0], [0, 1], [0, -1], [0, True]):
        with pytest.raises(ValueError):
            a.free(ids)
        assert a.refcount(0) == 1
    for ids in ([0, 0], [1], [-1], [True]):
        with pytest.raises(ValueError):
            a.acquire(ids)
    for block in (-1, 2, True):
        with pytest.raises(ValueError):
            a.refcount(block)
    for block, digest in ((1, GENESIS), (0, b"x"), (0, bytearray(32))):
        with pytest.raises(ValueError):
            a.register(block, digest)
    assert a.allocate(0) == ()


def test_seeded_invariants():
    rng = random.Random(42)
    a = PrefixCachingAllocator(12)
    for step in range(500):
        used = [i for i in range(a.num_blocks) if a.refcount(i)]
        cached_free = [i for i in a._digest if not a.refcount(i)]
        action = rng.randrange(4)
        if action == 0:
            a.allocate(rng.randrange(4))
        elif action == 1 and used:
            a.free(rng.sample(used, rng.randrange(1, min(3, len(used)) + 1)))
        elif action == 2 and (used or cached_free):
            a.acquire([rng.choice(used + cached_free)])
        elif used:
            a.register(rng.choice(used), step.to_bytes(32, "little"))
        assert a.num_free + a.num_used == a.num_blocks
        assert set(a._free) == {i for i in range(a.num_blocks) if a.refcount(i) == 0}
        assert {v: k for k, v in a._cached.items()} == a._digest
