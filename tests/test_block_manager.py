import random

import pytest

from minivllm.block_manager import BlockAllocator, blocks_needed


@pytest.mark.parametrize(("tokens", "expected"), [(0, 0), (1, 1), (15, 1), (16, 1), (17, 2)])
def test_blocks_needed(tokens, expected):
    assert blocks_needed(tokens, 16) == expected


@pytest.mark.parametrize(("tokens", "size"), [(-1, 1), (True, 1), (1, 0), (1, False)])
def test_invalid_blocks_needed(tokens, size):
    with pytest.raises(ValueError):
        blocks_needed(tokens, size)


def test_fifo_and_atomic_failures():
    allocator = BlockAllocator(5)
    assert allocator.allocate(3) == (0, 1, 2)
    assert allocator.allocate(3) is None
    assert allocator.num_free == 2
    allocator.free((2, 0))
    for bad in [(1, 1), (1, 5), (1, -1), (1, True), (0,)]:
        with pytest.raises(ValueError):
            allocator.free(bad)
        assert allocator.num_free == 4
    assert allocator.allocate(4) == (3, 4, 2, 0)
    assert allocator.allocate(0) == ()
    for bad in (-1, True):
        with pytest.raises(ValueError):
            allocator.allocate(bad)
    with pytest.raises(ValueError):
        BlockAllocator(False)


def test_seeded_accounting():
    rng = random.Random(42)
    allocator = BlockAllocator(20)
    held = []
    for _ in range(300):
        if held and rng.randrange(2):
            block = held.pop(rng.randrange(len(held)))
            allocator.free([block])
        else:
            result = allocator.allocate(rng.randrange(4))
            if result is not None:
                held.extend(result)
        assert allocator.num_used == len(held)
        assert allocator.num_used + allocator.num_free == allocator.num_blocks
