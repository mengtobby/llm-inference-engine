import pytest
import torch

from minivllm.config import ModelConfig
from minivllm.paged_cache import allocate_paged_cache


def config():
    return ModelConfig(32, 8, 16, 2, 2, 2, 4, 1e-6, 1e6, 128, True)


def test_slots_and_allocation():
    cache = allocate_paged_cache(config(), 8, 4)
    assert cache.keys.shape == cache.values.shape == (2, 8, 4, 2, 4)
    assert cache.bytes_per_token() == 128
    assert cache.reserved_bytes() == 32 * 128
    assert cache.slots((5, 2, 7), 0, 10).tolist() == [20, 21, 22, 23, 8, 9, 10, 11, 28, 29]
    assert cache.slots((5, 2, 7), 3, 6).tolist() == [23, 8, 9]
    for table, start, end in [
        ((1, 1), 0, 1),
        ((8,), 0, 1),
        ((True,), 0, 1),
        ((0,), -1, 1),
        ((0,), 1, 1),
        ((0,), 0, 5),
    ]:
        with pytest.raises(ValueError):
            cache.slots(table, start, end)
    for blocks, size in [(0, 4), (1, 0), (True, 4), (1, False)]:
        with pytest.raises(ValueError):
            allocate_paged_cache(config(), blocks, size)


def test_write_gather_and_validation():
    cache = allocate_paged_cache(config(), 3, 4)
    slots = torch.tensor([9, 1, 6], dtype=torch.int64)
    generator = torch.Generator().manual_seed(12)
    k = torch.randn(3, 2, 4, generator=generator)
    v = torch.randn(3, 2, 4, generator=generator)
    cache.write(1, slots, k, v)
    actual_k, actual_v = cache.gather(1, slots)
    assert torch.equal(actual_k, k) and torch.equal(actual_v, v)
    assert torch.count_nonzero(cache.keys[0]) == 0
    assert torch.count_nonzero(cache.values[0]) == 0
    assert torch.count_nonzero(cache.keys[1].view(-1, 2, 4)[0]) == 0
    before_k, before_v = cache.keys.clone(), cache.values.clone()
    for layer, indices, key, value in [
        (2, slots, k, v),
        (0, torch.tensor([1, 1, 2]), k, v),
        (0, torch.tensor([1, 2, 12]), k, v),
        (0, slots.int(), k, v),
        (0, slots, k, v.double()),
        (0, slots, k, v[:1]),
    ]:
        with pytest.raises(ValueError):
            cache.write(layer, indices, key, value)
        assert torch.equal(cache.keys, before_k) and torch.equal(cache.values, before_v)
    with pytest.raises(ValueError):
        cache.gather(0, torch.tensor([1, 1]))
