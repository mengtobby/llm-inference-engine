import pytest
import torch

from minivllm.config import ModelConfig
from minivllm.kv_cache import allocate_kv_cache


def config(layers=2, heads=2, dim=4):
    return ModelConfig(32, 8, 16, layers, heads, heads, dim, 1e-6, 1e6, 128, True)


def test_allocation_and_bytes():
    cache = allocate_kv_cache(config(), 3, dtype=torch.float64)
    assert cache.keys.shape == cache.values.shape == (2, 3, 2, 4)
    assert cache.keys.dtype == cache.values.dtype == torch.float64
    assert torch.count_nonzero(cache.keys) == torch.count_nonzero(cache.values) == 0
    assert cache.max_len == 3 and cache.num_layers == 2
    assert cache.reserved_bytes() == 2 * 2 * 3 * 2 * 4 * 8
    assert cache.used_bytes() == 0
    assert allocate_kv_cache(config(24, 2, 64), 2).advance(1).used_bytes() == 24576
    with pytest.raises(ValueError):
        allocate_kv_cache(config(), 0)


def test_write_and_advance():
    cache = allocate_kv_cache(config(), 3)
    k, v = torch.ones(2, 2, 4), torch.full((2, 2, 4), 2.0)
    keys, values = cache.write(1, k, v)
    assert keys.data_ptr() == cache.keys[1].data_ptr()
    assert values.data_ptr() == cache.values[1].data_ptr()
    torch.testing.assert_close(keys, k)
    torch.testing.assert_close(values, v)
    next_cache = cache.advance(2)
    assert cache.length == 0 and next_cache.length == 2
    assert next_cache.keys is cache.keys and next_cache.values is cache.values
    keys, values = next_cache.write(1, k[:1] * 3, v[:1] * 3)
    torch.testing.assert_close(keys, torch.cat((k, k[:1] * 3)))
    torch.testing.assert_close(values, torch.cat((v, v[:1] * 3)))
    assert next_cache.advance(1).used_bytes() == cache.reserved_bytes()


@pytest.mark.parametrize(
    "case", ["layer", "negative_layer", "empty", "overflow", "shape", "dtype", "device"]
)
def test_invalid_write_does_not_mutate(case):
    cache = allocate_kv_cache(config(), 2).advance(1)
    k, v = torch.ones(1, 2, 4), torch.ones(1, 2, 4)
    layer = 0
    if case == "layer":
        layer = 2
    elif case == "negative_layer":
        layer = -1
    elif case == "empty":
        k, v = k[:0], v[:0]
    elif case == "overflow":
        k, v = k.expand(2, -1, -1), v.expand(2, -1, -1)
    elif case == "shape":
        v = v[:, :, :2]
    elif case == "dtype":
        v = v.double()
    else:
        v = torch.empty((1, 2, 4), device="meta")
    before_k, before_v = cache.keys.clone(), cache.values.clone()
    with pytest.raises(ValueError, match="full" if case == "overflow" else None):
        cache.write(layer, k, v)
    assert torch.equal(cache.keys, before_k) and torch.equal(cache.values, before_v)


@pytest.mark.parametrize("amount", [0, -1, 3])
def test_invalid_advance(amount):
    cache = allocate_kv_cache(config(), 2)
    with pytest.raises(ValueError):
        cache.advance(amount)
    assert cache.length == 0
