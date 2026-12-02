"""Cached prefill and decode parity on local randomized checkpoints."""

from dataclasses import replace

import pytest
import torch
from hf_oracle import make_tiny_hf_checkpoint

from minivllm.config import load_config
from minivllm.kv_cache import allocate_kv_cache
from minivllm.model import forward, forward_with_cache
from minivllm.weights import load_weights


@pytest.fixture(params=[(4, 4, True), (6, 2, False)])
def model(tmp_path, request):
    heads, kv_heads, tied = request.param
    path = make_tiny_hf_checkpoint(
        tmp_path,
        42,
        num_attention_heads=heads,
        num_key_value_heads=kv_heads,
        tie_word_embeddings=tied,
        hidden_size=72 if heads == 6 else 64,
    )
    config = load_config(path)
    return load_weights(path, config), config


def test_prefill_and_selection(model):
    weights, config = model
    ids = torch.tensor([3, 17, 20, 5, 4, 19, 6, 7, 8])
    positions = torch.arange(len(ids))
    cache = allocate_kv_cache(config, 16)
    expected = forward(weights, config, ids, positions)
    actual, updated = forward_with_cache(weights, config, ids, positions, cache)
    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-5)
    assert cache.length == 0 and updated.length == len(ids)
    selected, _ = forward_with_cache(weights, config, ids, positions, cache, torch.tensor([8]))
    torch.testing.assert_close(selected, expected[-1:], rtol=0, atol=1e-5)


def test_decode_and_chunks(model):
    weights, config = model
    ids = torch.tensor([3, 17, 20, 5, 4, 19, 6, 7, 8])
    for chunks in ([5, 1, 1, 1, 1], [5, 3, 1]):
        cache = allocate_kv_cache(config, 16)
        start = 0
        for size in chunks:
            end = start + size
            actual, cache = forward_with_cache(
                weights, config, ids[start:end], torch.arange(start, end), cache
            )
            expected = forward(weights, config, ids[:end], torch.arange(end))
            torch.testing.assert_close(actual, expected[start:end], rtol=0, atol=1e-5)
            start = end


def test_validation(model):
    weights, config = model
    cache = allocate_kv_cache(config, 2)
    ids = torch.tensor([1, 2])
    with pytest.raises(ValueError, match="positions"):
        forward_with_cache(weights, config, ids, torch.tensor([1, 2]), cache)
    with pytest.raises(ValueError, match="full"):
        forward_with_cache(weights, config, torch.tensor([1, 2, 3]), torch.arange(3), cache)
    bad_cache = replace(cache, keys=cache.keys[:, :, :0])
    with pytest.raises(ValueError, match="cache"):
        forward_with_cache(weights, config, ids, torch.arange(2), bad_cache)
    for selection in (
        torch.tensor([]),
        torch.tensor([], dtype=torch.long),
        torch.tensor([-1]),
        torch.tensor([2]),
        torch.tensor([[0]]),
    ):
        with pytest.raises(ValueError, match="logit_positions"):
            forward_with_cache(weights, config, ids, torch.arange(2), cache, selection)
