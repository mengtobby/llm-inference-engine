from dataclasses import replace

import pytest
import torch
from hf_oracle import make_tiny_hf_checkpoint

from minivllm.batch_model import SequenceChunk, forward_batch
from minivllm.config import load_config
from minivllm.kv_cache import allocate_kv_cache
from minivllm.paged_cache import PagedKVCache, allocate_paged_cache
from minivllm.paged_model import PagedChunk, forward_paged
from minivllm.weights import load_weights


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    path = make_tiny_hf_checkpoint(tmp_path_factory.mktemp("paged"), seed=42)
    config = load_config(path)
    return load_weights(path, config), config


def test_mixed_steps_and_cache(model):
    weights, config = model
    pool = allocate_paged_cache(config, 12, 4)
    tables = [(8, 2, 10), (5, 0, 11), (7, 3, 9)]
    caches = [allocate_kv_cache(config, 12) for _ in tables]
    steps = [
        [(0, (1, 2, 3), False), (1, (20, 21), True)],
        [(0, (4, 5, 6), True), (1, (22,), True)],
        [(0, (7,), True), (1, (23,), False), (2, (30, 31, 32), True)],
        [(0, (8,), True), (2, (33,), True)],
    ]
    for step in steps:
        reference, updated = forward_batch(
            weights, config, [SequenceChunk(tokens, caches[i], needs) for i, tokens, needs in step]
        )
        actual = forward_paged(
            weights,
            config,
            pool,
            [PagedChunk(tokens, caches[i].length, tables[i], needs) for i, tokens, needs in step],
        )
        torch.testing.assert_close(actual, reference, atol=1e-5, rtol=0)
        for (i, _, _), cache in zip(step, updated, strict=True):
            caches[i] = cache
    for table, cache in zip(tables, caches, strict=True):
        slots = pool.slots(table, 0, cache.length)
        for layer in range(config.num_layers):
            keys, values = pool.gather(layer, slots)
            torch.testing.assert_close(keys, cache.keys[layer, : cache.length], atol=1e-6, rtol=0)
            torch.testing.assert_close(
                values, cache.values[layer, : cache.length], atol=1e-6, rtol=0
            )


def test_layout_and_empty_logits(model):
    weights, config = model
    pool = allocate_paged_cache(config, 8, 4)
    a = forward_paged(weights, config, pool, [PagedChunk((1, 2, 3, 4, 5), 0, (6, 1), True)])
    b = forward_paged(weights, config, pool, [PagedChunk((1, 2, 3, 4, 5), 0, (3, 7), True)])
    torch.testing.assert_close(a, b, atol=1e-5, rtol=0)
    empty = forward_paged(weights, config, pool, [PagedChunk((1,), 0, (0,), False)])
    assert empty.shape == (0, config.vocab_size) and empty.dtype == torch.float32


def test_validation_before_writes(model):
    weights, config = model
    pool = allocate_paged_cache(config, 4, 4)
    valid = PagedChunk((1,), 0, (0,), True)
    bad = [
        [],
        [replace(valid, token_ids=())],
        [replace(valid, token_ids=(-1,))],
        [replace(valid, token_ids=(True,))],
        [replace(valid, start=-1)],
        [replace(valid, start=4)],
        [replace(valid, block_table=(4,))],
        [replace(valid, block_table=(0, 0))],
        [valid, valid],
        [replace(valid, start=config.max_position_embeddings)],
        [replace(valid, block_table=(True,))],
    ]
    for chunks in bad:
        before = pool.keys.clone(), pool.values.clone()
        with pytest.raises(ValueError):
            forward_paged(weights, config, pool, chunks)
        assert torch.equal(pool.keys, before[0]) and torch.equal(pool.values, before[1])
    for bad_pool in [
        allocate_paged_cache(config, 4, 4, dtype=torch.float64),
        PagedKVCache(pool.keys[..., :-1], pool.values[..., :-1]),
    ]:
        before = bad_pool.keys.clone(), bad_pool.values.clone()
        with pytest.raises(ValueError):
            forward_paged(weights, config, bad_pool, [valid])
        assert torch.equal(bad_pool.keys, before[0]) and torch.equal(bad_pool.values, before[1])


@pytest.mark.parametrize("backend", ["batched", "triton"])
@pytest.mark.parametrize("block_size", [1, 4, 16])
@pytest.mark.parametrize("kind", ["mixed", "decode", "prompt"])
def test_attention_backend_parity(model, backend, block_size, kind):
    weights, config = model
    pool = allocate_paged_cache(config, 32, block_size)
    pool.keys.zero_()
    pool.values.zero_()
    tables = [tuple(i + j for j in (5, 0, 3, 1, 4, 2)) for i in (18, 0, 12, 6)]
    histories = [2, 3, 4, 2]
    forward_paged(
        weights,
        config,
        pool,
        [
            PagedChunk(tuple(range(1, n + 1)), 0, table, True)
            for n, table in zip(histories, tables, strict=True)
        ],
    )
    lengths = {"mixed": (1, 2, 1, 3), "decode": (1, 1, 1, 1), "prompt": (2, 2, 2, 2)}[kind]
    chunks = [
        PagedChunk(tuple(range(10, 10 + length)), start, table, True)
        for length, start, table in zip(lengths, histories, tables, strict=True)
    ]
    other = allocate_paged_cache(config, 32, block_size)
    other.keys.copy_(pool.keys)
    other.values.copy_(pool.values)
    expected = forward_paged(weights, config, pool, chunks, attention="loop")
    actual = forward_paged(weights, config, other, chunks, attention=backend)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=0)
    torch.testing.assert_close(other.keys, pool.keys, atol=1e-5, rtol=0)
    torch.testing.assert_close(other.values, pool.values, atol=1e-5, rtol=0)


def test_invalid_attention(model):
    weights, config = model
    pool = allocate_paged_cache(config, 4, 4)
    with pytest.raises(ValueError, match="attention"):
        forward_paged(weights, config, pool, [PagedChunk((1,), 0, (0,), True)], attention="bad")


def test_triton_shape_rejected_before_write(model):
    weights, config = model
    pool = allocate_paged_cache(config, 4, 12)
    before = pool.keys.clone(), pool.values.clone()
    with pytest.raises(ValueError, match="power-of-two"):
        forward_paged(weights, config, pool, [PagedChunk((1,), 0, (0,), True)], "triton")
    assert torch.equal(pool.keys, before[0]) and torch.equal(pool.values, before[1])


def test_shared_read_only_prefix(model):
    weights, config = model
    pool = allocate_paged_cache(config, 5, 4)
    forward_paged(weights, config, pool, [PagedChunk((1, 2, 3, 4), 0, (0,), False)])
    pool.keys[:, 3].copy_(pool.keys[:, 0])
    pool.values[:, 3].copy_(pool.values[:, 0])
    shared = forward_paged(
        weights,
        config,
        pool,
        [PagedChunk((5,), 4, (0, 1), True), PagedChunk((6,), 4, (0, 2), True)],
    )
    copied = forward_paged(
        weights,
        config,
        pool,
        [PagedChunk((5,), 4, (0, 1), True), PagedChunk((6,), 4, (3, 4), True)],
    )
    torch.testing.assert_close(shared, copied)
    with pytest.raises(ValueError, match="chunks must not share written blocks"):
        forward_paged(
            weights,
            config,
            pool,
            [PagedChunk((5,), 4, (0, 1), True), PagedChunk((6,), 4, (0, 1), True)],
        )
