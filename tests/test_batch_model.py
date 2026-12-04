from dataclasses import replace

import pytest
import torch
from hf_oracle import make_tiny_hf_checkpoint

from minivllm.batch_model import SequenceChunk, forward_batch
from minivllm.config import load_config
from minivllm.generation import generate
from minivllm.kv_cache import allocate_kv_cache
from minivllm.model import forward_with_cache
from minivllm.weights import load_weights


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    path = make_tiny_hf_checkpoint(tmp_path_factory.mktemp("batch"), seed=42)
    config = load_config(path)
    return load_weights(path, config), config


def run_single(model, tokens, cache):
    weights, config = model
    ids = torch.tensor(tokens)
    positions = torch.arange(cache.length, cache.length + len(tokens))
    return forward_with_cache(weights, config, ids, positions, cache)


def test_mixed_batch_matches_individual(model):
    weights, config = model
    caches = [allocate_kv_cache(config, 20) for _ in range(3)]
    for i, prefix in [(1, (2, 3, 4, 5, 6)), (2, (8, 9))]:
        _, caches[i] = run_single(model, prefix, caches[i])
    copies = [replace(c, keys=c.keys.clone(), values=c.values.clone()) for c in caches]
    tokens = [(1, 2, 3, 4, 5, 6, 7), (7,), (10, 11, 12)]
    expected = [run_single(model, t, c) for t, c in zip(tokens, copies, strict=True)]
    logits, updated = forward_batch(
        weights, config, [SequenceChunk(t, c, True) for t, c in zip(tokens, caches, strict=True)]
    )
    for i, (scores, cache) in enumerate(expected):
        torch.testing.assert_close(logits[i], scores[-1], atol=1e-5, rtol=0)
        assert updated[i].length == cache.length
        torch.testing.assert_close(updated[i].keys, cache.keys, atol=1e-5, rtol=0)
        torch.testing.assert_close(updated[i].values, cache.values, atol=1e-5, rtol=0)


def test_selection_and_single(model):
    weights, config = model
    tokens = [(1, 2), (3,), (4, 5, 6)]
    caches = [allocate_kv_cache(config, 10) for _ in tokens]
    expected = [run_single(model, t, allocate_kv_cache(config, 10))[0][-1] for t in tokens]
    chunks = [
        SequenceChunk(t, c, i != 1) for i, (t, c) in enumerate(zip(tokens, caches, strict=False))
    ]
    logits, _ = forward_batch(weights, config, chunks)
    torch.testing.assert_close(logits, torch.stack([expected[0], expected[2]]), atol=1e-5, rtol=0)
    empty, _ = forward_batch(
        weights, config, [SequenceChunk((1,), allocate_kv_cache(config, 2), False)]
    )
    assert empty.shape == (0, config.vocab_size)
    single, _ = forward_batch(
        weights, config, [SequenceChunk(tokens[0], allocate_kv_cache(config, 10), True)]
    )
    torch.testing.assert_close(single[0], expected[0], atol=1e-5, rtol=0)


def test_greedy_requests(model):
    weights, config = model
    prompts = [(1, 2, 3), (4, 5), (6,)]
    expected = [generate(weights, config, p, 4).token_ids for p in prompts]
    caches = [allocate_kv_cache(config, 10) for _ in prompts]
    inputs = prompts
    outputs = [[] for _ in prompts]
    for _ in range(4):
        logits, caches = forward_batch(
            weights,
            config,
            [SequenceChunk(t, c, True) for t, c in zip(inputs, caches, strict=False)],
        )
        inputs = [(int(row.argmax()),) for row in logits]
        for out, token in zip(outputs, inputs, strict=False):
            out.extend(token)
    assert [tuple(out) for out in outputs] == expected


def test_validation_before_writes(model):
    weights, config = model
    cache = allocate_kv_cache(config, 3)
    valid = SequenceChunk((1,), cache, True)
    bad_cache = replace(allocate_kv_cache(config, 3), length=3)
    invalid = [
        [],
        [valid, valid],
        [valid, SequenceChunk((), allocate_kv_cache(config, 3), True)],
        [valid, SequenceChunk((-1,), allocate_kv_cache(config, 3), True)],
        [valid, SequenceChunk((config.vocab_size,), allocate_kv_cache(config, 3), True)],
        [valid, SequenceChunk((True,), allocate_kv_cache(config, 3), True)],
        [valid, SequenceChunk((1,), bad_cache, True)],
        [valid, SequenceChunk((1,), replace(bad_cache, length=-1), True)],
        [valid, SequenceChunk((1,), allocate_kv_cache(config, 3, dtype=torch.float64), True)],
        [valid, SequenceChunk((1,), replace(allocate_kv_cache(config, 300), length=256), True)],
    ]
    for chunks in invalid:
        before = cache.keys.clone(), cache.values.clone()
        with pytest.raises(ValueError):
            forward_batch(weights, config, chunks)
        assert torch.equal(cache.keys, before[0]) and torch.equal(cache.values, before[1])
