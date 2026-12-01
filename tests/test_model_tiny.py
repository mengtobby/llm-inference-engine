"""End-to-end parity with randomized local Qwen2 checkpoints."""

import pytest
import torch
from hf_oracle import hf_greedy, hf_layer_outputs, load_hf_reference, make_tiny_hf_checkpoint

from minivllm.config import load_config
from minivllm.model import decoder_layer, embed, forward, greedy_generate
from minivllm.weights import load_weights


@pytest.fixture(params=[(4, 2, True), (6, 2, False), (4, 4, True)])
def models(tmp_path, request):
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
    return load_weights(path, config), config, load_hf_reference(path)


def test_parity(models):
    weights, config, hf = models
    ids = torch.tensor([3, 17, 20, 5, 4, 19])
    positions = torch.arange(len(ids))
    expected_layers, expected_logits = hf_layer_outputs(hf, ids)
    x = embed(weights, ids)
    for layer, expected in zip(weights.layers, expected_layers, strict=True):
        x = decoder_layer(layer, config, weights.rope, x, positions)
        torch.testing.assert_close(x, expected, rtol=0, atol=1e-5)
    logits = forward(weights, config, ids, positions)
    torch.testing.assert_close(logits, expected_logits, rtol=0, atol=1e-5)
    assert torch.equal(logits.argmax(-1), expected_logits.argmax(-1))
    assert greedy_generate(weights, config, ids.tolist(), 20) == hf_greedy(hf, ids.tolist(), 20)


def test_explicit_positions(models):
    weights, config, hf = models
    ids = torch.tensor([3, 17, 20, 5])
    positions = torch.arange(len(ids)) + 7
    _, expected = hf_layer_outputs(hf, ids, positions)
    actual = forward(weights, config, ids, positions)
    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-5)
    irregular = torch.tensor([7, 8, 10, 13])
    assert not torch.allclose(actual, forward(weights, config, ids, irregular))


def test_validation_and_stop(models):
    weights, config, hf = models
    ids = torch.tensor([1, 2])
    for bad_ids, positions in [
        (ids.float(), ids),
        (ids.unsqueeze(0), ids),
        (torch.tensor([], dtype=torch.long), torch.tensor([], dtype=torch.long)),
        (torch.tensor([-1]), torch.tensor([0])),
        (torch.tensor([config.vocab_size]), torch.tensor([0])),
        (ids, torch.tensor([0])),
        (ids, ids.float()),
    ]:
        with pytest.raises(ValueError):
            forward(weights, config, bad_ids, positions)
    with pytest.raises(ValueError):
        greedy_generate(weights, config, [], 1)
    with pytest.raises(ValueError):
        greedy_generate(weights, config, [1], -1)
    first = hf_greedy(hf, [1, 2], 1)[0]
    assert greedy_generate(weights, config, [1, 2], 20, {first}) == [first]
    assert greedy_generate(weights, config, [1, 2], 0) == []
