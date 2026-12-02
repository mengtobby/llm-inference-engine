import pytest
import torch
from hf_oracle import hf_generate_greedy
from prompts import ALL_PROMPTS

from minivllm.generation import stream_generate
from minivllm.kv_cache import allocate_kv_cache
from minivllm.model import forward, forward_with_cache

pytestmark = pytest.mark.model


@pytest.mark.parametrize("name", ALL_PROMPTS)
def test_cached_greedy(name, tokenizer, qwen_weights, qwen_config, hf_qwen, stop_ids):
    ids = tokenizer.encode(ALL_PROMPTS[name])
    assert list(
        stream_generate(qwen_weights, qwen_config, ids, 50, stop_ids=stop_ids)
    ) == hf_generate_greedy(hf_qwen, ids, 50, stop_ids)


@pytest.mark.parametrize("name", ALL_PROMPTS)
def test_cached_logits(name, tokenizer, qwen_weights, qwen_config):
    tokens = tokenizer.encode(ALL_PROMPTS[name])
    device = qwen_weights.embed.device
    cache = allocate_kv_cache(qwen_config, len(tokens) + 8, qwen_weights.embed.dtype, device)
    new = tokens[:]
    for _ in range(8):
        ids = torch.tensor(new, device=device)
        positions = torch.arange(cache.length, cache.length + len(new), device=device)
        logits, cache = forward_with_cache(
            qwen_weights,
            qwen_config,
            ids,
            positions,
            cache,
            torch.tensor([len(new) - 1], device=device),
        )
        full = torch.tensor(tokens, device=device)
        expected = forward(
            qwen_weights, qwen_config, full, torch.arange(len(tokens), device=device)
        )[-1]
        assert (logits[0] - expected).abs().max().item() <= 1e-3
        assert logits[0].argmax() == expected.argmax()
        new = [int(logits[0].argmax())]
        tokens.extend(new)
