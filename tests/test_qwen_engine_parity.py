import pytest
import torch
from prompts import ALL_PROMPTS

from minivllm.block_manager import blocks_needed
from minivllm.engine import LLMEngine, drain
from minivllm.generation import generate
from minivllm.paged_cache import allocate_paged_cache
from minivllm.paged_model import PagedChunk, forward_paged
from minivllm.scheduler import SchedulerConfig

pytestmark = pytest.mark.model


@pytest.fixture(scope="module")
def expectations(tokenizer, qwen_weights, qwen_config, stop_ids):
    prompts = {name: tokenizer.encode(prompt) for name, prompt in ALL_PROMPTS.items()}
    expected = {
        name: generate(qwen_weights, qwen_config, ids, 24, stop_ids=stop_ids).token_ids
        for name, ids in prompts.items()
    }
    return prompts, expected


def test_batched_qwen_parity(expectations, qwen_weights, qwen_config, stop_ids):
    prompts, expected = expectations
    engine = LLMEngine(qwen_weights, qwen_config, stop_ids=stop_ids, attention="batched")
    for name, ids in prompts.items():
        engine.add_request(ids, 24, request_id=name)
    assert drain(engine) == expected


def test_triton_qwen_decode_step(expectations, qwen_weights, qwen_config):
    """One real-model decode step, all 24 layers, through the Triton kernel vs the loop.

    The interpreter needs ~20 s per kernel call at Qwen's size, so full generation with Triton
    is tested on the tiny model; here two real prompts check the kernel at real shapes.
    """
    prompts, _ = expectations
    ids = list(prompts.values())[:2]
    tables, start = [], 0
    for prompt in ids:
        count = blocks_needed(len(prompt) + 1, 16)
        tables.append(tuple(range(start, start + count))[::-1])
        start += count
    pool = allocate_paged_cache(qwen_config, start, 16)
    prefill = [PagedChunk(tuple(p), 0, t, True) for p, t in zip(ids, tables, strict=True)]
    nxt = forward_paged(qwen_weights, qwen_config, pool, prefill).argmax(-1).tolist()
    step = [
        PagedChunk((token,), len(p), t, True) for token, p, t in zip(nxt, ids, tables, strict=True)
    ]
    expected = forward_paged(qwen_weights, qwen_config, pool, step, attention="loop")
    actual = forward_paged(qwen_weights, qwen_config, pool, step, attention="triton")
    torch.testing.assert_close(actual, expected, atol=1e-3, rtol=1e-4)
    assert actual.argmax(-1).tolist() == expected.argmax(-1).tolist()


def test_preempted_qwen_parity(expectations, qwen_weights, qwen_config, stop_ids):
    prompts, expected = expectations
    blocks = blocks_needed(max(map(len, prompts.values())) + 23, 16) + 4
    engine = LLMEngine(
        qwen_weights, qwen_config, SchedulerConfig(max_cache_tokens=blocks * 16), stop_ids
    )
    for name, ids in prompts.items():
        engine.add_request(ids, 24, request_id=name)
    assert drain(engine) == expected
    assert engine.stats().num_preemptions > 0


def test_shared_system_prefix_qwen(tokenizer, qwen_weights, qwen_config, stop_ids):
    from minivllm.tokenizer import format_chat

    system = (
        "You are a helpful assistant. Answer each question carefully and clearly. "
        "Explain your reasoning in simple terms and give useful examples when appropriate. "
        "Keep your responses accurate and concise, and consider the context of the request. "
        "If details are uncertain, acknowledge that uncertainty and avoid inventing facts. "
        "Use plain language and organize your answer so it is easy to follow."
    )
    prompts = {
        name: tokenizer.encode(format_chat([("system", system), ("user", prompt)]))
        for name, prompt in ALL_PROMPTS.items()
    }
    engine = LLMEngine(
        qwen_weights, qwen_config, SchedulerConfig(enable_prefix_caching=True), stop_ids
    )
    expected = {
        name: generate(qwen_weights, qwen_config, ids, 24, stop_ids=stop_ids).token_ids
        for name, ids in prompts.items()
    }
    names = list(prompts)
    for wave in (names[:2], names[2:]):
        for name in wave:
            engine.add_request(prompts[name], 24, request_id=name)
        assert drain(engine) == {name: expected[name] for name in wave}
    assert engine.stats().prefix_hit_tokens > 0
