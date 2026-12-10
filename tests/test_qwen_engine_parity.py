import pytest
from prompts import ALL_PROMPTS

from minivllm.block_manager import blocks_needed
from minivllm.engine import LLMEngine, drain
from minivllm.generation import generate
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


@pytest.mark.parametrize("attention", ["batched", "triton"])
def test_batched_qwen_parity(expectations, qwen_weights, qwen_config, stop_ids, attention):
    prompts, expected = expectations
    engine = LLMEngine(qwen_weights, qwen_config, stop_ids=stop_ids, attention=attention)
    for name, ids in prompts.items():
        engine.add_request(ids, 24, request_id=name)
    assert drain(engine) == expected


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
