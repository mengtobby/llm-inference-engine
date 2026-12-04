import pytest
from prompts import ALL_PROMPTS

from minivllm.engine import LLMEngine, drain
from minivllm.generation import generate

pytestmark = pytest.mark.model


def test_batched_qwen_parity(tokenizer, qwen_weights, qwen_config, stop_ids):
    engine = LLMEngine(qwen_weights, qwen_config, stop_ids=stop_ids)
    expected = {}
    for name, prompt in ALL_PROMPTS.items():
        ids = tokenizer.encode(prompt)
        engine.add_request(ids, 24, request_id=name)
        expected[name] = generate(qwen_weights, qwen_config, ids, 24, stop_ids=stop_ids).token_ids
    assert drain(engine) == expected
