import pytest
from hf_oracle import hf_greedy, load_hf_reference, make_tiny_hf_checkpoint

from minivllm.config import load_config
from minivllm.generation import generate, stream_generate
from minivllm.model import greedy_generate
from minivllm.sampling import SamplingParams
from minivllm.weights import load_weights


@pytest.fixture
def tiny(tmp_path):
    path = make_tiny_hf_checkpoint(tmp_path, 42)
    config = load_config(path)
    return load_weights(path, config), config, load_hf_reference(path)


def test_greedy_parity(tiny):
    weights, config, hf = tiny
    prompt = [1, 2, 3]
    expected = hf_greedy(hf, prompt, 20)
    assert greedy_generate(weights, config, prompt, 20) == expected
    for cached in (True, False):
        assert list(stream_generate(weights, config, prompt, 20, use_cache=cached)) == expected


def test_sampling_and_result(tiny):
    weights, config, _ = tiny
    prompt = [1, 2, 3]
    params = SamplingParams(temperature=0.8, top_k=20, top_p=0.9)
    a = generate(weights, config, prompt, 10, params, seed=123)
    b = generate(weights, config, prompt, 10, params, seed=123, use_cache=False)
    assert (
        a.token_ids
        == b.token_ids
        == generate(weights, config, prompt, 10, params, seed=123).token_ids
    )
    assert 0 < a.time_to_first_token_s <= a.total_time_s
    assert (
        a.cache_reserved_bytes
        == 2
        * config.num_layers
        * 13
        * config.num_kv_heads
        * config.head_dim
        * weights.embed.element_size()
    )
    assert 0 < a.cache_used_bytes <= a.cache_reserved_bytes
    assert b.cache_reserved_bytes == b.cache_used_bytes == 0
    stop = a.token_ids[0]
    stopped = generate(weights, config, prompt, 10, params, stop_ids=[stop], seed=123)
    assert stopped.token_ids == (stop,) and stopped.stopped
    empty = generate(weights, config, prompt, 0)
    assert empty.token_ids == () and empty.time_to_first_token_s == 0 and not empty.stopped


@pytest.mark.parametrize(
    "prompt, count", [([], 1), ([-1], 1), ([256], 1), ([1.0], 1), ([1], -1), ([1], 1.5)]
)
def test_invalid(tiny, prompt, count):
    weights, config, _ = tiny
    with pytest.raises(ValueError):
        list(stream_generate(weights, config, prompt, count))
