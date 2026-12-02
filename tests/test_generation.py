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
    slot_bytes = (
        2 * config.num_layers * config.num_kv_heads * config.head_dim * weights.embed.element_size()
    )
    # 3 prompt slots + 9 fed-back tokens; the 10th token is returned but never stored.
    assert a.cache_reserved_bytes == 12 * slot_bytes
    assert len(a.token_ids) == 10 and a.cache_used_bytes == a.cache_reserved_bytes
    assert b.cache_reserved_bytes == b.cache_used_bytes == 0
    stop = a.token_ids[0]
    stopped = generate(weights, config, prompt, 10, params, stop_ids=[stop], seed=123)
    assert stopped.token_ids == (stop,) and stopped.stopped
    empty = generate(weights, config, prompt, 0)
    assert empty.token_ids == () and empty.time_to_first_token_s == 0 and not empty.stopped
    assert empty.cache_reserved_bytes == empty.cache_used_bytes == 0


def test_stop_mid_sequence_both_paths(tiny):
    weights, config, _ = tiny
    prompt = [1, 2, 3]
    params = SamplingParams(temperature=1.0)
    full = generate(weights, config, prompt, 10, params, seed=7).token_ids
    stop = full[4]
    index = full.index(stop)
    for cached in (True, False):
        result = generate(weights, config, prompt, 10, params, [stop], seed=7, use_cache=cached)
        assert result.token_ids == full[: index + 1] and result.stopped
    cached_result = generate(weights, config, prompt, 10, params, [stop], seed=7)
    slot_bytes = cached_result.cache_reserved_bytes // 12
    # The cache advanced through the prompt and every token fed back before the stop.
    assert cached_result.cache_used_bytes == (3 + index) * slot_bytes


def test_rejects_requests_past_the_position_limit(tiny):
    weights, config, _ = tiny
    limit = config.max_position_embeddings
    prompt = [1] * (limit - 6)
    with pytest.raises(ValueError, match="model limit"):
        list(stream_generate(weights, config, prompt, 8))
    assert len(list(stream_generate(weights, config, prompt, 7))) == 7


@pytest.mark.parametrize(
    "prompt, count", [([], 1), ([-1], 1), ([256], 1), ([1.0], 1), ([1], -1), ([1], 1.5)]
)
def test_invalid(tiny, prompt, count):
    weights, config, _ = tiny
    with pytest.raises(ValueError):
        list(stream_generate(weights, config, prompt, count))
