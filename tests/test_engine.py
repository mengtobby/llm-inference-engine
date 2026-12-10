import pytest
from hf_oracle import make_tiny_hf_checkpoint

from minivllm.config import load_config
from minivllm.engine import LLMEngine, drain
from minivllm.generation import generate
from minivllm.sampling import SamplingParams
from minivllm.scheduler import SchedulerConfig
from minivllm.weights import load_weights


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    path = make_tiny_hf_checkpoint(tmp_path_factory.mktemp("engine"), seed=42)
    config = load_config(path)
    return load_weights(path, config), config


@pytest.mark.parametrize("attention", ["loop", "batched"])
@pytest.mark.parametrize(
    "limits",
    [
        SchedulerConfig(),
        SchedulerConfig(max_num_seqs=1),
        SchedulerConfig(max_num_seqs=3, max_num_batched_tokens=8),
        SchedulerConfig(max_cache_tokens=64),
        SchedulerConfig(block_size=1, allocation="reserve", max_cache_tokens=55),
        SchedulerConfig(max_num_seqs=6, max_cache_tokens=56, block_size=4),
        SchedulerConfig(policy="static"),
    ],
)
def test_parity(model, limits, attention):
    weights, config = model
    engine = LLMEngine(weights, config, limits, attention=attention)
    cases = [
        (tuple(range(1, n + 1)), out)
        for n, out in [(40, 12), (8, 6), (16, 3), (30, 8), (3, 4), (1, 1)]
    ]
    expected = {}
    for i, (prompt, count) in enumerate(cases):
        key = engine.add_request(prompt, count, request_id=str(i))
        expected[key] = generate(weights, config, prompt, count).token_ids
    assert drain(engine) == expected
    assert engine.stats().reserved_cache_tokens == 0
    assert engine.stats().used_cache_tokens == 0
    assert engine.stats().allocated_cache_tokens == 0
    if limits.max_cache_tokens == 56:
        assert engine.stats().num_preemptions > 0
        assert engine.stats().recomputed_tokens > 0


@pytest.mark.parametrize(
    "limits",
    [SchedulerConfig(), SchedulerConfig(max_num_seqs=6, max_cache_tokens=56, block_size=4)],
)
def test_triton_parity(model, limits):
    weights, config = model
    engine = LLMEngine(weights, config, limits, attention="triton")
    cases = [(tuple(range(1, n + 1)), out) for n, out in [(40, 12), (8, 6), (16, 3), (30, 8)]]
    expected = {}
    for i, (prompt, count) in enumerate(cases):
        engine.add_request(prompt, count, request_id=str(i))
        expected[str(i)] = generate(weights, config, prompt, count).token_ids
    assert drain(engine) == expected
    if limits.max_cache_tokens == 56:
        assert engine.stats().num_preemptions > 0


def test_invalid_attention(model):
    with pytest.raises(ValueError, match="attention"):
        LLMEngine(*model, attention="bogus")


def test_sampling_arrivals_and_stats(model):
    weights, config = model
    params = SamplingParams(temperature=0.8, top_k=20, top_p=0.9)
    engine = LLMEngine(weights, config, SchedulerConfig(max_num_seqs=3, max_num_batched_tokens=8))
    first = engine.add_request([1, 2, 3], 7, params, seed=12)
    outputs = {first: tuple(o.new_token_ids[0] for o in engine.step())}
    second = engine.add_request(list(range(12)), 5, params, seed=13)
    stats = engine.stats()
    assert stats.reserved_cache_tokens >= stats.used_cache_tokens
    assert (
        stats.reserved_cache_bytes
        == stats.reserved_cache_tokens
        * 2
        * config.num_layers
        * config.num_kv_heads
        * config.head_dim
        * weights.embed.element_size()
    )
    for key, tokens in drain(engine).items():
        outputs[key] = outputs.get(key, ()) + tokens
    assert outputs[first] == generate(weights, config, [1, 2, 3], 7, params, seed=12).token_ids
    assert (
        outputs[second] == generate(weights, config, list(range(12)), 5, params, seed=13).token_ids
    )


def test_stop_abort_and_validation(model):
    weights, config = model
    token = generate(weights, config, [1], 1).token_ids[0]
    engine = LLMEngine(weights, config, SchedulerConfig(max_num_seqs=1), [token])
    engine.add_request([1], 3, request_id="stop")
    engine.add_request([1], 3, request_id="waiting")
    assert engine.abort_request("waiting").finish_reason == "abort"
    output = engine.step()[0]
    assert output.finished and output.finish_reason == "stop"
    engine.add_request([1], 3, request_id="ignore", ignore_eos=True)
    assert not engine.step()[0].finished
    assert engine.abort_request("ignore").num_output_tokens == 1
    assert engine.abort_request("ignore") is None
    for prompt, count, params in [
        ([], 1, SamplingParams()),
        ([1], 0, SamplingParams()),
        ([1], 1, None),
    ]:
        with pytest.raises(ValueError):
            engine.add_request(prompt, count, params)
    assert not engine.has_unfinished()


def test_concurrency(model):
    weights, config = model
    steps = []
    for size in (1, 4):
        engine = LLMEngine(weights, config, SchedulerConfig(max_num_seqs=size))
        for _ in range(4):
            engine.add_request([1, 2], 5)
        drain(engine)
        steps.append(engine.stats().steps)
    assert steps[1] * 2 < steps[0]


def test_seed_range_is_validated_before_queueing(model):
    weights, config = model
    engine = LLMEngine(weights, config)
    for seed in (2**64, -(2**63) - 1, 1.5, True):
        with pytest.raises(ValueError, match="seed"):
            engine.add_request([1], 2, seed=seed)
    assert not engine.has_unfinished()
    engine.add_request([1], 2, seed=2**64 - 1)
    engine.add_request([1], 2, seed=-(2**63))
    assert len(drain(engine)) == 2


def test_seeded_sampling_survives_preemption(model):
    weights, config = model
    limits = SchedulerConfig(max_num_seqs=6, max_cache_tokens=56, block_size=4)
    engine = LLMEngine(weights, config, limits)
    params = SamplingParams(temperature=0.8, top_k=20, top_p=0.9)
    cases = [(tuple(range(1, n + 1)), out) for n, out in [(40, 12), (8, 6), (16, 3), (30, 8)]]
    expected = {}
    for i, (prompt, count) in enumerate(cases):
        engine.add_request(prompt, count, params, seed=i, request_id=str(i))
        expected[str(i)] = generate(weights, config, prompt, count, params, seed=i).token_ids
    assert drain(engine) == expected
    assert engine.stats().num_preemptions > 0


def test_triton_shape_rejected_at_construction(model):
    with pytest.raises(ValueError, match="power-of-two"):
        LLMEngine(*model, SchedulerConfig(max_cache_tokens=48, block_size=12), attention="triton")


@pytest.mark.parametrize("attention", ["loop", "batched"])
@pytest.mark.parametrize("pool", [56, 256])
@pytest.mark.parametrize("sampling", [False, True])
def test_prefix_caching_two_waves(model, attention, pool, sampling):
    weights, config = model
    params = (
        SamplingParams(temperature=0.8, top_k=20) if sampling else SamplingParams(temperature=0)
    )
    prompts = [tuple(range(20)) + (i, i + 1) for i in (30, 40, 30)]
    totals = []
    for enabled in (False, True):
        limits = SchedulerConfig(
            max_num_seqs=6, max_cache_tokens=pool, block_size=4, enable_prefix_caching=enabled
        )
        engine = LLMEngine(weights, config, limits, attention=attention)
        for wave in range(2):
            for i, prompt in enumerate(prompts):
                engine.add_request(prompt, 3, params, seed=i, request_id=str(i))
            found = {}
            while engine.has_unfinished():
                for output in engine.step():
                    found.setdefault(output.request_id, []).extend(output.new_token_ids)
                    if enabled and wave == 1:
                        assert output.num_cached_tokens > 0
            for i, prompt in enumerate(prompts):
                expected = generate(weights, config, prompt, 3, params, seed=i).token_ids
                assert tuple(found[str(i)]) == expected
        totals.append(engine.stats().computed_tokens)
        if enabled:
            assert engine.stats().prefix_hit_tokens > 0
        elif pool == 256:
            assert totals[-1] == 2 * len(prompts) * (len(prompts[0]) + 2)
    assert totals[1] < totals[0]


@pytest.mark.parametrize("sampling", [False, True])
def test_prefix_caching_parity_during_preemption(model, sampling):
    weights, config = model
    limits = SchedulerConfig(
        max_num_seqs=6, max_cache_tokens=56, block_size=4, enable_prefix_caching=True
    )
    engine = LLMEngine(weights, config, limits)
    params = (
        SamplingParams(temperature=0.8, top_k=20, top_p=0.9)
        if sampling
        else SamplingParams(temperature=0)
    )
    cases = [(tuple(range(1, n + 1)), out) for n, out in [(40, 12), (8, 6), (16, 3), (30, 8)]]
    expected = {
        str(i): generate(weights, config, prompt, count, params, seed=i).token_ids
        for i, (prompt, count) in enumerate(cases)
    }
    for _ in range(2):
        for i, (prompt, count) in enumerate(cases):
            engine.add_request(prompt, count, params, seed=i, request_id=str(i))
        assert drain(engine) == expected
    assert engine.stats().num_preemptions > 0
    assert engine.stats().recomputed_tokens > 0
    assert engine.stats().prefix_hit_tokens > 0
