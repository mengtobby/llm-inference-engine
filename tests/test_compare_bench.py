import pytest
from hf_oracle import make_tiny_hf_checkpoint

from minivllm.compare_bench import (
    SystemRun,
    agreement,
    run_minivllm_engine,
    run_minivllm_sequential,
    summarize,
    truncate_at_stop,
    validate_workload,
)
from minivllm.config import load_config
from minivllm.generation import generate
from minivllm.scheduler import SchedulerConfig
from minivllm.weights import load_weights


def test_truncate():
    assert truncate_at_stop([1, 2, 3, 2], {2}) == (1, 2)
    assert truncate_at_stop([1, 2], {3}) == (1, 2)
    assert truncate_at_stop([], {1}) == ()


def test_runs(tmp_path):
    path = make_tiny_hf_checkpoint(tmp_path, seed=42)
    config = load_config(path)
    weights = load_weights(path, config)
    prompts = [list(range(1, n + 1)) for n in (1, 3, 5, 8, 12)]
    expected = tuple(generate(weights, config, p, 6).token_ids for p in prompts)
    sequential = run_minivllm_sequential(weights, config, prompts, 6, ())
    engine = run_minivllm_engine(weights, config, prompts, 6, (), SchedulerConfig())
    assert sequential.outputs == engine.outputs == expected
    assert list(sequential.finish_s) == sorted(sequential.finish_s)
    assert all(t <= run.wall_s for run in (sequential, engine) for t in run.finish_s)


def test_agreement():
    result = agreement([(1, 2, 3), (1, 2, 3), (4, 5)], [(1, 2, 3), (1, 2, 9), (4,)])
    assert result == {
        "requests": 3,
        "identical": 1,
        "first_divergence": [None, 2, 1],
        "matching_prefix_tokens": 6,
        "reference_tokens": 8,
    }
    with pytest.raises(ValueError, match="length"):
        agreement([(1,)], [])


def test_summary():
    runs = [
        SystemRun("ref", ((1,), (2,)), 4, (1, 3)),
        SystemRun("other", ((1,), (3,)), 2, (0.5, 1.5)),
        SystemRun("ref", ((1,), (2,)), 6, (3, 5)),
        SystemRun("other", ((1,), (3,)), 3, (1.5, 2.5)),
    ]
    ref, other = summarize(runs, "ref")
    assert ref == {
        "system": "ref",
        "passes": 2,
        "wall_s": 5,
        "generated_tokens": 2,
        "tokens_per_s": 0.4,
        "finish_mean_s": 3,
        "finish_p90_s": 3.8,
        "identical_to_reference": 2,
        "requests": 2,
        "speedup_vs_reference": 1.0,
    }
    assert other["speedup_vs_reference"] == 2
    assert other["identical_to_reference"] == 1
    with pytest.raises(ValueError, match="reference"):
        summarize(runs, "missing")
    with pytest.raises(ValueError, match="count"):
        summarize(runs + [SystemRun("ref", (), 1, ())], "ref")


def test_empty_workloads_rejected():
    for prompts, count in (([], 4), ([[1], []], 4), ([[1]], 0)):
        with pytest.raises(ValueError):
            validate_workload(prompts, count)


def test_summary_rejects_passes_with_different_outputs():
    runs = [
        SystemRun("a", ((1, 2),), 1.0, (1.0,)),
        SystemRun("a", ((1, 3),), 1.0, (1.0,)),
    ]
    with pytest.raises(ValueError, match="different outputs"):
        summarize(runs, "a")
