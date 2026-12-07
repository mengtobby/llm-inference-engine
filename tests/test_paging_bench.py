import importlib.util
from pathlib import Path

import pytest
import torch
from tiny_model import make_tiny_model_dir

from minivllm.config import load_config
from minivllm.paging_bench import bench_allocation, bench_gather
from minivllm.scheduler import SchedulerConfig
from minivllm.weights import load_weights


@pytest.fixture
def model(tmp_path):
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    make_tiny_model_dir(tmp_path, 4)
    config = load_config(tmp_path)
    yield load_weights(tmp_path, config), config
    torch.set_num_threads(threads)


def test_allocation(model):
    weights, config = model
    prompts = [[1, 2, 3, 4]] * 4
    configs = [
        ("reserve", SchedulerConfig(4, 16, 32, block_size=4, allocation="reserve")),
        ("demand", SchedulerConfig(4, 16, 32, block_size=4)),
        ("preempt", SchedulerConfig(4, 16, 20, block_size=4)),
    ]
    rows = bench_allocation(weights, config, prompts, 4, (), configs)
    expected = {
        "label",
        "allocation",
        "block_size",
        "max_cache_tokens",
        "total_s",
        "output_tokens",
        "output_tokens_per_s",
        "steps",
        "mean_running",
        "mean_reserved_tokens",
        "mean_used_tokens",
        "mean_wasted_tokens",
        "mean_cache_use",
        "num_preemptions",
        "recomputed_tokens",
        "mean_latency_s",
        "p90_latency_s",
        "same_outputs",
    }
    assert all(expected <= row.keys() for row in rows)
    assert all(row["output_tokens"] == 16 and row["same_outputs"] for row in rows)
    assert all(row["mean_reserved_tokens"] >= row["mean_used_tokens"] for row in rows)
    assert rows[-1]["num_preemptions"] > 0


def test_invalid_and_gather(model):
    weights, config = model
    limits = [("x", SchedulerConfig())]
    for prompts, count, configs in [([], 1, limits), ([[1]], 0, limits), ([[1]], 1, [])]:
        with pytest.raises(ValueError):
            bench_allocation(weights, config, prompts, count, (), configs)
    rows = bench_gather(weights, config, (1, 2), 8, 4, 1)
    assert len(rows) == 2
    for row in rows:
        assert {
            "batch",
            "history",
            "block_size",
            "contiguous_ms",
            "paged_ms",
            "overhead_pct",
        } <= row.keys()
        assert row["contiguous_ms"] > 0 and row["paged_ms"] > 0
    with pytest.raises(ValueError):
        bench_gather(weights, config, (), 8, 4, 1)


def test_runner_import():
    path = Path(__file__).resolve().parents[1] / "benchmarks/run_phase4.py"
    spec = importlib.util.spec_from_file_location("run_phase4", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert len(module.CHAT_QUESTIONS) == 24 and callable(module.main)
