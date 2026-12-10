import pytest
import torch
from hf_oracle import make_tiny_hf_checkpoint

from minivllm.config import load_config
from minivllm.prefix_bench import bench_prefix_caching
from minivllm.scheduler import SchedulerConfig
from minivllm.weights import load_weights


@pytest.fixture
def model(tmp_path):
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    make_tiny_hf_checkpoint(tmp_path, 4)
    config = load_config(tmp_path)
    yield load_weights(tmp_path, config), config
    torch.set_num_threads(threads)


def test_prefix_workloads(model):
    weights, config = model
    prompts = [list(range(24)) + [30 + i] for i in range(4)]
    limits = SchedulerConfig(2, 128, 256, block_size=4)
    for interval in (0, 2):
        rows = bench_prefix_caching(weights, config, prompts, 4, (), limits, interval)
        again = bench_prefix_caching(weights, config, prompts, 4, (), limits, interval)
        off, on = rows
        assert [row["caching"] for row in rows] == [False, True]
        assert all(row["same_outputs"] for row in rows)
        assert off["hit_tokens"] == 0 and on["hit_tokens"] > 0
        assert on["computed_tokens"] < off["computed_tokens"]
        assert [(r["computed_tokens"], r["steps"]) for r in rows] == [
            (r["computed_tokens"], r["steps"]) for r in again
        ]
        assert all(r["wall_s"] > 0 and r["tokens_per_s"] > 0 for r in rows)


def test_validation(model):
    weights, config = model
    limits = SchedulerConfig(2, 32, 64, block_size=4)
    for prompts, count, interval in [
        ([], 1, 0),
        ([[1]], 0, 0),
        ([[1]], 1, -1),
        ([[1]], 1, 1.5),
        ([[1]], True, 0),
    ]:
        with pytest.raises(ValueError):
            bench_prefix_caching(weights, config, prompts, count, (), limits, interval)
