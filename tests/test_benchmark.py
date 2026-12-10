import pytest
from hf_oracle import make_tiny_hf_checkpoint

from minivllm.benchmark import bench_forward, bench_generation, time_call, to_markdown
from minivllm.config import load_config
from minivllm.weights import load_weights


def test_time_call():
    times = iter([0, 3, 4, 5, 6, 8])
    calls = []
    stats = time_call(lambda: calls.append(1), warmup=2, repeats=3, clock=lambda: next(times))
    assert len(calls) == 5
    assert (stats.median_s, stats.min_s, stats.max_s, stats.repeats) == (2, 1, 3, 3)
    with pytest.raises(ValueError):
        time_call(lambda: None, repeats=0)


def test_benchmarks(tmp_path):
    make_tiny_hf_checkpoint(tmp_path, 5)
    config = load_config(tmp_path)
    weights = load_weights(tmp_path, config)
    forward = bench_forward(weights, config, [2], warmup=0, repeats=1)
    assert forward[0]["tokens"] == 2
    rows = bench_generation(weights, config, [2], 2, warmup=0, repeats=1)
    assert len(rows) == 2
    assert rows[1]["speedup"] > 0
    assert rows[1]["cache_reserved_bytes"] >= rows[1]["cache_used_bytes"] > 0
    assert "prompt_len" in to_markdown(rows)


def test_markdown_rounds_for_reading():
    rows = [{"mode": "cache", "total_ms": 3611.6393, "ms": 62.858441, "used_bytes": 13344768}]
    rows.append({"mode": "x", "speedup": 14.92463, "tokens": 512, "batched_speedup": 2.04})
    table = to_markdown(rows)
    assert "| cache | 3612 | 62.9 | 13.34 MB |" in table
    assert "14.9x" in table and "| 512 |" in table and "2.0x" in table
    assert to_markdown([]) == ""
