import pytest
import torch
from tiny_model import make_tiny_model_dir

from minivllm.config import load_config
from minivllm.decode_bench import (
    _round_robin_ms,
    bench_decode_step,
    bench_end_to_end,
    profile_decode_step,
)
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


def test_decode(model):
    weights, config = model
    row = bench_decode_step(weights, config, [1, 4], 8, 4, 2)[1]
    assert {
        "batch",
        "history",
        "block_size",
        "loop_ms",
        "batched_ms",
        "batched_speedup",
        "max_abs_diff",
    } <= row.keys()
    assert row["batched_speedup"] > 0 and row["max_abs_diff"] < 1e-4
    single = bench_decode_step(weights, config, [1], 1, 4, 2, ("batched",))[0]
    assert "batched_ms" in single and "batched_speedup" not in single
    for args in [
        ([], 8, 4, 2, ("loop",)),
        ([1], 0, 4, 2, ("loop",)),
        ([1], 8, 0, 2, ("loop",)),
        ([1], 8, 4, 0, ("loop",)),
        ([1], 8, 4, 1, ("bad",)),
        ([1], config.max_position_embeddings, 4, 1, ("loop",)),
    ]:
        with pytest.raises(ValueError):
            bench_decode_step(weights, config, *args)


def test_end_to_end(model):
    weights, config = model
    rows = bench_end_to_end(
        weights, config, [[1, 2, 3]] * 4, 4, (), SchedulerConfig(4, 16, 32, block_size=4)
    )
    assert all(row["same_outputs"] and row["generated_tokens"] == 16 for row in rows)
    assert all(row["wall_s"] > 0 and row["tokens_per_s"] > 0 for row in rows)


def test_profile(model):
    weights, config = model
    loop = profile_decode_step(weights, config, 4, 8, 4, "loop", 5)
    batched = profile_decode_step(weights, config, 4, 8, 4, "batched", 5)
    for row in (loop, batched):
        assert row["total_ms"] > 0 and row["op_calls"] > 0 and len(row["top"]) <= 5
        assert [op["self_ms"] for op in row["top"]] == sorted(
            (op["self_ms"] for op in row["top"]), reverse=True
        )
    assert batched["op_calls"] < loop["op_calls"]


def test_round_robin_order():
    calls = []
    fns = [lambda i=i: calls.append(i) for i in range(3)]
    times = _round_robin_ms(fns, 3)
    assert calls == [0, 1, 2, 0, 1, 2, 1, 2, 0, 2, 0, 1]
    assert all(len(row) == 3 for row in times)
