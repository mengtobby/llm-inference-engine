import importlib.util
import json
from pathlib import Path

import torch
from tiny_model import make_tiny_model_dir

from minivllm.config import load_config
from minivllm.serving_bench import bench_batch_sizes, bench_policies
from minivllm.weights import load_weights


def test_benchmarks_and_runner(tmp_path, monkeypatch):
    make_tiny_model_dir(tmp_path, 4)
    monkeypatch.setenv("MINIVLLM_MODEL_DIR", str(tmp_path))
    config = load_config(tmp_path)
    weights = load_weights(tmp_path, config)
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        rows = bench_batch_sizes(weights, config, [1, 2], 2, 4, 3)
        assert all(r["output_tokens_per_s"] > 0 and r["mean_step_ms"] > 0 for r in rows)
        rows = bench_policies(weights, config, 2, 4, [1, 3], 2)
        assert {r["policy"] for r in rows} == {"continuous", "static"}
        assert all(r["output_tokens_per_s"] > 0 for r in rows)
        assert all(r["mean_reserved_tokens"] >= r["mean_used_tokens"] > 0 for r in rows)
        spec = importlib.util.spec_from_file_location(
            "run_phase3", Path(__file__).resolve().parents[1] / "benchmarks/run_phase3.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        out = tmp_path / "results"
        assert (
            module.main(["--quick", "--skip-server", "--threads", "1", "--output-dir", str(out)])
            == 0
        )
        assert json.loads((out / "phase3.json").read_text(encoding="utf-8"))["batch_sizes"]
        assert "Batch" in (out / "phase3.md").read_text(encoding="utf-8")
    finally:
        torch.set_num_threads(threads)


def test_server_rows_flatten_for_markdown():
    spec = importlib.util.spec_from_file_location(
        "run_phase3", Path(__file__).resolve().parents[1] / "benchmarks/run_phase3.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    stats = {"mean": 1.0, "p50": 2.0, "p90": 3.0, "p99": 4.0}
    row = {"concurrency": 4, "num_requests": 8, "num_errors": 0, "output_tokens_per_s": 9.5}
    row.update({f"{m}_ms": stats for m in ("ttft", "tpot", "itl", "e2e")})
    flat = module.flatten_server_row(row)
    assert flat["ttft_p50_ms"] == 2.0 and flat["e2e_p99_ms"] == 4.0
    assert not any(isinstance(value, dict) for value in flat.values())
