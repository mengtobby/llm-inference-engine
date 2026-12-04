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
