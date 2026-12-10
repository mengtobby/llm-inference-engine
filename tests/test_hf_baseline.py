import json
import sys
from pathlib import Path

from hf_oracle import make_tiny_hf_checkpoint

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from hf_baseline import greedy_kwargs, load_hf_model, run_hf_sequential, run_hf_static_batch

from minivllm.compare_bench import run_minivllm_sequential
from minivllm.config import load_config
from minivllm.weights import load_weights


def test_greedy_settings():
    assert greedy_kwargs({9, 2}, 0) == {
        "do_sample": False,
        "temperature": None,
        "top_p": None,
        "top_k": None,
        "repetition_penalty": 1.0,
        "eos_token_id": [2, 9],
        "pad_token_id": 0,
    }


def test_hf_baselines_match_minivllm(tmp_path):
    path = make_tiny_hf_checkpoint(tmp_path, seed=42)
    # Mimic Qwen's shipped defaults (sampling + repetition penalty); greedy_kwargs must beat them.
    (path / "generation_config.json").write_text(
        json.dumps(
            {
                "do_sample": True,
                "temperature": 0.7,
                "top_p": 0.8,
                "top_k": 20,
                "repetition_penalty": 1.1,
            }
        ),
        encoding="utf-8",
    )
    config = load_config(path)
    weights = load_weights(path, config)
    model = load_hf_model(path)
    prompts = [list(range(1, n + 1)) for n in (1, 3, 5)]
    first = run_hf_sequential(model, prompts, 6, (), 0)
    stops = {first.outputs[0][0]}
    sequential = run_hf_sequential(model, prompts, 6, stops, 0)
    batch = run_hf_static_batch(model, prompts, 6, stops, 0)
    reference = run_minivllm_sequential(weights, config, prompts, 6, stops)
    assert sequential.outputs == batch.outputs == reference.outputs
    assert list(sequential.finish_s) == sorted(sequential.finish_s)
    assert all(0 <= t <= sequential.wall_s for t in sequential.finish_s)
    assert batch.finish_s == (batch.wall_s,) * len(prompts)
