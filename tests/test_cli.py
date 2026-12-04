import importlib.util
import json
from pathlib import Path

import pytest
import torch
from tiny_model import make_tiny_model_dir

from minivllm.generate import main, new_text


@pytest.fixture
def tiny_dir(tmp_path, monkeypatch):
    make_tiny_model_dir(tmp_path, 4)
    monkeypatch.setenv("MINIVLLM_MODEL_DIR", str(tmp_path))
    return tmp_path


def test_cli(tiny_dir, capsys):
    args = ["hello", "--raw", "--seed", "0", "--temperature", "0", "--max-new-tokens", "2"]
    assert main(args) == 0
    cached = capsys.readouterr()
    assert cached.out
    assert cached.out.endswith("\n")  # the shell prompt must not run onto the text
    assert "Prompt tokens:" in cached.err and "cache: yes" in cached.err
    assert main([*args, "--no-cache"]) == 0
    uncached = capsys.readouterr()
    assert uncached.out == cached.out
    assert "cache: no" in uncached.err
    assert main(["hello", "--max-new-tokens", "1"]) == 0


@pytest.mark.parametrize(
    "bad",
    [["--temperature", "-1"], ["--top-p", "0"], ["--top-k", "-1"], ["--max-new-tokens", "-1"]],
)
def test_cli_rejects_bad_values_before_loading(bad, capsys, monkeypatch):
    monkeypatch.setenv("MINIVLLM_MODEL_DIR", "does-not-exist")  # would fail if loading started
    with pytest.raises(SystemExit) as exc:
        main(["hello", *bad])
    assert exc.value.code == 2
    assert "usage" in capsys.readouterr().err


def test_benchmark_runner_writes_results(tiny_dir, tmp_path):
    runner = importlib.util.spec_from_file_location(
        "run_phase2", Path(__file__).resolve().parents[1] / "benchmarks" / "run_phase2.py"
    )
    module = importlib.util.module_from_spec(runner)
    runner.loader.exec_module(module)
    out = tmp_path / "results"
    threads = torch.get_num_threads()  # the runner sets a process-wide thread count
    try:
        args = ["--quick", "--repeats", "1", "--threads", "1", "--output-dir", str(out)]
        assert module.main(args) == 0
    finally:
        torch.set_num_threads(threads)
    assert json.loads((out / "phase2.json").read_text(encoding="utf-8"))["generation"]
    assert "Generation" in (out / "phase2.md").read_text(encoding="utf-8")


def test_new_text_holds_incomplete():
    class Fake:
        def decode(self, ids):
            return {1: "hello", 2: "hello\ufffd", 3: "hello🙂"}[len(ids)]

    fake = Fake()
    assert new_text(fake, [1], "") == "hello"
    assert new_text(fake, [1, 2], "hello") == ""
    assert new_text(fake, [1, 2, 3], "hello") == "🙂"
