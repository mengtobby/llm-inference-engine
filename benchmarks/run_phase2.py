"""Run Phase 2 benchmarks and save their results."""

import argparse
import json
from pathlib import Path

import torch

from minivllm.benchmark import bench_forward, bench_generation, machine_info, to_markdown
from minivllm.config import load_config
from minivllm.generate import find_model_dir
from minivllm.weights import load_weights


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--output-dir", type=Path, default=Path(__file__).resolve().parent / "results"
    )
    args = parser.parse_args(argv)
    if args.threads < 1 or args.repeats < 1:
        parser.error("threads and repeats must be positive")
    torch.set_num_threads(args.threads)
    directory = find_model_dir()
    config = load_config(directory)
    weights = load_weights(directory, config, device=args.device)
    forward_rows = bench_forward(
        weights, config, [1, 4] if args.quick else [1, 4, 16, 64, 256, 512], repeats=args.repeats
    )
    generation_rows = bench_generation(
        weights,
        config,
        [4] if args.quick else [16, 128, 512],
        2 if args.quick else 32,
        repeats=args.repeats,
    )
    info = machine_info()
    markdown = (
        f"# Phase 2 benchmark\n\nMachine: {info}\n\n## Forward\n\n"
        f"{to_markdown(forward_rows)}\n\n## Generation\n\n"
        f"{to_markdown(generation_rows)}\n"
    )
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    (output / "phase2.json").write_text(
        json.dumps(
            {"machine_info": info, "forward": forward_rows, "generation": generation_rows}, indent=2
        ),
        encoding="utf-8",
    )
    (output / "phase2.md").write_text(markdown, encoding="utf-8")
    print(markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
