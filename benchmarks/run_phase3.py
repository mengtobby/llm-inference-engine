"""Run Phase 3 engine and streaming server benchmarks."""

import argparse
import asyncio
import json
import subprocess
import sys
import time
from pathlib import Path

import httpx
import torch

from minivllm.benchmark import machine_info, to_markdown
from minivllm.config import load_config
from minivllm.generate import find_model_dir
from minivllm.loadgen import run_load, summarize, summary_to_dict
from minivllm.serving_bench import bench_batch_sizes, bench_policies, prompt_vocab
from minivllm.weights import load_weights


def _server_rows(args, config, settings):
    command = [
        sys.executable,
        "-m",
        "minivllm.server",
        "--port",
        str(args.port),
        "--threads",
        str(args.threads),
        "--device",
        args.device,
    ]
    process = subprocess.Popen(command)
    url = f"http://127.0.0.1:{args.port}"
    try:
        deadline = time.monotonic() + 300
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError("server exited before becoming ready")
            try:
                if httpx.get(url + "/health", timeout=1).status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            time.sleep(0.2)
        else:
            raise TimeoutError("server did not become ready within 300 seconds")
        rows = []
        for concurrency in settings["concurrency"]:
            records, duration = asyncio.run(
                run_load(
                    url,
                    settings["num_requests"],
                    settings["prompt_len"],
                    settings["new_tokens"],
                    concurrency=concurrency,
                    vocab_size=prompt_vocab(config),
                )
            )
            rows.append(
                {"concurrency": concurrency, **summary_to_dict(summarize(records, duration))}
            )
        return rows
    finally:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def flatten_server_row(row: dict) -> dict:
    """Keep the readable columns for markdown: throughput plus p50/p99 latencies."""
    flat = {
        "concurrency": row["concurrency"],
        "requests": row["num_requests"],
        "errors": row["num_errors"],
        "output_tokens_per_s": row["output_tokens_per_s"],
    }
    for metric in ("ttft", "tpot", "itl", "e2e"):
        for stat in ("p50", "p99"):
            flat[f"{metric}_{stat}_ms"] = row[f"{metric}_ms"][stat]
    return flat


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument(
        "--output-dir", type=Path, default=Path(__file__).resolve().parent / "results"
    )
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--skip-server", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(argv)
    if args.threads < 1 or not 1 <= args.port <= 65535:
        parser.error("threads must be positive and port must be 1..65535")
    torch.set_num_threads(args.threads)
    settings = {
        "batch_sizes": [1, 2] if args.quick else [1, 2, 4, 8, 16],
        "num_requests": 2 if args.quick else 16,
        "prompt_len": 4 if args.quick else 64,
        "new_tokens": 3 if args.quick else 32,
        "output_lengths": [1, 3] if args.quick else [8, 16, 32, 64],
        "max_num_seqs": 2 if args.quick else 8,
        "concurrency": [1, 2] if args.quick else [1, 4, 16],
        "device": args.device,
        "threads": args.threads,
    }
    directory = find_model_dir()
    config = load_config(directory)
    weights = load_weights(directory, config, device=args.device)
    batch = bench_batch_sizes(
        weights,
        config,
        settings["batch_sizes"],
        settings["num_requests"],
        settings["prompt_len"],
        settings["new_tokens"],
    )
    policies = bench_policies(
        weights,
        config,
        settings["num_requests"],
        settings["prompt_len"],
        settings["output_lengths"],
        settings["max_num_seqs"],
    )
    server = [] if args.skip_server else _server_rows(args, config, settings)
    result = {
        "machine": machine_info(),
        "settings": settings,
        "batch_sizes": batch,
        "policies": policies,
        "server": server,
    }
    markdown = "# Phase 3 benchmark\n\n## Batch sizes\n\n" + to_markdown(batch)
    markdown += "\n\n## Policies\n\n" + to_markdown(policies)
    if server:
        markdown += "\n\n## Server\n\n" + to_markdown([flatten_server_row(r) for r in server])
    markdown += "\n"
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / "phase3.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (out / "phase3.md").write_text(markdown, encoding="utf-8")
    print(markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
