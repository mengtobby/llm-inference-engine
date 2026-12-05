"""Where a decode step's time goes: shared work vs the per-request attention loop.

Compares forward_batch with B single-token decode requests (each with 80 tokens of history)
against one plain forward over B tokens, which does the same shared work (weights read once)
without per-request attention over a cache. The difference is the per-request cost.
Writes benchmarks/results/phase3_step_breakdown.json.
"""

import argparse
import json
import statistics
import time
from collections.abc import Callable
from dataclasses import replace
from functools import partial
from pathlib import Path

import torch

from minivllm.batch_model import SequenceChunk, forward_batch
from minivllm.benchmark import machine_info
from minivllm.config import load_config
from minivllm.generate import find_model_dir
from minivllm.kv_cache import allocate_kv_cache
from minivllm.model import forward
from minivllm.weights import load_weights

HISTORY = 80


def _median_ms(fn: Callable[[], object], repeats: int) -> float:
    fn()  # warm-up, discarded (D-016)
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        times.append((time.perf_counter() - start) * 1000)
    return statistics.median(times)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=7)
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
    device = weights.embed.device
    rows = []
    for batch in (1, 4, 8, 16):
        ids = torch.full((batch,), 5, device=device)
        positions = torch.arange(batch, device=device)
        plain = _median_ms(partial(forward, weights, config, ids, positions), args.repeats)
        caches = [
            replace(allocate_kv_cache(config, HISTORY + 1, device=device), length=HISTORY)
            for _ in range(batch)
        ]
        chunks = [SequenceChunk((5,), cache, True) for cache in caches]
        run_step = partial(forward_batch, weights, config, chunks)
        step = _median_ms(run_step, args.repeats)
        rows.append(
            {
                "batch": batch,
                "shared_work_ms": plain,
                "decode_step_ms": step,
                "per_request_attention_ms": step - plain,
                "tokens_per_s": batch / step * 1000,
            }
        )
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    result = {"machine": machine_info(), "history_tokens": HISTORY, "rows": rows}
    (out / "phase3_step_breakdown.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(rows, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
