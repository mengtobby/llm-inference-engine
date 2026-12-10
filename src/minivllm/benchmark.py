"""Repeatable timing helpers for forward and generation workloads."""

import platform
import statistics
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial

import torch

from minivllm.config import ModelConfig
from minivllm.generation import generate
from minivllm.model import forward
from minivllm.weights import ModelWeights


@dataclass(frozen=True)
class TimingStats:
    """Summary of measured calls in seconds."""

    median_s: float
    min_s: float
    max_s: float
    repeats: int


def _validate_runs(warmup: int, repeats: int) -> None:
    if type(warmup) is not int or warmup < 0 or type(repeats) is not int or repeats < 1:
        raise ValueError("warmup must be nonnegative and repeats must be positive integers")


def time_call(
    fn: Callable[[], object],
    warmup: int = 1,
    repeats: int = 5,
    clock: Callable[[], float] = time.perf_counter,
) -> TimingStats:
    """Discard warmups and summarize repeated wall-clock measurements."""
    _validate_runs(warmup, repeats)
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(repeats):
        start = clock()
        fn()
        times.append(clock() - start)
    return TimingStats(statistics.median(times), min(times), max(times), repeats)


def machine_info() -> dict[str, object]:
    """Describe the machine and PyTorch execution settings."""
    return {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "torch_version": str(torch.__version__),
        "threads": torch.get_num_threads(),
    }


def _ids(config: ModelConfig, count: int, device: torch.device) -> torch.Tensor:
    if type(count) is not int or count < 1:
        raise ValueError("token counts must be positive integers")
    generator = torch.Generator(device="cpu").manual_seed(0)
    return torch.randint(config.vocab_size, (count,), generator=generator).to(device)


def bench_forward(
    weights: ModelWeights,
    config: ModelConfig,
    token_counts: Sequence[int],
    warmup: int = 1,
    repeats: int = 3,
) -> list[dict[str, object]]:
    """Measure full forward passes for each sequence length."""
    rows = []
    for count in token_counts:
        ids = _ids(config, count, weights.embed.device)
        positions = torch.arange(count, device=weights.embed.device)
        stats = time_call(partial(forward, weights, config, ids, positions), warmup, repeats)
        ms = stats.median_s * 1000
        rows.append({"tokens": count, "median_ms": ms, "ms_per_token": ms / count})
    return rows


def bench_generation(
    weights: ModelWeights,
    config: ModelConfig,
    prompt_lengths: Sequence[int],
    new_tokens: int,
    warmup: int = 1,
    repeats: int = 3,
) -> list[dict[str, object]]:
    """Compare greedy generation using identical prompts and output lengths."""
    _validate_runs(warmup, repeats)
    if type(new_tokens) is not int or new_tokens < 1:
        raise ValueError("new_tokens must be a positive integer")
    rows = []
    for length in prompt_lengths:
        prompt = _ids(config, length, weights.embed.device).tolist()
        for cached in (False, True):
            run = partial(
                generate, weights, config, prompt, new_tokens, stop_ids=(), use_cache=cached
            )

            for _ in range(warmup):
                run()
            results = [run() for _ in range(repeats)]
            total = statistics.median(r.total_time_s for r in results)
            first = statistics.median(r.time_to_first_token_s for r in results)
            decode = statistics.median((r.total_time_s - r.time_to_first_token_s) for r in results)
            row = {
                "prompt_len": length,
                "mode": "cache" if cached else "no-cache",
                "ttft_ms": first * 1000,
                "ms_per_output_token": decode * 1000 / (new_tokens - 1) if new_tokens > 1 else 0.0,
                "total_ms": total * 1000,
                "tokens_per_s": new_tokens / total if total else 0.0,
                "cache_reserved_bytes": results[-1].cache_reserved_bytes,
                "cache_used_bytes": results[-1].cache_used_bytes,
            }
            if cached:
                row["speedup"] = rows[-1]["total_ms"] / row["total_ms"] if total else 0.0
            rows.append(row)
    return rows


def to_markdown(rows: Sequence[dict[str, object]]) -> str:
    """Render a sequence of records as a Markdown table."""
    if not rows:
        return ""
    keys = list(dict.fromkeys(key for row in rows for key in row))
    lines = ["| " + " | ".join(keys) + " |", "| " + " | ".join("---" for _ in keys) + " |"]
    for row in rows:
        cells = (_format_cell(key, row.get(key, "")) for key in keys)
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _format_cell(key: str, value: object) -> str:
    """Round for reading: bytes as MB, speedups to 0.1x, times and rates to 3 figures."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return str(value)
    if key.endswith("_bytes"):
        return f"{value / 1e6:.2f} MB"
    if key == "speedup" or key.endswith("_speedup"):
        return f"{value:.1f}x"
    if isinstance(value, int):
        return str(value)
    return f"{value:.3g}" if abs(value) < 100 else f"{value:.0f}"
