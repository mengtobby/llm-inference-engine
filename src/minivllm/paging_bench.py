"""Measure paged cache occupancy and decode-step gather overhead."""

import random
import statistics
import time
from collections.abc import Collection, Sequence
from dataclasses import replace

from minivllm.batch_model import SequenceChunk, forward_batch
from minivllm.block_manager import blocks_needed
from minivllm.config import ModelConfig
from minivllm.engine import LLMEngine, drain
from minivllm.kv_cache import allocate_kv_cache
from minivllm.loadgen import percentile
from minivllm.paged_cache import allocate_paged_cache
from minivllm.paged_model import PagedChunk, forward_paged
from minivllm.scheduler import SchedulerConfig
from minivllm.weights import ModelWeights


def _warmup(weights: ModelWeights, config: ModelConfig) -> None:
    engine = LLMEngine(weights, config, SchedulerConfig(2, 2, 32))
    for i in range(2):
        engine.add_request([0], 2, request_id=str(i))
    drain(engine)


def _allocation_run(
    weights: ModelWeights,
    config: ModelConfig,
    prompts: Sequence[Sequence[int]],
    max_new_tokens: int,
    stop_ids: Collection[int],
    label: str,
    limits: SchedulerConfig,
) -> tuple[dict[str, object], dict[str, list[int]]]:
    """Run one workload to completion, sampling occupancy after every step."""
    engine = LLMEngine(weights, config, limits, stop_ids)
    outputs = {str(i): [] for i in range(len(prompts))}
    for i, prompt in enumerate(prompts):
        engine.add_request(prompt, max_new_tokens, request_id=str(i))
    running, reserved, used, ratios, latencies = [], [], [], [], []
    start = time.perf_counter()
    while engine.has_unfinished():
        results = engine.step()
        now = time.perf_counter()
        for result in results:
            outputs[result.request_id].extend(result.new_token_ids)
            if result.finished:
                latencies.append(now - start)
        stats = engine.stats()
        running.append(stats.num_running)
        reserved.append(stats.reserved_cache_tokens)
        used.append(stats.used_cache_tokens)
        if stats.reserved_cache_tokens:
            ratios.append(stats.used_cache_tokens / stats.reserved_cache_tokens)
    elapsed = time.perf_counter() - start
    stats = engine.stats()
    tokens = sum(map(len, outputs.values()))
    row = {
        "label": label,
        "allocation": limits.allocation,
        "block_size": limits.block_size,
        "max_cache_tokens": limits.max_cache_tokens,
        "total_s": elapsed,
        "output_tokens": tokens,
        "output_tokens_per_s": tokens / elapsed,
        "steps": stats.steps,
        "mean_running": statistics.mean(running),
        "mean_reserved_tokens": statistics.mean(reserved),
        "mean_used_tokens": statistics.mean(used),
        "mean_wasted_tokens": statistics.mean(r - u for r, u in zip(reserved, used, strict=True)),
        "mean_cache_use": statistics.mean(ratios) if ratios else 0.0,
        "num_preemptions": stats.num_preemptions,
        "recomputed_tokens": stats.recomputed_tokens,
        "mean_latency_s": statistics.mean(latencies),
        "p90_latency_s": percentile(latencies, 0.9),
    }
    return row, outputs


def bench_allocation(
    weights: ModelWeights,
    config: ModelConfig,
    prompts: Sequence[Sequence[int]],
    max_new_tokens: int,
    stop_ids: Collection[int],
    configs: Sequence[tuple[str, SchedulerConfig]],
) -> list[dict[str, object]]:
    """Compare allocations on the same simultaneous request workload."""
    if not prompts or not configs or type(max_new_tokens) is not int or max_new_tokens < 1:
        raise ValueError("prompts and configs must be nonempty and max_new_tokens positive")
    _warmup(weights, config)
    rows = []
    baseline = None
    for label, limits in configs:
        row, outputs = _allocation_run(
            weights, config, prompts, max_new_tokens, stop_ids, label, limits
        )
        if baseline is None:
            baseline = outputs
        row["same_outputs"] = outputs == baseline
        rows.append(row)
    return rows


def _median_ms(fn, repeats: int) -> float:
    fn()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        times.append((time.perf_counter() - start) * 1000)
    return statistics.median(times)


def bench_gather(
    weights: ModelWeights,
    config: ModelConfig,
    batch_sizes: Sequence[int],
    history: int,
    block_size: int,
    repeats: int,
) -> list[dict[str, object]]:
    """Compare decode passes with contiguous and shuffled paged histories."""
    if (
        not batch_sizes
        or any(type(b) is not int or b < 1 for b in batch_sizes)
        or type(history) is not int
        or history < 0
        or history >= config.max_position_embeddings
        or type(block_size) is not int
        or block_size < 1
        or type(repeats) is not int
        or repeats < 1
    ):
        raise ValueError("batch sizes, block size and repeats must be positive; history must fit")
    rows = []
    dtype, device = weights.embed.dtype, weights.embed.device
    for batch in batch_sizes:
        chunks = [
            SequenceChunk(
                (0,),
                replace(allocate_kv_cache(config, history + 1, dtype, device), length=history),
                True,
            )
            for _ in range(batch)
        ]
        per_request = blocks_needed(history + 1, block_size)
        pool = allocate_paged_cache(config, batch * per_request, block_size, dtype, device)
        blocks = list(range(batch * per_request))
        random.Random(0).shuffle(blocks)
        paged = [
            PagedChunk((0,), history, tuple(blocks[i * per_request : (i + 1) * per_request]), True)
            for i in range(batch)
        ]
        contiguous_ms = _median_ms(
            lambda chunks=chunks: forward_batch(weights, config, chunks), repeats
        )
        paged_ms = _median_ms(
            lambda pool=pool, paged=paged: forward_paged(weights, config, pool, paged), repeats
        )
        rows.append(
            {
                "batch": batch,
                "history": history,
                "block_size": block_size,
                "contiguous_ms": contiguous_ms,
                "paged_ms": paged_ms,
                "overhead_pct": (paged_ms - contiguous_ms) / contiguous_ms * 100,
            }
        )
    return rows
