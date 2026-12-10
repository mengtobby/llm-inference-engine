"""Measure populated paged decode steps and complete greedy workloads."""

import random
import statistics
import time
from collections.abc import Callable, Collection, Sequence

import torch

from minivllm.block_manager import blocks_needed
from minivllm.config import ModelConfig
from minivllm.engine import LLMEngine, drain
from minivllm.paged_cache import PagedKVCache, allocate_paged_cache
from minivllm.paged_model import ATTENTION_BACKENDS, PagedChunk, forward_paged
from minivllm.scheduler import SchedulerConfig
from minivllm.weights import ModelWeights


def _validate(
    config: ModelConfig,
    batches: Sequence[int],
    history: int,
    block_size: int,
    repeats: int,
    backends: Sequence[str],
) -> None:
    if (
        not batches
        or any(type(b) is not int or b < 1 for b in batches)
        or type(history) is not int
        or not 1 <= history < config.max_position_embeddings
        or type(block_size) is not int
        or block_size < 1
        or type(repeats) is not int
        or repeats < 1
    ):
        raise ValueError("batch sizes, history, block size and repeats must be positive and fit")
    if (
        not backends
        or any(b not in ATTENTION_BACKENDS for b in backends)
        or len(set(backends)) != len(backends)
    ):
        raise ValueError("backends must be a nonempty selection of distinct attention backends")


def _state(
    weights: ModelWeights, config: ModelConfig, batch: int, history: int, block_size: int
) -> tuple[PagedKVCache, list[PagedChunk]]:
    """Populate shuffled pages with deterministic prompt tokens."""
    per = blocks_needed(history + 1, block_size)
    cache = allocate_paged_cache(
        config, batch * per, block_size, weights.embed.dtype, weights.embed.device
    )
    blocks = list(range(batch * per))
    rng = random.Random(0)
    rng.shuffle(blocks)
    tables = [tuple(blocks[i * per : (i + 1) * per]) for i in range(batch)]
    prompts = [
        PagedChunk(tuple(rng.randrange(config.vocab_size) for _ in range(history)), 0, table, False)
        for table in tables
    ]
    forward_paged(weights, config, cache, prompts, attention="loop")
    return cache, [
        PagedChunk((rng.randrange(config.vocab_size),), history, table, True) for table in tables
    ]


def _sync(weights: ModelWeights) -> None:
    if weights.embed.device.type == "cuda":
        torch.cuda.synchronize(weights.embed.device)


def _round_robin_ms(fns: Sequence[Callable[[], object]], repeats: int) -> list[list[float]]:
    """Rotate execution order to reduce drift while preserving paired measurements."""
    for fn in fns:
        fn()
    times: list[list[float]] = [[] for _ in fns]
    for repeat in range(repeats):
        for offset in range(len(fns)):
            index = (repeat + offset) % len(fns)
            start = time.perf_counter()
            fns[index]()
            times[index].append((time.perf_counter() - start) * 1000)
    return times


def bench_decode_step(
    weights: ModelWeights,
    config: ModelConfig,
    batch_sizes: Sequence[int],
    history: int,
    block_size: int,
    repeats: int,
    backends: Sequence[str] = ("loop", "batched"),
) -> list[dict[str, object]]:
    """Time decode steps and check their logits against the first backend."""
    _validate(config, batch_sizes, history, block_size, repeats, backends)
    rows = []
    for batch in batch_sizes:
        cache, chunks = _state(weights, config, batch, history, block_size)

        def run(
            backend: str, cache: PagedKVCache = cache, chunks: list[PagedChunk] = chunks
        ) -> torch.Tensor:
            result = forward_paged(weights, config, cache, chunks, attention=backend)
            _sync(weights)
            return result

        outputs = [run(b) for b in backends]
        diff = max((out - outputs[0]).abs().max().item() for out in outputs)
        if diff > 1e-4:
            raise ValueError(f"attention backend logits differ by {diff}, exceeding 1e-4")
        row: dict[str, object] = {
            "batch": batch,
            "history": history,
            "block_size": block_size,
            "max_abs_diff": diff,
        }
        times = _round_robin_ms([lambda backend=b: run(backend) for b in backends], repeats)
        for i, backend in enumerate(backends):
            row[f"{backend}_ms"] = statistics.median(times[i])
            if i:
                row[f"{backend}_speedup"] = statistics.median(
                    first / other for first, other in zip(times[0], times[i], strict=True)
                )
        rows.append(row)
    return rows


def _engine_run(
    weights: ModelWeights,
    config: ModelConfig,
    prompts: Sequence[Sequence[int]],
    max_new_tokens: int,
    stop_ids: Collection[int],
    limits: SchedulerConfig,
    backend: str,
) -> tuple[float, int, dict[str, tuple[int, ...]]]:
    engine = LLMEngine(weights, config, limits, stop_ids, attention=backend)
    for i, prompt in enumerate(prompts):
        engine.add_request(prompt, max_new_tokens, request_id=str(i))
    _sync(weights)
    start = time.perf_counter()
    outputs = drain(engine)
    _sync(weights)
    return time.perf_counter() - start, engine.stats().steps, outputs


def bench_end_to_end(
    weights: ModelWeights,
    config: ModelConfig,
    prompts: Sequence[Sequence[int]],
    max_new_tokens: int,
    stop_ids: Collection[int],
    scheduler_config: SchedulerConfig,
    backends: Sequence[str] = ("loop", "batched"),
) -> list[dict[str, object]]:
    """Average forward and reverse backend passes to reduce timing drift."""
    _validate(config, [1], 1, scheduler_config.block_size, 1, backends)
    if not prompts or type(max_new_tokens) is not int or max_new_tokens < 1:
        raise ValueError("prompts must be nonempty and max_new_tokens positive")
    runs = {b: [] for b in backends}
    for backend in (*backends, *reversed(backends)):
        runs[backend].append(
            _engine_run(
                weights, config, prompts, max_new_tokens, stop_ids, scheduler_config, backend
            )
        )
    baseline = runs[backends[0]][0][2]
    rows = []
    for backend in backends:
        first, second = runs[backend]
        wall = (first[0] + second[0]) / 2
        tokens = sum(map(len, first[2].values()))
        rows.append(
            {
                "attention": backend,
                "wall_s": wall,
                "generated_tokens": tokens,
                "steps": first[1],
                "tokens_per_s": tokens / wall,
                "same_outputs": first[2] == baseline and second[2] == baseline,
            }
        )
    return rows


def profile_decode_step(
    weights: ModelWeights,
    config: ModelConfig,
    batch: int,
    history: int,
    block_size: int,
    backend: str,
    top: int = 10,
) -> dict[str, object]:
    """Profile one warmed decode step, ranking operators by device self time."""
    _validate(config, [batch], history, block_size, 1, [backend])
    if type(top) is not int or top < 1:
        raise ValueError("top must be a positive integer")
    cache, chunks = _state(weights, config, batch, history, block_size)
    forward_paged(weights, config, cache, chunks, attention=backend)
    _sync(weights)
    cuda = weights.embed.device.type == "cuda"
    activities = [torch.profiler.ProfilerActivity.CPU]
    if cuda:
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    start = time.perf_counter()
    with torch.profiler.profile(activities=activities) as prof:
        forward_paged(weights, config, cache, chunks, attention=backend)
        _sync(weights)
    total = (time.perf_counter() - start) * 1000
    events = prof.key_averages()

    def self_time(event: object) -> float:
        if cuda:
            return (
                float(
                    getattr(
                        event, "self_device_time_total", getattr(event, "self_cuda_time_total", 0)
                    )
                )
                / 1000
            )
        return float(getattr(event, "self_cpu_time_total", 0)) / 1000

    ranked = sorted(events, key=self_time, reverse=True)
    return {
        "backend": backend,
        "batch": batch,
        "history": history,
        "total_ms": total,
        "op_calls": sum(event.count for event in events),
        "top": [
            {"name": event.key, "self_ms": self_time(event), "calls": event.count}
            for event in ranked[:top]
        ],
    }
