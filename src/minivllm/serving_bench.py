"""Engine-only throughput, latency, and cache reservation benchmarks."""

import statistics
import time
from collections.abc import Sequence

from minivllm.block_manager import blocks_needed
from minivllm.config import ModelConfig
from minivllm.engine import LLMEngine, drain
from minivllm.loadgen import ORDINARY_VOCAB_SIZE, make_prompts, percentile
from minivllm.scheduler import SchedulerConfig
from minivllm.weights import ModelWeights

# Same per-step token budget as the server default, so engine and server numbers are comparable.
TOKEN_BUDGET = SchedulerConfig().max_num_batched_tokens


def prompt_vocab(config: ModelConfig) -> int:
    """Random prompts use ordinary tokens only."""
    return min(config.vocab_size, ORDINARY_VOCAB_SIZE)


def _engine(
    weights: ModelWeights,
    config: ModelConfig,
    batch: int,
    num_requests: int,
    prompt_len: int,
    longest: int,
    policy: str,
) -> LLMEngine:
    """An engine whose cache limit fits every request at once, so only `batch` limits it."""
    block_size = SchedulerConfig().block_size
    slots = num_requests * blocks_needed(prompt_len + longest - 1, block_size) * block_size
    limits = SchedulerConfig(batch, max(batch, TOKEN_BUDGET), slots, policy)
    return LLMEngine(weights, config, limits)


def _warmup(weights: ModelWeights, config: ModelConfig) -> None:
    """Run one small batch first so one-time start-up costs never land in a measurement (D-016)."""
    engine = _engine(weights, config, 2, 2, 4, 2, "continuous")
    for prompt in make_prompts(2, 4, prompt_vocab(config), 1):
        engine.add_request(prompt, 2, ignore_eos=True)
    drain(engine)


def bench_batch_sizes(
    weights: ModelWeights,
    config: ModelConfig,
    batch_sizes: Sequence[int],
    num_requests: int,
    prompt_len: int,
    new_tokens: int,
) -> list[dict[str, object]]:
    """Measure identical workloads at different maximum batch sizes."""
    prompts = make_prompts(num_requests, prompt_len, prompt_vocab(config), 0)
    _warmup(weights, config)
    rows = []
    baseline = 0.0
    for batch in batch_sizes:
        engine = _engine(weights, config, batch, num_requests, prompt_len, new_tokens, "continuous")
        for prompt in prompts:
            engine.add_request(prompt, new_tokens, ignore_eos=True)
        start = time.perf_counter()
        result = drain(engine)
        elapsed = time.perf_counter() - start
        tokens = sum(map(len, result.values()))
        if not rows:
            baseline = elapsed
        rows.append(
            {
                "max_num_seqs": batch,
                "total_s": elapsed,
                "output_tokens_per_s": tokens / elapsed,
                "mean_step_ms": elapsed * 1000 / engine.stats().steps,
                "speedup": baseline / elapsed,
            }
        )
    return rows


def bench_policies(
    weights: ModelWeights,
    config: ModelConfig,
    num_requests: int,
    prompt_len: int,
    output_lengths: Sequence[int],
    max_num_seqs: int,
) -> list[dict[str, object]]:
    """Measure completion latency and cache occupancy under both policies."""
    if not output_lengths or any(type(x) is not int or x < 1 for x in output_lengths):
        raise ValueError("output_lengths must contain positive integers")
    prompts = make_prompts(num_requests, prompt_len, prompt_vocab(config), 0)
    _warmup(weights, config)
    rows = []
    for policy in ("continuous", "static"):
        engine = _engine(
            weights, config, max_num_seqs, num_requests, prompt_len, max(output_lengths), policy
        )
        for i, prompt in enumerate(prompts):
            engine.add_request(prompt, output_lengths[i % len(output_lengths)], ignore_eos=True)
        start = time.perf_counter()
        latencies, cache_use, reserved, used = [], [], [], []
        tokens = 0
        while engine.has_unfinished():
            outputs = engine.step()
            now = time.perf_counter()
            tokens += sum(len(output.new_token_ids) for output in outputs)
            latencies.extend(now - start for output in outputs if output.finished)
            stats = engine.stats()
            reserved.append(stats.reserved_cache_tokens)
            used.append(stats.used_cache_tokens)
            cache_use.append(
                stats.used_cache_tokens / stats.reserved_cache_tokens
                if stats.reserved_cache_tokens
                else 0.0
            )
        elapsed = time.perf_counter() - start
        rows.append(
            {
                "policy": policy,
                "total_s": elapsed,
                "output_tokens_per_s": tokens / elapsed,
                "mean_latency_s": statistics.mean(latencies),
                "p90_latency_s": percentile(latencies, 0.9),
                "mean_cache_use": statistics.mean(cache_use),
                "mean_reserved_tokens": statistics.mean(reserved),
                "mean_used_tokens": statistics.mean(used),
            }
        )
    return rows
