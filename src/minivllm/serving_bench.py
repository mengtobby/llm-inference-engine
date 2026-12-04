"""Engine-only throughput, latency, and cache reservation benchmarks."""

import statistics
import time
from collections.abc import Sequence

from minivllm.engine import LLMEngine, drain
from minivllm.loadgen import make_prompts, percentile
from minivllm.scheduler import SchedulerConfig


def _engine(weights, config, batch, num_requests, prompt_len, longest, policy):
    limits = SchedulerConfig(
        batch, max(batch, prompt_len), num_requests * (prompt_len + longest - 1), policy
    )
    return LLMEngine(weights, config, limits)


def bench_batch_sizes(
    weights, config, batch_sizes: Sequence[int], num_requests: int, prompt_len: int, new_tokens: int
) -> list[dict[str, object]]:
    """Measure identical workloads at different maximum batch sizes."""
    prompts = make_prompts(num_requests, prompt_len, config.vocab_size, 0)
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
    weights,
    config,
    num_requests: int,
    prompt_len: int,
    output_lengths: Sequence[int],
    max_num_seqs: int,
) -> list[dict[str, object]]:
    """Measure completion latency and cache occupancy under both policies."""
    if not output_lengths or any(type(x) is not int or x < 1 for x in output_lengths):
        raise ValueError("output_lengths must contain positive integers")
    prompts = make_prompts(num_requests, prompt_len, config.vocab_size, 0)
    rows = []
    for policy in ("continuous", "static"):
        engine = _engine(
            weights, config, max_num_seqs, num_requests, prompt_len, max(output_lengths), policy
        )
        for i, prompt in enumerate(prompts):
            engine.add_request(prompt, output_lengths[i % len(output_lengths)], ignore_eos=True)
        start = time.perf_counter()
        latencies, cache_use = [], []
        tokens = 0
        while engine.has_unfinished():
            outputs = engine.step()
            now = time.perf_counter()
            tokens += sum(len(output.new_token_ids) for output in outputs)
            latencies.extend(now - start for output in outputs if output.finished)
            stats = engine.stats()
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
            }
        )
    return rows
