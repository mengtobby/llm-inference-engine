"""Compare prefix caching under reproducible step-based request arrivals."""

import statistics
import time
from collections.abc import Collection, Sequence
from dataclasses import replace

from minivllm.config import ModelConfig
from minivllm.engine import LLMEngine
from minivllm.loadgen import percentile
from minivllm.scheduler import SchedulerConfig
from minivllm.weights import ModelWeights


def _run(
    weights: ModelWeights,
    config: ModelConfig,
    prompts: Sequence[Sequence[int]],
    count: int,
    stop_ids: Collection[int],
    limits: SchedulerConfig,
    interval: int,
) -> tuple[float, list[float], tuple[int, int, int, int, dict[str, list[int]]]]:
    """Serve the workload once, adding request i before step i * interval (0: all at once).

    Arrivals are counted in engine steps, not seconds, so the schedule (and therefore every
    count) is identical across runs even though wall time drifts.
    """
    engine = LLMEngine(weights, config, limits, stop_ids)
    outputs = {str(i): [] for i in range(len(prompts))}
    added, first = {}, {}
    next_request = step = 0
    start = time.perf_counter()
    while next_request < len(prompts) or engine.has_unfinished():
        while next_request < len(prompts) and (interval == 0 or next_request * interval == step):
            request_id = str(next_request)
            added[request_id] = time.perf_counter()
            engine.add_request(prompts[next_request], count, request_id=request_id)
            next_request += 1
        if engine.has_unfinished():
            results = engine.step()
            now = time.perf_counter()
            for result in results:
                if result.new_token_ids and result.request_id not in first:
                    first[result.request_id] = (now - added[result.request_id]) * 1000
                outputs[result.request_id].extend(result.new_token_ids)
        step += 1
    wall = time.perf_counter() - start
    stats = engine.stats()
    deterministic = (
        stats.computed_tokens,
        stats.prefix_hit_tokens,
        stats.prefix_query_tokens,
        stats.steps,
        outputs,
    )
    return wall, list(first.values()), deterministic


def bench_prefix_caching(
    weights: ModelWeights,
    config: ModelConfig,
    prompts: Sequence[Sequence[int]],
    max_new_tokens: int,
    stop_ids: Collection[int],
    scheduler_config: SchedulerConfig,
    arrival_interval: int = 0,
) -> list[dict[str, object]]:
    """Compare caching with step-based arrivals so timing drift cannot change the workload."""
    if (
        not prompts
        or any(not prompt for prompt in prompts)
        or type(max_new_tokens) is not int
        or max_new_tokens < 1
        or type(arrival_interval) is not int
        or arrival_interval < 0
    ):
        raise ValueError(
            "prompts must be nonempty, max_new_tokens positive and interval nonnegative"
        )
    runs = {False: [], True: []}
    for flag in (False, True, True, False):
        limits = replace(scheduler_config, enable_prefix_caching=flag)
        runs[flag].append(
            _run(weights, config, prompts, max_new_tokens, stop_ids, limits, arrival_interval)
        )
    baseline = runs[False][0][2][4]
    rows = []
    for flag in (False, True):
        first, second = runs[flag]
        if first[2] != second[2]:
            raise RuntimeError("repeated runs differ: counts and outputs must be deterministic")
        computed, hits, queries, steps, outputs = first[2]
        wall = (first[0] + second[0]) / 2
        ttft = first[1] + second[1]
        rows.append(
            {
                "caching": flag,
                "arrival_interval": arrival_interval,
                "requests": len(prompts),
                "prompt_tokens": sum(map(len, prompts)),
                "computed_tokens": computed,
                "hit_tokens": hits,
                "hit_rate": hits / queries if queries else 0.0,
                "steps": steps,
                "wall_s": wall,
                "ttft_mean_ms": statistics.mean(ttft),
                "ttft_p90_ms": percentile(ttft, 0.9),
                "tokens_per_s": sum(map(len, outputs.values())) / wall,
                "same_outputs": outputs == baseline,
            }
        )
    return rows
