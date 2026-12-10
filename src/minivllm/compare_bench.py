"""Compare greedy serving strategies on the same simultaneous workload."""

import statistics
import time
from collections.abc import Collection, Sequence
from dataclasses import dataclass

from minivllm.config import ModelConfig
from minivllm.engine import LLMEngine
from minivllm.generation import generate
from minivllm.loadgen import percentile
from minivllm.scheduler import SchedulerConfig
from minivllm.weights import ModelWeights


@dataclass(frozen=True)
class SystemRun:
    """Outputs and completion times measured from the shared arrival time."""

    name: str
    outputs: tuple[tuple[int, ...], ...]
    wall_s: float
    finish_s: tuple[float, ...]


def truncate_at_stop(tokens: Sequence[int], stop_ids: Collection[int]) -> tuple[int, ...]:
    """Include the first stop token so systems agree on the visible answer."""
    for i, token in enumerate(tokens):
        if token in stop_ids:
            return tuple(tokens[: i + 1])
    return tuple(tokens)


def run_minivllm_sequential(
    weights: ModelWeights,
    config: ModelConfig,
    prompts: Sequence[Sequence[int]],
    max_new_tokens: int,
    stop_ids: Collection[int],
) -> SystemRun:
    """Measure completion from common arrival, including time spent waiting in the queue."""
    outputs, finishes = [], []
    start = time.perf_counter()
    for prompt in prompts:
        result = generate(weights, config, prompt, max_new_tokens, stop_ids=stop_ids)
        outputs.append(truncate_at_stop(result.token_ids, stop_ids))
        finishes.append(time.perf_counter() - start)
    return SystemRun(
        "minivllm one at a time", tuple(outputs), time.perf_counter() - start, tuple(finishes)
    )


def run_minivllm_engine(
    weights: ModelWeights,
    config: ModelConfig,
    prompts: Sequence[Sequence[int]],
    max_new_tokens: int,
    stop_ids: Collection[int],
    scheduler_config: SchedulerConfig,
    attention: str = "batched",
) -> SystemRun:
    """Measure each completion from the common arrival seen by all users."""
    start = time.perf_counter()
    engine = LLMEngine(weights, config, scheduler_config, stop_ids, attention=attention)
    tokens: list[list[int]] = [[] for _ in prompts]
    finishes = [0.0] * len(prompts)
    for i, prompt in enumerate(prompts):
        engine.add_request(prompt, max_new_tokens, request_id=str(i))
    while engine.has_unfinished():
        for output in engine.step():
            index = int(output.request_id)
            tokens[index].extend(output.new_token_ids)
            if output.finished:
                finishes[index] = time.perf_counter() - start
    outputs = tuple(truncate_at_stop(t, stop_ids) for t in tokens)
    return SystemRun("minivllm engine", outputs, time.perf_counter() - start, tuple(finishes))


def agreement(
    reference: Sequence[Sequence[int]], other: Sequence[Sequence[int]]
) -> dict[str, object]:
    """Compare prefixes as well as whole answers to locate the first disagreement."""
    if len(reference) != len(other):
        raise ValueError("output lists must have the same length")
    divergences: list[int | None] = []
    prefix_total = 0
    for expected, actual in zip(reference, other, strict=True):
        common = 0
        for left, right in zip(expected, actual, strict=False):
            if left != right:
                break
            common += 1
        prefix_total += common
        divergences.append(None if common == len(expected) == len(actual) else common)
    return {
        "requests": len(reference),
        "identical": divergences.count(None),
        "first_divergence": divergences,
        "matching_prefix_tokens": prefix_total,
        "reference_tokens": sum(map(len, reference)),
    }


def _summary_row(
    name: str, passes: list[SystemRun], reference: SystemRun, ref_wall: float
) -> dict[str, object]:
    first = passes[0]
    count = len(first.outputs)
    if any(len(run.outputs) != count or len(run.finish_s) != count for run in passes):
        raise ValueError(f"inconsistent output or finish count for {name}")
    wall = statistics.mean(run.wall_s for run in passes)
    if wall <= 0:
        raise ValueError(f"mean wall time must be positive for {name}")
    finishes = [statistics.mean(run.finish_s[i] for run in passes) for i in range(count)]
    tokens = sum(map(len, first.outputs))
    return {
        "system": name,
        "passes": len(passes),
        "wall_s": wall,
        "generated_tokens": tokens,
        "tokens_per_s": tokens / wall,
        "finish_mean_s": statistics.mean(finishes) if finishes else 0.0,
        "finish_p90_s": percentile(finishes, 0.9) if finishes else 0.0,
        "identical_to_reference": agreement(reference.outputs, first.outputs)["identical"],
        "requests": count,
        "speedup_vs_reference": ref_wall / wall,
    }


def summarize(runs: Sequence[SystemRun], reference: str) -> list[dict[str, object]]:
    """Average repeated passes to reduce timing drift while comparing first-pass outputs."""
    groups: dict[str, list[SystemRun]] = {}
    for run in runs:
        groups.setdefault(run.name, []).append(run)
    if reference not in groups:
        raise ValueError("reference system is absent")
    ref_runs = groups[reference]
    ref_wall = statistics.mean(run.wall_s for run in ref_runs)
    return [_summary_row(name, group, ref_runs[0], ref_wall) for name, group in groups.items()]
