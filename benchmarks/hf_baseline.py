"""Hugging Face greedy baselines, kept outside the inference library."""

import time
from collections.abc import Collection, Sequence
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, PreTrainedModel

from minivllm.compare_bench import SystemRun, truncate_at_stop


def load_hf_model(directory: Path, device: str = "cpu") -> PreTrainedModel:
    """Use the same fp32 weights and device as the comparison engine."""
    return (
        AutoModelForCausalLM.from_pretrained(directory, torch_dtype=torch.float32).to(device).eval()
    )


def greedy_kwargs(stop_ids: Collection[int], pad_id: int) -> dict[str, object]:
    """Override checkpoint defaults so both systems perform greedy decoding."""
    # Qwen's generation config defaults to sampling (0.7, 0.8, 20) and a 1.1
    # repetition penalty; leaving any of these active changes the comparison.
    return {
        "do_sample": False,
        "temperature": None,
        "top_p": None,
        "top_k": None,
        "repetition_penalty": 1.0,
        "eos_token_id": sorted(stop_ids),
        "pad_token_id": pad_id,
    }


def _validate(prompts: Sequence[Sequence[int]], max_new_tokens: int) -> None:
    if not prompts or any(not prompt for prompt in prompts):
        raise ValueError("prompts must contain at least one nonempty prompt")
    if type(max_new_tokens) is not int or max_new_tokens < 1:
        raise ValueError("max_new_tokens must be a positive integer")


def run_hf_sequential(
    model: PreTrainedModel,
    prompts: Sequence[Sequence[int]],
    max_new_tokens: int,
    stop_ids: Collection[int],
    pad_id: int,
) -> SystemRun:
    """Measure each answer from the common arrival, including queue time."""
    _validate(prompts, max_new_tokens)
    outputs, finishes = [], []
    device = next(model.parameters()).device
    start = time.perf_counter()
    with torch.inference_mode():
        for prompt in prompts:
            ids = torch.tensor([prompt], device=device)
            result = model.generate(
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                max_new_tokens=max_new_tokens,
                **greedy_kwargs(stop_ids, pad_id),
            )
            outputs.append(truncate_at_stop(result[0, len(prompt) :].tolist(), stop_ids))
            finishes.append(time.perf_counter() - start)
    return SystemRun(
        "HF one at a time", tuple(outputs), time.perf_counter() - start, tuple(finishes)
    )


def run_hf_static_batch(
    model: PreTrainedModel,
    prompts: Sequence[Sequence[int]],
    max_new_tokens: int,
    stop_ids: Collection[int],
    pad_id: int,
) -> SystemRun:
    """All answers finish together because the batch waits for its longest answer."""
    _validate(prompts, max_new_tokens)
    device = next(model.parameters()).device
    width = max(map(len, prompts))
    ids = torch.tensor([[pad_id] * (width - len(p)) + list(p) for p in prompts], device=device)
    mask = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p in prompts], device=device)
    start = time.perf_counter()
    with torch.inference_mode():
        result = model.generate(
            input_ids=ids,
            attention_mask=mask,
            max_new_tokens=max_new_tokens,
            **greedy_kwargs(stop_ids, pad_id),
        )
    duration = time.perf_counter() - start
    outputs = tuple(truncate_at_stop(row[width:].tolist(), stop_ids) for row in result)
    return SystemRun("HF static batch", outputs, duration, (duration,) * len(prompts))
