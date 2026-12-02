"""Per-request sampling with temperature, top-k and nucleus filtering."""

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from minivllm.layers import stable_softmax


@dataclass(frozen=True)
class SamplingParams:
    """Controls applied in temperature, top-k, then top-p order."""

    temperature: float = 1.0
    top_k: int = 0
    top_p: float = 1.0

    def __post_init__(self) -> None:
        if (
            isinstance(self.temperature, bool)
            or not isinstance(self.temperature, (int, float))
            or not math.isfinite(self.temperature)
            or self.temperature < 0
        ):
            raise ValueError("temperature must be a finite nonnegative number")
        if type(self.top_k) is not int or self.top_k < 0:
            raise ValueError("top_k must be a nonnegative integer")
        if (
            isinstance(self.top_p, bool)
            or not isinstance(self.top_p, (int, float))
            or not math.isfinite(self.top_p)
            or not 0 < self.top_p <= 1
        ):
            raise ValueError("top_p must be a finite number in (0, 1]")

    @property
    def is_greedy(self) -> bool:
        """Temperature zero selects the maximum directly."""
        return self.temperature == 0


GREEDY = SamplingParams(temperature=0.0)


def _validate_logits(logits: Tensor) -> None:
    if logits.ndim != 1 or logits.numel() == 0 or not logits.is_floating_point():
        raise ValueError("logits must be a nonempty one-dimensional floating-point tensor")
    if (
        torch.isnan(logits).any()
        or torch.isposinf(logits).any()
        or not torch.isfinite(logits).any()
    ):
        raise ValueError("logits must have a finite entry and no NaN or positive infinity")


def filter_logits(logits: Tensor, params: SamplingParams) -> Tensor:
    """Return fp32 scaled logits with tokens outside the selected sets masked."""
    _validate_logits(logits)
    if params.is_greedy:
        raise ValueError("filtering requires a positive temperature")
    # Shift so the best score is 0 before dividing: a tiny temperature then sends the others to
    # -inf instead of overflowing the best to +inf. Softmax, top-k and top-p ignore the shift.
    shifted = logits.float() - logits.float().max()
    scores = shifted / params.temperature
    if params.top_k and params.top_k < scores.numel():
        indices = torch.topk(scores, params.top_k).indices
        keep = torch.zeros_like(scores, dtype=torch.bool).scatter(0, indices, True)
        scores = scores.masked_fill(~keep, float("-inf"))
    if params.top_p < 1:
        sorted_scores, indices = torch.sort(scores, descending=True)
        probabilities = stable_softmax(sorted_scores)
        before = probabilities.cumsum(0) - probabilities
        keep = torch.zeros_like(scores, dtype=torch.bool).scatter(0, indices, before < params.top_p)
        scores = scores.masked_fill(~keep, float("-inf"))
    return scores


def sample_next(
    logits: Tensor, params: SamplingParams, generator: torch.Generator | None = None
) -> int:
    """Draw one token, using the request's generator when supplied."""
    if params.is_greedy:
        _validate_logits(logits)
        return int(logits.argmax().item())
    probabilities = stable_softmax(filter_logits(logits, params))
    return int(torch.multinomial(probabilities, 1, generator=generator).item())


def make_generator(seed: int | None, device: torch.device | str = "cpu") -> torch.Generator:
    """Create an independent seeded or nondeterministically seeded generator."""
    generator = torch.Generator(device=device)
    if seed is None:
        generator.seed()
    else:
        generator.manual_seed(seed)
    return generator
