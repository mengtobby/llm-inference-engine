"""Streaming token generation with request-local cache and sampling state."""

import time
from collections.abc import Collection, Iterator, Sequence
from dataclasses import dataclass

import torch

from minivllm.config import ModelConfig
from minivllm.kv_cache import KVCache, allocate_kv_cache
from minivllm.model import forward_with_cache
from minivllm.sampling import GREEDY, SamplingParams, make_generator, sample_next
from minivllm.weights import ModelWeights


@dataclass(frozen=True)
class GenerationResult:
    """Generated tokens, elapsed times, and cache occupancy."""

    token_ids: tuple[int, ...]
    prompt_tokens: int
    time_to_first_token_s: float
    total_time_s: float
    stopped: bool
    cache_reserved_bytes: int
    cache_used_bytes: int


def _validate(config: ModelConfig, prompt_ids: Sequence[int], max_new_tokens: int) -> None:
    if not prompt_ids:
        raise ValueError("prompt_ids must be nonempty")
    if type(max_new_tokens) is not int or max_new_tokens < 0:
        raise ValueError("max_new_tokens must be a nonnegative integer")
    if any(type(token) is not int or not 0 <= token < config.vocab_size for token in prompt_ids):
        raise ValueError("prompt_ids must contain integer vocabulary IDs")


def _stream(
    weights: ModelWeights,
    config: ModelConfig,
    prompt_ids: Sequence[int],
    max_new_tokens: int,
    params: SamplingParams,
    stop_ids: Collection[int],
    seed: int | None,
    use_cache: bool,
) -> Iterator[tuple[int, KVCache | None]]:
    _validate(config, prompt_ids, max_new_tokens)
    device = weights.embed.device
    generator = make_generator(seed, device)
    tokens = list(prompt_ids)
    cache = (
        allocate_kv_cache(config, len(tokens) + max_new_tokens, weights.embed.dtype, device)
        if use_cache
        else None
    )
    new = tokens[:]
    for _ in range(max_new_tokens):
        if not use_cache:
            cache = allocate_kv_cache(config, len(tokens), weights.embed.dtype, device)
            new = tokens
        assert cache is not None
        ids = torch.tensor(new, dtype=torch.int64, device=device)
        positions = torch.arange(cache.length, cache.length + len(new), device=device)
        selected = torch.tensor([len(new) - 1], dtype=torch.int64, device=device)
        logits, cache = forward_with_cache(weights, config, ids, positions, cache, selected)
        token = sample_next(logits[0], params, generator)
        yield token, cache if use_cache else None
        if token in stop_ids:
            break
        tokens.append(token)
        new = [token]


def stream_generate(
    weights: ModelWeights,
    config: ModelConfig,
    prompt_ids: Sequence[int],
    max_new_tokens: int,
    params: SamplingParams = GREEDY,
    stop_ids: Collection[int] = (),
    seed: int | None = None,
    use_cache: bool = True,
) -> Iterator[int]:
    """Yield sampled tokens, including any terminal stop token."""
    for token, _ in _stream(
        weights, config, prompt_ids, max_new_tokens, params, stop_ids, seed, use_cache
    ):
        yield token


def generate(
    weights: ModelWeights,
    config: ModelConfig,
    prompt_ids: Sequence[int],
    max_new_tokens: int,
    params: SamplingParams = GREEDY,
    stop_ids: Collection[int] = (),
    seed: int | None = None,
    use_cache: bool = True,
) -> GenerationResult:
    """Collect a stream and measure first-token and total latency."""
    start = time.perf_counter()
    first = 0.0
    tokens: list[int] = []
    cache = None
    for token, current_cache in _stream(
        weights, config, prompt_ids, max_new_tokens, params, stop_ids, seed, use_cache
    ):
        cache = current_cache
        if not tokens:
            first = time.perf_counter() - start
        tokens.append(token)
    if use_cache and max_new_tokens == 0:
        cache = allocate_kv_cache(
            config, len(prompt_ids), weights.embed.dtype, weights.embed.device
        )
    total = time.perf_counter() - start
    return GenerationResult(
        tuple(tokens),
        len(prompt_ids),
        first,
        total,
        bool(tokens and tokens[-1] in stop_ids),
        cache.reserved_bytes() if cache else 0,
        cache.used_bytes() if cache else 0,
    )
