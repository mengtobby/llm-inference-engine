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


def cache_slots_needed(prompt_tokens: int, max_new_tokens: int) -> int:
    """Slots a request can fill: the prompt plus every generated token except the last.

    The last generated token is returned to the caller but never fed back through the model,
    so its keys and values are never computed or stored.
    """
    return prompt_tokens + max_new_tokens - 1 if max_new_tokens > 0 else 0


def validate_request(config: ModelConfig, prompt_ids: Sequence[int], max_new_tokens: int) -> None:
    """Reject empty or out-of-vocabulary prompts and requests longer than the model allows."""
    if not prompt_ids:
        raise ValueError("prompt_ids must be nonempty")
    if type(max_new_tokens) is not int or max_new_tokens < 0:
        raise ValueError("max_new_tokens must be a nonnegative integer")
    if any(type(token) is not int or not 0 <= token < config.vocab_size for token in prompt_ids):
        raise ValueError("prompt_ids must contain integer vocabulary IDs")
    needed = cache_slots_needed(len(prompt_ids), max_new_tokens)
    if needed > config.max_position_embeddings:
        raise ValueError(
            f"prompt ({len(prompt_ids)} tokens) + max_new_tokens ({max_new_tokens}) needs "
            f"{needed} positions, over the model limit of {config.max_position_embeddings}"
        )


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
    validate_request(config, prompt_ids, max_new_tokens)
    if max_new_tokens == 0:
        return
    device = weights.embed.device
    generator = make_generator(seed, device)
    tokens = list(prompt_ids)
    slots = cache_slots_needed(len(tokens), max_new_tokens)
    cache = allocate_kv_cache(config, slots, weights.embed.dtype, device) if use_cache else None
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
