"""Flattened forward pass with request-local attention and KV caches."""

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from minivllm.config import ModelConfig
from minivllm.kv_cache import KVCache
from minivllm.layers import apply_rope, gqa_attention, linear, rms_norm, swiglu_mlp
from minivllm.model import _validate_cache, embed, final_logits
from minivllm.weights import LayerWeights, ModelWeights


@dataclass(frozen=True)
class SequenceChunk:
    """New tokens and cache for one request in a batch."""

    token_ids: tuple[int, ...]
    cache: KVCache
    needs_logits: bool


def _validate(weights: ModelWeights, config: ModelConfig, chunks: Sequence[SequenceChunk]) -> None:
    if not chunks:
        raise ValueError("chunks must be nonempty")
    pointers: set[int] = set()
    for chunk in chunks:
        if not chunk.token_ids or any(
            type(token) is not int or not 0 <= token < config.vocab_size
            for token in chunk.token_ids
        ):
            raise ValueError("chunk token_ids must contain integer vocabulary IDs")
        _validate_cache(chunk.cache, weights, config)
        end = chunk.cache.length + len(chunk.token_ids)
        if end > chunk.cache.max_len:
            raise ValueError("cache is full")
        if end > config.max_position_embeddings:
            raise ValueError("chunk exceeds model position limit")
        pointer = chunk.cache.keys.data_ptr()
        if pointer in pointers:
            raise ValueError("chunks must not share cache buffers")
        pointers.add(pointer)


def _attention(
    layer: LayerWeights,
    index: int,
    config: ModelConfig,
    weights: ModelWeights,
    x: Tensor,
    positions: Tensor,
    chunks: Sequence[SequenceChunk],
) -> Tensor:
    count = x.shape[0]
    q = linear(x, layer.q_w, layer.q_b).view(count, config.num_heads, config.head_dim)
    k = linear(x, layer.k_w, layer.k_b).view(count, config.num_kv_heads, config.head_dim)
    v = linear(x, layer.v_w, layer.v_b).view(count, config.num_kv_heads, config.head_dim)
    q = apply_rope(q, positions, weights.rope)
    k = apply_rope(k, positions, weights.rope)
    lengths = [len(chunk.token_ids) for chunk in chunks]
    outputs = []
    for chunk, qi, ki, vi, pos in zip(
        chunks,
        q.split(lengths),
        k.split(lengths),
        v.split(lengths),
        positions.split(lengths),
        strict=True,
    ):
        keys, values = chunk.cache.write(index, ki, vi)
        key_positions = torch.arange(chunk.cache.length + len(chunk.token_ids), device=x.device)
        outputs.append(gqa_attention(qi, keys, values, pos, key_positions))
    return linear(torch.cat(outputs).reshape(count, -1), layer.o_w)


def forward_batch(
    weights: ModelWeights, config: ModelConfig, chunks: Sequence[SequenceChunk]
) -> tuple[Tensor, tuple[KVCache, ...]]:
    """Share projections across tokens while attending within each request."""
    _validate(weights, config, chunks)
    device = weights.embed.device
    ids = torch.tensor([token for chunk in chunks for token in chunk.token_ids], device=device)
    positions = torch.cat(
        [
            torch.arange(
                chunk.cache.length, chunk.cache.length + len(chunk.token_ids), device=device
            )
            for chunk in chunks
        ]
    )
    with torch.inference_mode():
        x = embed(weights, ids)
        for index, layer in enumerate(weights.layers):
            normalized = rms_norm(x, layer.input_norm, config.rms_norm_eps)
            h = x + _attention(layer, index, config, weights, normalized, positions, chunks)
            x = h + swiglu_mlp(
                rms_norm(h, layer.post_attn_norm, config.rms_norm_eps),
                layer.gate_w,
                layer.up_w,
                layer.down_w,
            )
        selected = []
        offset = 0
        for chunk in chunks:
            offset += len(chunk.token_ids)
            if chunk.needs_logits:
                selected.append(offset - 1)
        logits = (
            final_logits(weights, config, x[selected]).float()
            if selected
            else x.new_empty((0, config.vocab_size), dtype=torch.float32)
        )
        return logits, tuple(chunk.cache.advance(len(chunk.token_ids)) for chunk in chunks)
