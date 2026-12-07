"""Flattened forward pass over a shared paged KV cache."""

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from minivllm.config import ModelConfig
from minivllm.layers import apply_rope, gqa_attention, linear, rms_norm, swiglu_mlp
from minivllm.model import embed, final_logits
from minivllm.paged_cache import PagedKVCache
from minivllm.weights import LayerWeights, ModelWeights


@dataclass(frozen=True)
class PagedChunk:
    """New tokens and physical block table for one request."""

    token_ids: tuple[int, ...]
    start: int
    block_table: tuple[int, ...]
    needs_logits: bool


def _validate(
    weights: ModelWeights, config: ModelConfig, cache: PagedKVCache, chunks: Sequence[PagedChunk]
) -> None:
    if not chunks:
        raise ValueError("chunks must be nonempty")
    expected = (config.num_layers, config.num_kv_heads, config.head_dim)
    for buffer in (cache.keys, cache.values):
        if (
            buffer.ndim != 5
            or (buffer.shape[0], *buffer.shape[3:]) != expected
            or buffer.shape[1] < 1
            or buffer.shape[2] < 1
            or buffer.dtype != weights.embed.dtype
            or buffer.device != weights.embed.device
            or not buffer.is_contiguous()
        ):
            raise ValueError("cache shape, device, and dtype must match the model")
    if cache.keys.shape != cache.values.shape:
        raise ValueError("cache buffers must have matching shapes")
    used: set[int] = set()
    for chunk in chunks:
        if not chunk.token_ids or any(
            type(token) is not int or not 0 <= token < config.vocab_size
            for token in chunk.token_ids
        ):
            raise ValueError("chunk token_ids must contain integer vocabulary IDs")
        if type(chunk.start) is not int or chunk.start < 0:
            raise ValueError("chunk start must be a non-negative integer")
        end = chunk.start + len(chunk.token_ids)
        if end > config.max_position_embeddings:
            raise ValueError("chunk exceeds model position limit")
        if end > len(chunk.block_table) * cache.block_size:
            raise ValueError("block table is too short")
        if any(
            type(block) is not int or not 0 <= block < cache.num_blocks
            for block in chunk.block_table
        ):
            raise ValueError("block table must contain valid integer block ids")
        if len(set(chunk.block_table)) != len(chunk.block_table):
            raise ValueError("block table entries must be unique")
        if used.intersection(chunk.block_table):
            raise ValueError("chunks must not share blocks")
        used.update(chunk.block_table)


def _attention(
    layer: LayerWeights,
    index: int,
    config: ModelConfig,
    weights: ModelWeights,
    x: Tensor,
    positions: Tensor,
    cache: PagedKVCache,
    new_slots: Tensor,
    histories: Sequence[tuple[Tensor, Tensor]],
    lengths: list[int],
) -> Tensor:
    count = x.shape[0]
    q = linear(x, layer.q_w, layer.q_b).view(count, config.num_heads, config.head_dim)
    k = linear(x, layer.k_w, layer.k_b).view(count, config.num_kv_heads, config.head_dim)
    v = linear(x, layer.v_w, layer.v_b).view(count, config.num_kv_heads, config.head_dim)
    q = apply_rope(q, positions, weights.rope)
    k = apply_rope(k, positions, weights.rope)
    # All writes can precede gathers because chunks never share blocks. Slots were derived
    # from tables checked in _validate, so the per-call checks are skipped (hot path).
    cache.write_unchecked(index, new_slots, k, v)
    outputs = []
    for qi, pos, (slots, key_positions) in zip(
        q.split(lengths), positions.split(lengths), histories, strict=True
    ):
        keys, values = cache.gather_unchecked(index, slots)
        outputs.append(gqa_attention(qi, keys, values, pos, key_positions))
    return linear(torch.cat(outputs).reshape(count, -1), layer.o_w)


def forward_paged(
    weights: ModelWeights, config: ModelConfig, cache: PagedKVCache, chunks: Sequence[PagedChunk]
) -> Tensor:
    """Attend to gathered history copies per layer and step; Phase 5 reads blocks in place."""
    _validate(weights, config, cache, chunks)
    device = weights.embed.device
    ids = torch.tensor([token for chunk in chunks for token in chunk.token_ids], device=device)
    lengths = [len(chunk.token_ids) for chunk in chunks]
    positions = torch.cat(
        [torch.arange(c.start, c.start + len(c.token_ids), device=device) for c in chunks]
    )
    new_slots = torch.cat(
        [cache.slots(c.block_table, c.start, c.start + len(c.token_ids)) for c in chunks]
    )
    histories = [
        (
            cache.slots(c.block_table, 0, c.start + len(c.token_ids)),
            torch.arange(c.start + len(c.token_ids), device=device),
        )
        for c in chunks
    ]
    with torch.inference_mode():
        x = embed(weights, ids)
        for index, layer in enumerate(weights.layers):
            normalized = rms_norm(x, layer.input_norm, config.rms_norm_eps)
            h = x + _attention(
                layer,
                index,
                config,
                weights,
                normalized,
                positions,
                cache,
                new_slots,
                histories,
                lengths,
            )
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
        return (
            final_logits(weights, config, x[selected]).float()
            if selected
            else x.new_empty((0, config.vocab_size), dtype=torch.float32)
        )
