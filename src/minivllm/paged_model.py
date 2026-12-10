"""Paged forward pass with batched or in-place decode and gathered prompt history."""

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from minivllm.config import ModelConfig
from minivllm.decode_attention import DecodeBatch, batched_decode_attention, make_decode_batch
from minivllm.layers import apply_rope, gqa_attention, linear, rms_norm, swiglu_mlp
from minivllm.model import embed, final_logits
from minivllm.paged_cache import PagedKVCache
from minivllm.weights import LayerWeights, ModelWeights

ATTENTION_BACKENDS = ("loop", "batched", "triton")


@dataclass(frozen=True)
class PagedChunk:
    """New tokens and physical block table for one request."""

    token_ids: tuple[int, ...]
    start: int
    block_table: tuple[int, ...]
    needs_logits: bool


def check_triton_shapes(block_size: int, head_dim: int) -> None:
    """Reject shapes unsupported by the Triton kernel before any cache writes."""
    if any(type(x) is not int or x < 1 or x & (x - 1) for x in (block_size, head_dim)):
        raise ValueError("triton attention needs power-of-two block_size and head_dim")


@dataclass(frozen=True)
class _StepIndex:
    ids: Tensor
    lengths: list[int]
    positions: Tensor
    new_slots: Tensor
    histories: list[tuple[Tensor, Tensor] | None]
    rows: Tensor | None
    batch: DecodeBatch | None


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
    written: set[int] = set()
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
        table = set(chunk.block_table)
        writes = set(
            chunk.block_table[chunk.start // cache.block_size : (end - 1) // cache.block_size + 1]
        )
        if written.intersection(table) or used.intersection(writes):
            raise ValueError("chunks must not share written blocks")
        used.update(table)
        written.update(writes)


def _decode_plan(
    chunks: Sequence[PagedChunk], cache: PagedKVCache, device: torch.device
) -> tuple[Tensor | None, DecodeBatch | None]:
    """Prepare decode tables and flattened row indices once for all layers."""
    rows, decode = [], []
    offset = 0
    for chunk in chunks:
        if len(chunk.token_ids) == 1:
            rows.append(offset)
            decode.append(chunk)
        offset += len(chunk.token_ids)
    if not rows:
        return None, None
    batch = make_decode_batch(
        [c.block_table for c in decode], [c.start + 1 for c in decode], cache.block_size, device
    )
    return torch.tensor(rows, dtype=torch.long, device=device), batch


def _loop_attention(
    q: Tensor,
    positions: Tensor,
    cache: PagedKVCache,
    index: int,
    histories: Sequence[tuple[Tensor, Tensor] | None],
    lengths: list[int],
    attention: str,
    out: Tensor,
) -> None:
    """Gather and attend to chunks not handled by the decode backend."""
    offset = 0
    for length, history in zip(lengths, histories, strict=True):
        if attention == "loop" or length != 1:
            assert history is not None
            slots, key_positions = history
            keys, values = cache.gather_unchecked(index, slots)
            out[offset : offset + length] = gqa_attention(
                q[offset : offset + length],
                keys,
                values,
                positions[offset : offset + length],
                key_positions,
            )
        offset += length


def _attention(
    layer: LayerWeights,
    index: int,
    config: ModelConfig,
    weights: ModelWeights,
    x: Tensor,
    positions: Tensor,
    cache: PagedKVCache,
    new_slots: Tensor,
    histories: Sequence[tuple[Tensor, Tensor] | None],
    lengths: list[int],
    attention: str,
    rows: Tensor | None,
    batch: DecodeBatch | None,
) -> Tensor:
    count = x.shape[0]
    q = linear(x, layer.q_w, layer.q_b).view(count, config.num_heads, config.head_dim)
    k = linear(x, layer.k_w, layer.k_b).view(count, config.num_kv_heads, config.head_dim)
    v = linear(x, layer.v_w, layer.v_b).view(count, config.num_kv_heads, config.head_dim)
    q = apply_rope(q, positions, weights.rope)
    k = apply_rope(k, positions, weights.rope)
    # Shared blocks are read-only this step, so writes can precede gathers. Slots were derived
    # from tables checked in _validate, so the per-call checks are skipped (hot path).
    cache.write_unchecked(index, new_slots, k, v)
    out = q.new_empty(q.shape)
    if rows is not None and batch is not None:
        if attention == "triton":
            from minivllm.kernels.paged_attention import paged_attention_decode

            out[rows] = paged_attention_decode(
                q[rows],
                cache.keys[index],
                cache.values[index],
                batch.block_tables,
                batch.context_lens,
                config.head_dim**-0.5,
                # Tables were checked before writing; avoid a device sync here.
                validate=False,
            )
        else:
            out[rows] = batched_decode_attention(
                q[rows], cache.keys[index], cache.values[index], batch, config.head_dim**-0.5
            )
    if attention == "loop" or any(length != 1 for length in lengths):
        _loop_attention(q, positions, cache, index, histories, lengths, attention, out)
    return linear(out.reshape(count, -1), layer.o_w)


def _step_index(
    weights: ModelWeights, cache: PagedKVCache, chunks: Sequence[PagedChunk], attention: str
) -> _StepIndex:
    """Prepare shared token and cache indices once for all layers."""
    device = weights.embed.device
    rows, batch = _decode_plan(chunks, cache, device) if attention != "loop" else (None, None)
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
        if attention == "loop" or len(c.token_ids) != 1
        else None
        for c in chunks
    ]
    return _StepIndex(ids, lengths, positions, new_slots, histories, rows, batch)


def _logit_rows(chunks: Sequence[PagedChunk]) -> list[int]:
    """Select the final token of each chunk requesting logits."""
    selected = []
    offset = 0
    for chunk in chunks:
        offset += len(chunk.token_ids)
        if chunk.needs_logits:
            selected.append(offset - 1)
    return selected


def forward_paged(
    weights: ModelWeights,
    config: ModelConfig,
    cache: PagedKVCache,
    chunks: Sequence[PagedChunk],
    attention: str = "loop",
) -> Tensor:
    """Gather prompt history; decode gathers in a batch or reads blocks in a kernel."""
    if attention not in ATTENTION_BACKENDS:
        raise ValueError(f"unknown attention backend: {attention}")
    _validate(weights, config, cache, chunks)
    if attention == "triton":
        check_triton_shapes(cache.block_size, config.head_dim)
    step = _step_index(weights, cache, chunks, attention)
    with torch.inference_mode():
        x = embed(weights, step.ids)
        for index, layer in enumerate(weights.layers):
            normalized = rms_norm(x, layer.input_norm, config.rms_norm_eps)
            h = x + _attention(
                layer,
                index,
                config,
                weights,
                normalized,
                step.positions,
                cache,
                step.new_slots,
                step.histories,
                step.lengths,
                attention,
                step.rows,
                step.batch,
            )
            x = h + swiglu_mlp(
                rms_norm(h, layer.post_attn_norm, config.rms_norm_eps),
                layer.gate_w,
                layer.up_w,
                layer.down_w,
            )
        selected = _logit_rows(chunks)
        return (
            final_logits(weights, config, x[selected]).float()
            if selected
            else x.new_empty((0, config.vocab_size), dtype=torch.float32)
        )
