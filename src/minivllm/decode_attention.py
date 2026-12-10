"""Decode attention with one padded gather for a batch of histories."""

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class DecodeBatch:
    """Reusable block tables, lengths, physical slots and their padding mask."""

    block_tables: Tensor
    context_lens: Tensor
    slots: Tensor
    mask: Tensor


def make_decode_batch(
    block_tables: Sequence[Sequence[int]],
    context_lens: Sequence[int],
    block_size: int,
    device: torch.device | str,
) -> DecodeBatch:
    """Build indices once so every layer can reuse the same padded gather."""
    if type(block_size) is not int or block_size < 1:
        raise ValueError("block_size must be a positive integer")
    if not block_tables or len(block_tables) != len(context_lens):
        raise ValueError("block tables and context lengths must have equal nonzero length")
    for table, length in zip(block_tables, context_lens, strict=True):
        if type(length) is not int or not 1 <= length <= len(table) * block_size:
            raise ValueError("context length must fit in its nonempty block table")
        if any(type(block) is not int or block < 0 for block in table):
            raise ValueError("block ids must be non-negative integers")
    width = max(map(len, block_tables))
    tables = torch.tensor(
        [list(table) + [0] * (width - len(table)) for table in block_tables],
        dtype=torch.int32,
        device=device,
    )
    lengths = torch.tensor(context_lens, dtype=torch.int32, device=device)
    positions = torch.arange(max(context_lens), device=device, dtype=torch.int64)
    mask = positions[None, :] < lengths[:, None]
    blocks = tables.to(torch.int64)[:, positions // block_size]
    slots = (blocks * block_size + positions % block_size).masked_fill(~mask, 0)
    return DecodeBatch(tables, lengths, slots, mask)


def _validate(q: Tensor, key: Tensor, value: Tensor, batch: DecodeBatch) -> None:
    if not all(isinstance(t, Tensor) for t in (q, key, value)):
        raise ValueError("q and caches must be tensors")
    if q.ndim != 3 or key.ndim != 4 or value.shape != key.shape:
        raise ValueError("q and caches must have matching attention shapes")
    n, heads, dim = q.shape
    blocks, size, kv_heads, kdim = key.shape
    if min(n, heads, dim, blocks, size, kv_heads) < 1 or dim != kdim or heads % kv_heads:
        raise ValueError("attention dimensions must be positive and head counts divisible")
    if not q.is_floating_point() or q.dtype != key.dtype or q.dtype != value.dtype:
        raise ValueError("q and caches must have the same floating dtype")
    if not isinstance(batch, DecodeBatch):
        raise ValueError("batch must be a DecodeBatch")
    tensors = (batch.block_tables, batch.context_lens, batch.slots, batch.mask)
    if any(not isinstance(t, Tensor) or t.device != q.device for t in (*tensors, key, value)):
        raise ValueError("all tensors must share a device")
    tables, lengths, slots, mask = tensors
    if (
        tables.ndim != 2
        or tables.shape[0] != n
        or tables.shape[1] < 1
        or tables.dtype != torch.int32
        or lengths.shape != (n,)
        or lengths.dtype != torch.int32
        or slots.ndim != 2
        or slots.shape[0] != n
        or slots.shape[1] < 1
        or slots.dtype != torch.int64
        or mask.shape != slots.shape
        or mask.dtype != torch.bool
    ):
        raise ValueError("batch tensors have invalid shapes or dtypes")


def batched_decode_attention(
    q: Tensor, key_cache: Tensor, value_cache: Tensor, batch: DecodeBatch, scale: float
) -> Tensor:
    """Gather once to reduce Python and launch overhead; the padded gather still copies."""
    _validate(q, key_cache, value_cache, batch)
    n, heads, dim = q.shape
    kv_heads = key_cache.shape[2]
    group = heads // kv_heads
    shape = (n, batch.slots.shape[1], kv_heads, dim)
    slots = batch.slots.reshape(-1)
    k = key_cache.reshape(-1, kv_heads, dim).index_select(0, slots).view(shape).float()
    v = value_cache.reshape(-1, kv_heads, dim).index_select(0, slots).view(shape).float()
    qg = q.reshape(n, kv_heads, group, dim).float()
    scores = torch.einsum("nhgd,nlhd->nhgl", qg, k) * scale
    scores = scores.masked_fill(~batch.mask[:, None, None, :], float("-inf"))
    exp = torch.exp(scores - scores.amax(dim=-1, keepdim=True))
    probabilities = exp / exp.sum(dim=-1, keepdim=True)
    return torch.einsum("nhgl,nlhd->nhgd", probabilities, v).reshape(n, heads, dim).to(q.dtype)
