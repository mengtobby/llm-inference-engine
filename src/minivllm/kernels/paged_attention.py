"""Paged decode attention with an online softmax over physical blocks."""

import os

import torch
from torch import Tensor

# Without a GPU, run this same kernel in Triton's correct but slow NumPy interpreter.
# Respect an explicit user setting.
if not torch.cuda.is_available():
    os.environ.setdefault("TRITON_INTERPRET", "1")

import triton  # noqa: E402
import triton.language as tl  # noqa: E402


@triton.jit
def _add(a, b):
    return a + b


@triton.jit
def _max(a, b):
    return tl.maximum(a, b)


@triton.jit
def _paged_decode_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    table_ptr,
    lens_ptr,
    out_ptr,
    # Runtime strides avoid recompiling as block-table widths grow during serving.
    qs0,
    qs1,
    qs2,
    ks0,
    ks1,
    ks2,
    ks3,
    vs0,
    vs1,
    vs2,
    vs3,
    ts0,
    ts1,
    ls0,
    os0,
    os1,
    os2,
    group: tl.constexpr,
    group_pad: tl.constexpr,
    head_dim: tl.constexpr,
    block_size: tl.constexpr,
    scale,
):
    seq = tl.program_id(0)
    kvh = tl.program_id(1)
    ctx = tl.load(lens_ptr + seq * ls0)
    g = tl.arange(0, group_pad)
    d = tl.arange(0, head_dim)
    s = tl.arange(0, block_size)
    heads = kvh * group + g
    q = tl.load(
        q_ptr + seq * qs0 + heads[:, None] * qs1 + d[None, :] * qs2,
        mask=g[:, None] < group,
        other=0,
    ).to(tl.float32)
    # The running maximum, exponential sum and weighted value sum summarize past blocks.
    m = tl.full((group_pad,), float("-inf"), tl.float32)
    total = tl.full((group_pad,), 0.0, tl.float32)
    acc = tl.full((group_pad, head_dim), 0.0, tl.float32)
    for b in range(0, (ctx + block_size - 1) // block_size):
        block = tl.load(table_ptr + seq * ts0 + b * ts1)
        valid = b * block_size + s < ctx
        k = tl.load(
            k_ptr + block * ks0 + s[:, None] * ks1 + kvh * ks2 + d[None, :] * ks3,
            mask=valid[:, None],
            other=0,
        ).to(tl.float32)
        v = tl.load(
            v_ptr + block * vs0 + s[:, None] * vs1 + kvh * vs2 + d[None, :] * vs3,
            mask=valid[:, None],
            other=0,
        ).to(tl.float32)
        scores = tl.reduce(q[:, None, :] * k[None, :, :], 2, _add) * scale
        scores = tl.where(valid[None, :], scores, float("-inf"))
        # A new maximum changes the scale of every previous exponential.
        m_new = tl.maximum(m, tl.reduce(scores, 1, _max))
        p = tl.exp(scores - m_new[:, None])
        alpha = tl.exp(m - m_new)
        # Rescale old sums by exp(old max - new max), then add this block.
        total = total * alpha + tl.reduce(p, 1, _add)
        acc = acc * alpha[:, None] + tl.reduce(p[:, :, None] * v[None, :, :], 1, _add)
        m = m_new
    # Divide the accumulated weighted values by the accumulated softmax denominator.
    tl.store(
        out_ptr + seq * os0 + heads[:, None] * os1 + d[None, :] * os2,
        acc / total[:, None],
        mask=g[:, None] < group,
    )


def paged_attention_decode(
    q: Tensor,
    key_cache: Tensor,
    value_cache: Tensor,
    block_tables: Tensor,
    context_lens: Tensor,
    scale: float,
    *,
    validate: bool = True,
) -> Tensor:
    """Attend in place, checking indices unless the caller already validated them."""
    tensors = (q, key_cache, value_cache, block_tables, context_lens)
    if any(not isinstance(t, Tensor) for t in tensors):
        raise ValueError("all inputs must be tensors")
    if q.ndim != 3 or key_cache.ndim != 4 or value_cache.shape != key_cache.shape:
        raise ValueError("q and caches must have matching attention shapes")
    n, heads, dim = q.shape
    blocks, size, kv_heads, kdim = key_cache.shape
    if min(n, heads, dim, blocks, size, kv_heads) < 1 or dim != kdim or heads % kv_heads:
        raise ValueError("attention dimensions must be positive and head counts divisible")
    if dim & (dim - 1) or size & (size - 1):
        raise ValueError("head dimension and block size must be powers of two")
    if not q.is_floating_point() or q.dtype != key_cache.dtype or q.dtype != value_cache.dtype:
        raise ValueError("q and caches must have the same floating dtype")
    if any(t.device != q.device for t in tensors):
        raise ValueError("all tensors must share a device")
    if (
        block_tables.ndim != 2
        or block_tables.shape[0] != n
        or block_tables.shape[1] < 1
        or block_tables.dtype != torch.int32
        or context_lens.shape != (n,)
        or context_lens.dtype != torch.int32
    ):
        raise ValueError("block tables and context lengths must be int32 with matching rows")
    if validate:
        if (
            context_lens.min().item() < 1
            or context_lens.max().item() > block_tables.shape[1] * size
        ):
            raise ValueError("context lengths must fit the block tables")
        if block_tables.min().item() < 0 or block_tables.max().item() >= blocks:
            raise ValueError("block ids must be within the cache")
    out = torch.empty_like(q)
    group = heads // kv_heads
    _paged_decode_kernel[(n, kv_heads)](
        q,
        key_cache,
        value_cache,
        block_tables,
        context_lens,
        out,
        *q.stride(),
        *key_cache.stride(),
        *value_cache.stride(),
        *block_tables.stride(),
        context_lens.stride(0),
        *out.stride(),
        group,
        triton.next_power_of_2(group),
        dim,
        size,
        float(scale),
    )
    return out
