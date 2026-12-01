"""Hand-written Qwen2 decoder and full-recomputation greedy decoding."""

from collections.abc import Collection, Sequence

import torch
from torch import Tensor

from minivllm.config import ModelConfig
from minivllm.layers import RopeTables, apply_rope, gqa_attention, linear, rms_norm, swiglu_mlp
from minivllm.weights import LayerWeights, ModelWeights


def embed(weights: ModelWeights, token_ids: Tensor) -> Tensor:
    """Look up token embedding rows."""
    return weights.embed[token_ids.long()]


def attention_block(
    layer: LayerWeights, config: ModelConfig, rope: RopeTables, x: Tensor, positions: Tensor
) -> Tensor:
    """Project, rotate, attend across grouped heads, and project back."""
    tokens = x.shape[0]
    q = linear(x, layer.q_w, layer.q_b).view(tokens, config.num_heads, config.head_dim)
    k = linear(x, layer.k_w, layer.k_b).view(tokens, config.num_kv_heads, config.head_dim)
    v = linear(x, layer.v_w, layer.v_b).view(tokens, config.num_kv_heads, config.head_dim)
    q = apply_rope(q, positions, rope)
    k = apply_rope(k, positions, rope)
    attended = gqa_attention(q, k, v, positions, positions)
    return linear(attended.reshape(tokens, -1), layer.o_w)


def decoder_layer(
    layer: LayerWeights, config: ModelConfig, rope: RopeTables, x: Tensor, positions: Tensor
) -> Tensor:
    """Apply pre-normalized attention and SwiGLU residual updates."""
    h = x + attention_block(
        layer, config, rope, rms_norm(x, layer.input_norm, config.rms_norm_eps), positions
    )
    return h + swiglu_mlp(
        rms_norm(h, layer.post_attn_norm, config.rms_norm_eps),
        layer.gate_w,
        layer.up_w,
        layer.down_w,
    )


def final_logits(weights: ModelWeights, config: ModelConfig, x: Tensor) -> Tensor:
    """Normalize hidden vectors and project them to vocabulary scores."""
    return linear(rms_norm(x, weights.final_norm, config.rms_norm_eps), weights.lm_head)


def forward(
    weights: ModelWeights, config: ModelConfig, token_ids: Tensor, positions: Tensor
) -> Tensor:
    """Compute logits for a single unbatched token sequence."""
    integer_types = (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)
    if token_ids.ndim != 1 or token_ids.dtype not in integer_types or token_ids.numel() == 0:
        raise ValueError("token_ids must be a nonempty one-dimensional integer tensor")
    if (
        positions.ndim != 1
        or positions.dtype not in integer_types
        or positions.numel() != token_ids.numel()
    ):
        raise ValueError("positions must be a one-dimensional integer tensor matching token_ids")
    if token_ids.device != weights.embed.device or positions.device != weights.embed.device:
        raise ValueError("token_ids, positions, and weights must share a device")
    if torch.any(token_ids < 0) or torch.any(token_ids >= config.vocab_size):
        raise ValueError("token_ids must be within the vocabulary")
    positions = positions.to(torch.int64)
    with torch.inference_mode():
        x = embed(weights, token_ids)
        for layer in weights.layers:
            x = decoder_layer(layer, config, weights.rope, x, positions)
        return final_logits(weights, config, x).float()


def greedy_generate(
    weights: ModelWeights,
    config: ModelConfig,
    prompt_ids: Sequence[int],
    max_new_tokens: int,
    stop_ids: Collection[int] = (),
) -> list[int]:
    """Recompute the full sequence and append each maximum-logit token."""
    if not prompt_ids:
        raise ValueError("prompt_ids must be nonempty")
    if type(max_new_tokens) is not int or max_new_tokens < 0:
        raise ValueError("max_new_tokens must be a nonnegative integer")
    if any(
        type(token) is not int or token < 0 or token >= config.vocab_size for token in prompt_ids
    ):
        raise ValueError("prompt_ids must contain integer vocabulary IDs")
    tokens = list(prompt_ids)
    generated: list[int] = []
    for _ in range(max_new_tokens):
        ids = torch.tensor(tokens, dtype=torch.int64, device=weights.embed.device)
        positions = torch.arange(len(tokens), device=ids.device)
        token = int(forward(weights, config, ids, positions)[-1].argmax())
        generated.append(token)
        tokens.append(token)
        if token in stop_ids:
            break
    return generated
