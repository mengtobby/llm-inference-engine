import logging

import pytest
import torch
from hf_oracle import hf_greedy, hf_layer_outputs
from prompts import ALL_PROMPTS

from minivllm.model import decoder_layer, embed, forward, greedy_generate
from minivllm.weights import num_parameters

logger = logging.getLogger(__name__)
pytestmark = pytest.mark.model

# D-012: ~8 fp32 steps at the ~1,700 scale of Qwen's massive activations (amends D-004's 1e-4).
LOGIT_ATOL = 1e-3


def test_weight_properties(qwen_weights):
    assert qwen_weights.lm_head is qwen_weights.embed
    assert 490e6 < num_parameters(qwen_weights) < 500e6


@pytest.mark.parametrize("name", ALL_PROMPTS)
def test_forward_parity(name, tokenizer, qwen_weights, qwen_config, hf_qwen):
    ids = torch.tensor(tokenizer.encode(ALL_PROMPTS[name]))
    positions = torch.arange(len(ids))
    expected_layers, expected_logits = hf_layer_outputs(hf_qwen, ids)
    x = embed(qwen_weights, ids)
    diffs = []
    for index, (layer, expected) in enumerate(
        zip(qwen_weights.layers, expected_layers, strict=True)
    ):
        x = decoder_layer(layer, qwen_config, qwen_weights.rope, x, positions)
        diff = (x - expected).abs().max().item()
        diffs.append(diff)
        logger.info("%s layer %d max abs diff %.9g", name, index, diff)
    logits = forward(qwen_weights, qwen_config, ids, positions)
    diff = (logits - expected_logits).abs().max().item()
    agreement = (logits.argmax(-1) == expected_logits.argmax(-1)).float().mean().item()
    logger.info("prompt | tokens | max logit diff | worst layer diff | argmax agreement")
    logger.info("%s | %d | %.9g | %.9g | %.6f", name, len(ids), diff, max(diffs), agreement)
    layer_report = ", ".join(f"L{i}={d:.3g}" for i, d in enumerate(diffs))
    assert diff <= LOGIT_ATOL, f"{name}: max logit diff {diff:.3g}; per-layer: {layer_report}"
    assert agreement == 1.0, f"{name}: argmax agreement {agreement:.4f}; per-layer: {layer_report}"


@pytest.mark.parametrize("name", ALL_PROMPTS)
def test_greedy_parity(name, tokenizer, qwen_weights, qwen_config, hf_qwen, stop_ids):
    ids = tokenizer.encode(ALL_PROMPTS[name])
    assert greedy_generate(qwen_weights, qwen_config, ids, 50, stop_ids) == hf_greedy(
        hf_qwen, ids, 50, stop_ids
    )
