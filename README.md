# llm-inference-engine

A small LLM inference engine built from scratch: a hand-written transformer forward pass on real
weights, then the techniques that production servers (vLLM, TensorRT-LLM, SGLang) rely on: KV
caching, continuous batching, paged KV memory, a custom Triton attention kernel, and prefix caching.
Each one is measured against a baseline.

## Roadmap

| Phase | Build | Proof |
|-------|-------|-------|
| 1 | Forward pass for a small open model (RMSNorm, RoPE, grouped-query attention, SwiGLU) on real weights | Logits match Hugging Face |
| 2 | KV cache + sampling | Speedup vs. no cache |
| 3 | Continuous batching: request queue, prefill/decode scheduler, FastAPI streaming endpoint, load generator | Tokens/sec and time-to-first-token under load |
| 4 | Paged KV cache: block allocator, block tables | Memory per request and max concurrent users, before/after |
| 5 | Triton paged-attention decode kernel, profiled | Matches reference; profile shows where time goes |
| 6 | Prefix caching (shared prompt blocks) | Speedup on requests sharing a system prompt |
| 7 | Benchmarks vs. HF and vLLM, plots, write-up | This repo |

Background reading: the vLLM / PagedAttention paper (Kwon et al., 2023), the Orca paper on
iteration-level scheduling (Yu et al., 2022), and FlashAttention (Dao et al., 2022).

## How this project is run

All code is AI-written. Every design choice is written up (what was chosen, the alternatives, the
trade-offs, and the theory behind it) and approved before work goes further. Approved decisions
are recorded in [DECISIONS.md](DECISIONS.md).

## Status

**Phase 1 (forward pass) is complete.** Our hand-written forward pass for Qwen2.5-0.5B-Instruct
matches Hugging Face on the real weights, on five test prompts (1 to 494 tokens):

- the same top token at every position;
- identical 50-token greedy generations;
- max logit difference 1.5e-4, within the 1e-3 bar derived in D-012 (scores are ~10–30).

Deliberately switching RoPE to the wrong layout makes logits differ by ~2 and fails 8 tests.

## Development

```bash
# uv keeps the environment outside OneDrive
export UV_PROJECT_ENVIRONMENT=C:/Users/mengt/.venvs/minivllm   # PowerShell: $env:UV_PROJECT_ENVIRONMENT=...
uv sync
uv run ruff check src tests && uv run pytest -q --cov
```

To run the real-model tests from a manual download, set `MINIVLLM_MODEL_DIR` to a folder that
contains `config.json`, `generation_config.json`, `model.safetensors`, `tokenizer.json` and
`tokenizer_config.json`.
