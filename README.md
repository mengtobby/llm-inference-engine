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

Phase 0: repository set up. No code yet.
