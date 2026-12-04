# llm-inference-engine

[![ci](https://github.com/mengtobby/llm-inference-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/mengtobby/llm-inference-engine/actions/workflows/ci.yml)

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
Phase 3's decisions were delegated to the AI and are marked for review after the fact.

## Status

**Phase 3 (continuous batching + streaming server) is complete, on CPU.** Many requests share each
forward pass (one weight read, many tokens), and the batch is re-decided every step. Same 16
requests: 16.6 → 61.9 output tokens/s at batch size 16 (3.7×); through the HTTP server with 16
concurrent users 3.5×, at the cost of each user's tokens arriving 3.8× slower. Continuous beats
static batching by 1.2× throughput and 17% lower mean latency on mixed answer lengths. Every
batched answer is identical, token for token, to serving the request alone. An OpenAI-compatible
streaming server and a load generator:

```bash
python -m minivllm.server                  # http://127.0.0.1:8000/v1/completions
python -m minivllm.loadgen --url http://127.0.0.1:8000 --num-requests 32 --prompt-len 64   --max-tokens 32 --concurrency 8
```

**Phase 2 (KV cache + sampling) is complete.** With the cache, each new token costs a flat ~62 ms
on a laptop CPU regardless of text length (the cost of reading the weights once); without it,
cost grows with the text. Whole-request speedup: 2.8× (16-token prompt), 6.9× (128), 14.9× (512),
27× per output token at 512. Cached output is identical to the no-cache path and to Hugging Face,
token for token. Sampling (temperature, top-k, top-p, seeded) and a streaming demo:

```bash
python -m minivllm.generate "Explain a KV cache in one paragraph."
```

**Phase 1 (forward pass) is complete.** The hand-written forward pass matches Hugging Face on the
real weights (same top token everywhere, identical 50-token greedy output, max logit difference
1.5e-4 within the 1e-3 bar derived in D-012).

How the pieces fit together, following one request through the whole system:
[docs/overview.md](docs/overview.md). Plain-language explanations of each phase with
measurements, limitations and likely interview questions: [docs/phase1.md](docs/phase1.md),
[docs/phase2.md](docs/phase2.md), [docs/phase3.md](docs/phase3.md). Benchmark results:
[phase 2](benchmarks/results/phase2.md), [phase 3](benchmarks/results/phase3.md).

## Development

```bash
uv sync                                    # Python 3.12 + dependencies (CPU PyTorch on Windows)
uv run ruff check src tests
uv run pytest -q --cov                     # real-model tests skip unless the weights are present
uv run pytest -m model                     # real-model checks (~10 min on CPU; downloads ~1 GB once)
```

Set `UV_PROJECT_ENVIRONMENT` to keep the virtual environment outside a synced folder (e.g. OneDrive).

To run the real-model tests from a manual download, set `MINIVLLM_MODEL_DIR` to a folder that
contains `config.json`, `generation_config.json`, `model.safetensors`, `tokenizer.json` and
`tokenizer_config.json`.

## License

MIT, see [LICENSE](LICENSE).
