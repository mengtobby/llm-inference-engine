# llm-inference-engine

[![ci](https://github.com/mengtobby/llm-inference-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/mengtobby/llm-inference-engine/actions/workflows/ci.yml)

A small LLM inference engine built from scratch: a hand-written transformer forward pass on real
weights, then the techniques that production servers (vLLM, TensorRT-LLM, SGLang) rely on: KV
caching, continuous batching, paged KV memory, a custom Triton attention kernel, and prefix
caching. Each one is measured against a baseline and proven not to change the model's answers.

Model: **Qwen2.5-0.5B-Instruct** (494M parameters). Package: `minivllm`.

## Results so far (laptop CPU, fp32)

| Phase | What it adds | Result |
|---|---|---|
| 1 | Hand-written forward pass (RMSNorm, RoPE, grouped-query attention, SwiGLU) | Matches Hugging Face: same top token at every position, identical 50-token greedy text, max logit difference 1.5e-4 (bar 1e-3, derived in D-012) |
| 2 | KV cache + sampling (temperature, top-k, top-p, seeded) | Each new token a flat ~62 ms regardless of length; 2.8× / 6.9× / 14.9× faster requests at 16 / 128 / 512-token prompts (27× per token at 512) |
| 3 | Continuous batching, OpenAI-compatible streaming server, load generator | 3.7× tokens/s at batch 16 (16.6 → 61.9); 3.5× through the server with 16 users; continuous 1.2× static; batched answers identical to unbatched |
| 4 | Paged KV cache: block pool, block tables, on-demand allocation, preemption by recomputation | Same memory, real chat answers: cache memory used 50% → 95%, requests per step 4.7 → 8.2, 43% fewer steps, 1.3–1.5× tokens/s; half the memory paged beat full memory reserved; identical answers after 27 preemptions |

Details: [Phase 2 results](benchmarks/results/phase2.md), [Phase 3 results](benchmarks/results/phase3.md),
[Phase 4 results](benchmarks/results/phase4.md).

## Learn how it works

- **[The course](docs/lesson/README.md)**: everything in Phases 1–4 from zero, in 10 chapters
  (foundations, the forward pass, proving correctness, memory vs compute, KV cache and sampling,
  batching and scheduling, the server and its metrics, the paged KV cache, a rebuild guide,
  interview preparation) plus a glossary.
- [docs/overview.md](docs/overview.md): a one-page map that follows one request through the system.
- [docs/phase1.md](docs/phase1.md), [phase2.md](docs/phase2.md), [phase3.md](docs/phase3.md),
  [phase4.md](docs/phase4.md): per-phase
  reports with full measurements, limitations and interview questions.
- [DECISIONS.md](DECISIONS.md): every design decision (D-001 to D-033) with alternatives,
  trade-offs and reasons.

## Quickstart

```bash
uv sync                                         # Python 3.12 + dependencies (CPU PyTorch on Windows)

# Stream one answer in the terminal (downloads the model, ~1 GB, on first run)
uv run python -m minivllm.generate "Explain a KV cache in one paragraph."

# Serve many users: OpenAI-style /v1/completions with streaming, on 127.0.0.1:8000
uv run python -m minivllm.server
curl -N http://127.0.0.1:8000/v1/completions -H "Content-Type: application/json" \
  -d '{"prompt": "The capital of France is", "max_tokens": 20, "temperature": 0, "stream": true}'

# Measure it with 8 simulated users
uv run python -m minivllm.loadgen --url http://127.0.0.1:8000 --num-requests 32 \
  --prompt-len 64 --max-tokens 32 --concurrency 8
```

## How it fits together

```
HTTP ─▶ server.py (FastAPI, SSE) ─▶ AsyncEngine ─▶ LLMEngine.step():   scheduler.py   who runs, how many tokens, which blocks
                                                                       paged_model.py one pass for all requests over the block pool
                                                                       sampling.py    each request's own dice
Phase 4: block_manager.py, paged_cache.py      Phase 3 reference: batch_model.py
Phase 2: kv_cache.py, generation.py      Phase 1: model.py, layers.py, weights.py, config.py, tokenizer.py
```

| Path | Contents |
|---|---|
| `src/minivllm/` | the engine (one module per concern; see [the file map](docs/overview.md#6-file-map)) |
| `tests/` | 241 tests: each module against a trusted reference (Hugging Face, then the previous phase) |
| `benchmarks/` | scripts that write `benchmarks/results/` ([how they're run](benchmarks/README.md)) |
| `docs/` | the course, the overview and the per-phase reports |

## Roadmap

| Phase | Build | Proof | Status |
|-------|-------|-------|--------|
| 1 | Forward pass on real weights | Logits match Hugging Face | Done |
| 2 | KV cache + sampling | Speedup vs. no cache | Done |
| 3 | Continuous batching, streaming server, load generator | Tokens/s, TTFT and latency percentiles under load | Done (CPU) |
| 4 | Paged KV cache: block allocator, block tables, preemption | Memory use and concurrent requests, reserved vs on demand | Done (CPU) |
| 5 | Triton paged-attention decode kernel, profiled | Matches reference; profile shows where time goes | Next (needs a GPU) |
| 6 | Prefix caching (shared prompt blocks) | Speedup on requests sharing a system prompt | |
| 7 | Benchmarks vs. HF and vLLM, plots, write-up | This repo | |

Background reading: the vLLM / PagedAttention paper (Kwon et al., 2023), the Orca paper on
iteration-level scheduling (Yu et al., 2022), and FlashAttention (Dao et al., 2022).

## How this project is run

All code is AI-written. Every design choice is written up (what was chosen, the alternatives, the
trade-offs, and the theory behind it) and approved before work goes further. Approved decisions
are recorded in [DECISIONS.md](DECISIONS.md). Phases 3 and 4's decisions were delegated to the AI and
are marked for review after the fact.

## Development

```bash
uv sync
uv run ruff check src tests benchmarks
uv run pytest -q --cov                     # real-model tests skip unless the weights are present
uv run pytest -m model                     # real-model checks (~10 min on CPU; downloads ~1 GB once)
```

Set `UV_PROJECT_ENVIRONMENT` to keep the virtual environment outside a synced folder (e.g. OneDrive).

To run the real-model tests from a manual download, set `MINIVLLM_MODEL_DIR` to a folder that
contains `config.json`, `generation_config.json`, `model.safetensors`, `tokenizer.json` and
`tokenizer_config.json`.

## License

MIT, see [LICENSE](LICENSE).
