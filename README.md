# llm-inference-engine

[![ci](https://github.com/mengtobby/llm-inference-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/mengtobby/llm-inference-engine/actions/workflows/ci.yml)

A small LLM inference engine built from scratch: a hand-written transformer forward pass on real
weights, then the techniques that production servers (vLLM, TensorRT-LLM, SGLang) rely on: KV
caching, continuous batching, paged KV memory, a custom Triton attention kernel, and prefix
caching. Each one is measured against a baseline and proven not to change the model's answers,
and at the end the whole engine reproduces Hugging Face's output token for token.

Model: **Qwen2.5-0.5B-Instruct** (494M parameters). Package: `minivllm`.

**New here? Read [START_HERE.md](START_HERE.md)**: the project in one page, and exactly which
files to read in which order.

## Results (laptop CPU, fp32)

| Phase | What it adds | Result |
|---|---|---|
| 1 | Hand-written forward pass (RMSNorm, RoPE, grouped-query attention, SwiGLU) | Matches Hugging Face: same top token at every position, identical 50-token greedy text, max logit difference 1.5e-4 (bar 1e-3, derived in D-012) |
| 2 | KV cache + sampling (temperature, top-k, top-p, seeded) | Each new token a flat ~62 ms regardless of length; 2.8× / 6.9× / 14.9× faster requests at 16 / 128 / 512-token prompts (27× per token at 512) |
| 3 | Continuous batching, OpenAI-compatible streaming server, load generator | 3.7× tokens/s at batch 16 (16.6 → 61.9); 3.5× through the server with 16 users; continuous 1.2× static; batched answers identical to unbatched |
| 4 | Paged KV cache: block pool, block tables, on-demand allocation, preemption by recomputation | Same memory, real chat answers: cache memory used 50% → 95%, requests per step 4.7 → 8.2, 43% fewer steps, 1.3–1.5× tokens/s; half the memory paged beat full memory reserved; identical answers after 27 preemptions |
| 5 | Batched decode attention (CPU) and a Triton paged-attention kernel (GPU), profiled | Batch-16 decode step 1.9× faster (median of paired ratios; median times 416 → 247 ms), 1.41× end to end, operator calls 50,264 → 8,392; kernel matches the reference at Qwen's real shapes in Triton's interpreter (GPU timing pending) |
| 6 | Prefix caching: chained SHA-256 block hashes, reference-counted shared blocks, lazy eviction | 320-token shared system prompt: 86% less prompt compute, mean time to first token 18.4 → 4.5 s (all at once) and 1.63 → 0.31 s (staggered); identical answers |
| 7 | Comparison with Hugging Face `transformers` | All four systems produce the same 3,700 tokens; one at a time a tie (1.02×); the engine 4.56× HF one at a time; mean finish 31 s vs 56 s for HF's static batch |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="benchmarks/results/plots/phase7_systems-dark.png">
  <img alt="Same 24 chat requests through four systems: tokens per second and mean time until each answer is complete" src="benchmarks/results/plots/phase7_systems.png">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="benchmarks/results/plots/phase4_memory-dark.png">
  <img alt="Paged KV cache: memory held vs used, and requests served at once, reserved vs on demand" src="benchmarks/results/plots/phase4_memory.png">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="benchmarks/results/plots/phase5_decode-dark.png">
  <img alt="One decode step, per-request loop vs batched attention, by number of requests" src="benchmarks/results/plots/phase5_decode.png">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="benchmarks/results/plots/phase6_prefix-dark.png">
  <img alt="Prefix caching off vs on: prompt tokens computed and time to first token" src="benchmarks/results/plots/phase6_prefix.png">
</picture>

Details: [Phase 2](benchmarks/results/phase2.md), [Phase 3](benchmarks/results/phase3.md),
[Phase 4](benchmarks/results/phase4.md), [Phase 5](benchmarks/results/phase5.md),
[Phase 6](benchmarks/results/phase6.md), [Phase 7](benchmarks/results/phase7.md) results.
GPU and vLLM measurements are pending a rented GPU; the exact procedure is in
[docs/gpu.md](docs/gpu.md).

## Learn how it works

- **[The project report](docs/report.md)**: the whole project in a 15-minute read.
- **[The course](docs/lesson/README.md)**: everything in Phases 1–7 from zero, in 13 chapters
  (foundations, the forward pass, proving correctness, memory vs compute, KV cache and sampling,
  batching and scheduling, the server and its metrics, the paged KV cache, the attention kernel,
  prefix caching, the comparison, a rebuild guide, interview preparation) plus a glossary.
- [docs/overview.md](docs/overview.md): a one-page map that follows one request through the system.
- [docs/phase1.md](docs/phase1.md), [phase2.md](docs/phase2.md), [phase3.md](docs/phase3.md),
  [phase4.md](docs/phase4.md), [phase5.md](docs/phase5.md), [phase6.md](docs/phase6.md),
  [phase7.md](docs/phase7.md): per-phase reports with full measurements, limitations and
  interview questions.
- [DECISIONS.md](DECISIONS.md): every design decision (D-001 to D-049) with alternatives,
  trade-offs and reasons.
- [docs/gpu.md](docs/gpu.md): how to run the GPU and vLLM measurements.

## Quickstart

```bash
uv sync                                         # Python 3.12 + dependencies (CPU PyTorch on Windows)

# Stream one answer in the terminal (downloads the model, ~1 GB, on first run)
uv run python -m minivllm.generate "Explain a KV cache in one paragraph."

# Serve many users: OpenAI-style /v1/completions with streaming, on 127.0.0.1:8000
# (--attention loop|batched|triton, --enable-prefix-caching)
uv run python -m minivllm.server --enable-prefix-caching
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
Phase 6: prefix_cache.py (shared prompt blocks)   Phase 5: decode_attention.py, kernels/paged_attention.py
Phase 4: block_manager.py, paged_cache.py      Phase 3 reference: batch_model.py
Phase 2: kv_cache.py, generation.py      Phase 1: model.py, layers.py, weights.py, config.py, tokenizer.py
```

| Path | Contents |
|---|---|
| `src/minivllm/` | the engine (one module per concern; see [the file map](docs/overview.md#6-file-map)) |
| `tests/` | 355 tests: each module against a trusted reference (Hugging Face, then the previous phase) |
| `benchmarks/` | scripts that write `benchmarks/results/` ([how they're run](benchmarks/README.md)) |
| `docs/` | the project report, the course, the overview, the per-phase reports and the GPU procedure |

## Roadmap

| Phase | Build | Proof | Status |
|-------|-------|-------|--------|
| 1 | Forward pass on real weights | Logits match Hugging Face | Done |
| 2 | KV cache + sampling | Speedup vs. no cache | Done |
| 3 | Continuous batching, streaming server, load generator | Tokens/s, TTFT and latency percentiles under load | Done (CPU) |
| 4 | Paged KV cache: block allocator, block tables, preemption | Memory use and concurrent requests, reserved vs on demand | Done (CPU) |
| 5 | Triton paged-attention decode kernel, profiled | Matches reference; profile shows where time goes | Done (CPU: batched path measured, kernel proven in the interpreter; GPU timing pending) |
| 6 | Prefix caching (shared prompt blocks) | Speedup on requests sharing a system prompt | Done (CPU) |
| 7 | Benchmarks vs. HF and vLLM, plots, write-up | This repo | Done for HF (CPU); vLLM pending a GPU ([procedure](docs/gpu.md)) |

Background reading: the vLLM / PagedAttention paper (Kwon et al., 2023), the Orca paper on
iteration-level scheduling (Yu et al., 2022), FlashAttention (Dao et al., 2022), and the online
softmax (Milakov & Gimelshein, 2018).

## How this project is run

All code is AI-written. Every design choice is written up (what was chosen, the alternatives, the
trade-offs, and the theory behind it) and approved before work goes further. Approved decisions
are recorded in [DECISIONS.md](DECISIONS.md). Phases 3–7's decisions were delegated to the AI and
are marked for review after the fact.

## Development

```bash
uv sync
uv run ruff check src tests benchmarks
uv run pytest -q --cov                     # real-model tests skip unless the weights are present
uv run pytest -m model                     # real-model checks (~10 min on CPU; downloads ~1 GB once)
uv sync --group bench                      # matplotlib, for benchmarks/make_plots.py
```

Set `UV_PROJECT_ENVIRONMENT` to keep the virtual environment outside a synced folder (e.g. OneDrive).

To run the real-model tests from a manual download, set `MINIVLLM_MODEL_DIR` to a folder that
contains `config.json`, `generation_config.json`, `model.safetensors`, `tokenizer.json` and
`tokenizer_config.json`.

## License

MIT, see [LICENSE](LICENSE).
