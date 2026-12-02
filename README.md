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

## Status

**Phase 1 (forward pass) is complete.** Our hand-written forward pass for Qwen2.5-0.5B-Instruct
matches Hugging Face on the real weights, on five test prompts (1 to 494 tokens):

- the same top token at every position;
- identical 50-token greedy generations;
- max logit difference 1.5e-4, within the 1e-3 bar derived in D-012 (scores are ~10–30).

Deliberately switching RoPE to the wrong layout makes logits differ by ~2 and fails 8 tests.

**[docs/phase1.md](docs/phase1.md)** explains Phase 1 end to end: what each part of the model does,
why our numbers differ from Hugging Face's in the 4th decimal, how fast it is and why
(memory-bound vs. compute-bound, measured), known limitations, and likely interview questions.

## Development

```bash
uv sync                                    # Python 3.12 + dependencies (CPU PyTorch on Windows)
uv run ruff check src tests
uv run pytest -q --cov                     # real-model tests skip unless the weights are present
uv run pytest -m model                     # real-model checks (~10 min on CPU; downloads ~1 GB once)
```

Set `UV_PROJECT_ENVIRONMENT` to keep the virtual environment outside a synced folder (e.g. OneDrive).
```

To run the real-model tests from a manual download, set `MINIVLLM_MODEL_DIR` to a folder that
contains `config.json`, `generation_config.json`, `model.safetensors`, `tokenizer.json` and
`tokenizer_config.json`.

## License

MIT, see [LICENSE](LICENSE).
