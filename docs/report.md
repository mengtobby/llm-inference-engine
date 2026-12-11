# minivllm: project report

A 15-minute read for someone evaluating the project: what was built, why each part exists, the
evidence that it is correct, the measured results, how it was built, and what it doesn't do.
Everything links to the deeper material: per-phase reports ([phase1](phase1.md) …
[phase7](phase7.md)), the [course](lesson/README.md) (13 chapters, from zero) and
[DECISIONS.md](../DECISIONS.md) (49 decision records).

---

## 1. What this is

**minivllm** is a small LLM inference engine written from scratch in Python and PyTorch for one
real model, **Qwen2.5-0.5B-Instruct** (494M parameters, 24 layers, grouped-query attention). It
starts from a hand-written transformer forward pass on the downloaded weights and adds, one phase
at a time, the techniques production servers such as vLLM rely on:

| Phase | Adds | Main files |
|---|---|---|
| 1 | Forward pass: RMSNorm, RoPE, grouped-query attention, SwiGLU, tied embeddings | `layers.py`, `model.py`, `weights.py` |
| 2 | KV cache, sampling (temperature, top-k, top-p, seeded) | `kv_cache.py`, `sampling.py`, `generation.py` |
| 3 | Continuous batching, chunked prefill, an OpenAI-compatible streaming server, a load generator | `scheduler.py`, `engine.py`, `server.py`, `loadgen.py` |
| 4 | Paged KV cache: block pool, block tables, on-demand allocation, preemption by recomputation | `block_manager.py`, `paged_cache.py`, `paged_model.py` |
| 5 | Batched decode attention (CPU) and a Triton paged-attention kernel (GPU), profiled | `decode_attention.py`, `kernels/paged_attention.py` |
| 6 | Prefix caching: chained block hashes, reference-counted shared blocks, lazy eviction | `prefix_cache.py` |
| 7 | Comparison with Hugging Face `transformers`; plots; this report | `compare_bench.py`, `benchmarks/hf_baseline.py` |

Every phase is **measured against a baseline** and **proven not to change the model's answers**.
All of it ran on a laptop CPU in fp32 (no GPU available); the GPU measurements are a written
procedure ([gpu.md](gpu.md)) waiting for a rented machine.

The engine uses no inference library: `transformers` appears only in tests and in the Phase 7
baseline, as the reference to check against.

---

## 2. The premise: generation is limited by memory, not math

Producing one token means running the whole model once, which reads every weight: about 2 GB in
fp32. The arithmetic is about 2 × 494M ≈ 1 GFLOP. This laptop does ~299 GFLOP/s but reads memory
at ~46 GB/s, so one token's floor is ~43 ms of reading and ~3.3 ms of math. Measured: **62 ms for
1 token, 108 ms for 16 tokens in the same pass.** The weight read dominates, and it can be
shared.

Almost every design choice follows from that one fact:

- **Don't recompute the past** (Phase 2): keep each token's keys and values (the KV cache) so a
  new token costs one pass over one token.
- **Share the weight read among many requests** (Phase 3): batch them, and re-decide the batch
  every step so nobody waits for the longest answer.
- **Fit more requests in memory** (Phase 4): the KV cache, not the weights, limits how many
  requests can run at once, so stop reserving worst-case space.
- **Remove per-request overhead** (Phase 5): once the batch is large, the per-request attention
  calls are what's left.
- **Don't recompute what others already computed** (Phase 6): shared prompt starts.

---

## 3. How it fits together

```
HTTP ─▶ server.py (FastAPI, Server-Sent Events) ─▶ AsyncEngine (worker thread)
                                                        │ between steps: add / abort
                                                        ▼
                         LLMEngine.step():  1. scheduler.schedule()   who runs, how many tokens, which blocks
                                                (prefix lookup, chunked prefill, preemption)
                                            2. forward_paged()        one pass for every request over the block pool
                                                decode rows → batched attention or Triton kernel
                                                prompt chunks → gather + Phase 1 attention
                                            3. sample per request     each request's own seeded generator
                                            4. finish or continue     free / release blocks
```

A request's keys and values live in 16-token **blocks** in one shared pool; its **block table**
lists them in order, and position `p` lives at slot `table[p // 16] × 16 + p % 16`. Blocks are
taken as tokens are written. When the pool runs out, the youngest request is **preempted** (its
blocks freed, its text kept) and later recomputed. With prefix caching on, full blocks are
fingerprinted with a chained SHA-256, and a newcomer whose prompt starts like an earlier one puts
the existing blocks into its own table.

A walkthrough of one request through every file: [overview.md](overview.md).

---

## 4. Evidence that it is correct

**A chain of references.** Nothing is trusted because it looks right:

| Checked | Against | How |
|---|---|---|
| Phase 1 forward pass | Hugging Face | layer by layer on random tiny models (every push) and the real model: same top token at every position, identical 50-token greedy text, max logit difference 1.5e-4 |
| Phase 2 cached generation | Phase 1 without a cache | identical tokens, greedy and seeded sampling |
| Phase 3 engine | Phase 2, one request at a time | identical tokens for every batch size, budget, chunking and policy |
| Phase 4 paged pass | Phase 3 (scattered block tables) and Phase 2 | logits within 1e-5; identical tokens, including after 27 preemptions |
| Phase 5 batched path and kernel | Phase 4's loop | within 1e-5 at many shapes; identical tokens through the engine; one real-model 24-layer step through the kernel within 1e-3 |
| Phase 6 shared blocks | caching off (Phase 2) | identical tokens, including preemption with shared blocks |
| **The whole engine** | **Hugging Face `generate()`** | **identical 3,700 tokens on 24 real chat requests** |

**The tolerance is derived, not guessed.** fp32 has about 7 significant digits; Qwen's hidden
activations reach about 1,700, so rounding differences near 1e-4 are expected after 24 layers.
The bar was set at 1e-3 from that reasoning (D-012), and the chosen tokens must match exactly.

**The tests are tested.** For the Triton kernel, two realistic bugs were introduced by hand:
deleting the online-softmax rescale, and reading block `b` instead of `table[b]`. Each made 10 of
the 17 kernel tests fail; the 7 survivors (5 validation tests and 2 tests that check Triton isn't imported unless asked for) never reach the arithmetic.
In Phase 4, the reviewer showed that breaking two scheduler rules kept the old tests green, and
new tests were added that catch both.

**Totals:** 324 fast tests (run in CI on every push, 96% coverage) and 31 real-model tests (run
locally; about 10 minutes on the CPU).

---

## 5. Results (laptop CPU, fp32, 8 threads)

Raw data for each phase is in [benchmarks/results/](../benchmarks/results/), as JSON and
Markdown, with the machine details. This laptop's speed drifts up to 2× between runs, so
conclusions rest on deterministic counts (steps, tokens computed) and on ratios measured within
one run, in alternating or round-robin order.

### Phases 1–3: the foundations

- **KV cache**: each new token a flat ~62 ms at any length; whole requests 2.8× / 6.9× / 14.9×
  faster at 16 / 128 / 512-token prompts (27× per generated token at 512). The whole-request gain
  is smaller because prefill is unchanged (Amdahl's law).
- **Batching**: 16.6 → 61.9 tokens/s at 16 requests (3.7×); through the HTTP server with 16
  users, 3.5×. Each user's words arrive slower (time per output token 63 → 239 ms): batching
  trades individual speed for total throughput.
- **Continuous vs static batching** on mixed lengths: 1.2× throughput, 17% lower mean latency.

### Phase 4: paged memory

24 real chat questions (answers 8 to 256 tokens), the same 2,048-slot memory:

| | Reserve worst case | Paged, on demand |
|---|---|---|
| Held memory actually used | 50% | **95%** |
| Requests running per step | 4.7 | **8.2** |
| Steps to finish | 776 | **446** |
| Tokens/s | 1× | **1.3–1.5×** |

Half the memory, paged, still beat the full memory reserved.

![Paged KV cache: the same memory serves more requests](../benchmarks/results/plots/phase4_memory.png)

### Phase 5: attention for everyone at once

| | Per-request loop | Batched |
|---|---|---|
| One decode step, 16 requests, 256-token histories (median times; speedup = median of paired ratios) | 416 ms | **247 ms (1.9×)** |
| Operator calls in that step | 50,264 | **8,392** |
| Whole chat workload | 33.3 tokens/s | **47.1 tokens/s (1.41×)** |

After batching, the step is dominated by the weight multiplies, as the memory-bound argument
predicts. The Triton kernel is correct in Triton's interpreter; its speed needs a GPU.

![One decode step: per-request loop vs batched attention](../benchmarks/results/plots/phase5_decode.png)

### Phase 6: prefix caching

A 320-token system prompt in front of each of 24 questions:

| | Caching off | Caching on |
|---|---|---|
| Prompt tokens computed | 8,184 | **1,144 (−86%)** |
| Mean time to first token, all arrive at once | 18.4 s | **4.5 s** |
| Mean time to first token, one arrival every 2 steps | 1.63 s | **0.31 s** |
| Outputs | – | identical |

With almost nothing shared, caching costs nothing measurable.

![Prefix caching: shared prompt blocks are computed once](../benchmarks/results/plots/phase6_prefix.png)

### Phase 7: against Hugging Face

| System | Tokens/s | vs HF one at a time | Mean finish |
|---|---|---|---|
| HF one at a time | 15.1 | 1.00× | 84 s |
| minivllm one at a time | 15.5 | 1.02× | 84 s |
| HF static batch (all 24) | 66.5 | 4.40× | 56 s |
| **minivllm engine (≤ 16 running)** | **69.0** | **4.56×** | **31 s** |

All four produced the same 3,700 tokens. One at a time, the engine ties the standard library
(both are bound by the weight read). Batched, throughput is similar to HF's static batch, but
continuous batching lets short answers finish early: mean 31 s instead of 56 s. Caveats: HF's
batch was larger than the engine's 16-seat cap (favoring HF on throughput), and everyone arriving
at once is static batching's best case.

![Same 24 chat requests, four ways to serve them](../benchmarks/results/plots/phase7_systems.png)

---

## 6. How it was built

**AI-native, decision-first.** All code was written by AI (Claude planning and reviewing, Codex
writing much of it through a plan → parallel build → blind review pipeline). The project owner
wrote no code; the owner's role was the engineering decisions. Every design choice is a record in
DECISIONS.md: context, the options, the trade-offs, the theory and the reason. Phases 1 and 2's 18
decisions were approved one by one before anything was built; Phases 3–7 (D-019 to D-049) were
delegated and are marked "pending review".

**Tests first, against a reference.** Each module's tests compare it with something already
trusted (section 4), and CI runs the fast suite, lint and an 80% coverage gate on every push.

**Independent review caught real problems.** Each phase's change was reviewed by a fresh agent
with no context but the diff and the plan. Examples of what that found:

- *Phase 4:* two scheduler rules (no admission after a preemption; the victim goes to the front)
  could be broken without failing any test. Tests were added.
- *Phase 5:* the kernel took its strides as compile-time constants. The block table grows during
  serving, so on a GPU the kernel would have **recompiled** again and again. No CPU test can see
  that; reading the code did.
- *Phase 6:* the review **blocked** the merge: the code was right, but no test combined prefix
  caching with preemption. The second round's reviewer ran 3,200 random simulations (~12,000
  preemptions) checking every read; no violations.
- *Phase 7:* the engine's setup was being timed as if it were serving.

---

## 7. Limitations (stated up front)

- **CPU, fp32, one machine.** No GPU numbers, no bf16. On a GPU the ratios change (decode is
  bandwidth-bound and kernel launches cost more).
- **The Triton kernel's speed is unmeasured.** It is proven correct at Qwen's real shapes in the
  interpreter.
- **No vLLM comparison yet.** vLLM needs Linux and a GPU; the procedure is written.
- **Prompt chunks still use the per-request gather and loop** (no paged prefill kernel); the CPU
  batched path pads to the longest history.
- **Scheduling is first come, first served**; preemption is recompute-only, youngest first.
- **Prefix caching** shares whole blocks only, misses identical prompts admitted in the same
  step, has no cache-aware scheduling, and is off by default.
- **Server**: completions endpoint only (no chat endpoint), no authentication or rate limiting;
  it binds to localhost by default.

---

## 8. What a GPU run would add

[gpu.md](gpu.md) is the step-by-step procedure: rerun the benchmarks of Phases 3–7 with
`--device cuda`, time the Triton kernel against the batched path, and drive minivllm's server and
`vllm serve` (same model, fp32) with the same load generator at 1, 4 and 16 requests per second.
Predictions written down beforehand: the batched path gains more than on the CPU; the kernel beats
it on long or uneven histories; vLLM wins overall, and the interesting part is where (time to first
token under load measures scheduling; time per output token measures kernels).

---

## 9. Reproduce it

```bash
uv sync                                               # Python 3.12, CPU PyTorch on Windows
uv run pytest -q                                      # fast suite (+ real-model tests if weights present)
uv run python -m minivllm.server --enable-prefix-caching
uv run python benchmarks/run_phase4.py --threads 8    # likewise run_phase2/3/5/6/7.py
uv sync --group bench && uv run python benchmarks/make_plots.py
```

Further reading: the vLLM / PagedAttention paper (Kwon et al., 2023), Orca on iteration-level
scheduling (Yu et al., 2022), FlashAttention (Dao et al., 2022), and the online softmax (Milakov &
Gimelshein, 2018).
