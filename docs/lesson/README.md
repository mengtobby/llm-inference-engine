# The minivllm course: everything in Phases 1–7, from zero

This course teaches everything this project built: the theory, every design choice, the
code line by line, the measurements, how correctness was proven, and how to explain or rebuild it
in an interview. It assumes you can read basic Python and nothing else. Every term is defined the
first time it appears, and again in the [glossary](glossary.md).

## How to use it

For the shortest route through everything (including which files you can skip), see
[START_HERE.md](../../START_HERE.md). Read the chapters in order. Each one builds on the one before. After each chapter, do its
"Check yourself" questions *without looking*, then check the answers at the bottom. If you can
answer them all out loud, you own that chapter.

| # | Chapter | What you will be able to do afterwards | Time |
|---|---|---|---|
| 1 | [Foundations](01-foundations.md) | Explain what an LLM computes, what tokens, vectors, matrices, logits and softmax are, and how a computer stores numbers | 45 min |
| 2 | [The forward pass (Phase 1)](02-forward-pass.md) | Walk through every operation of Qwen2.5 with exact shapes, and point to the code for each | 90 min |
| 3 | [Proving it is correct](03-proving-correctness.md) | Explain oracle testing, tiny random models, tolerances from floating-point theory, mutation and profiler tests | 45 min |
| 4 | [Speed: memory vs compute](04-speed-and-hardware.md) | Derive the memory floor, the compute floor, arithmetic intensity and the crossover point on a whiteboard | 45 min |
| 5 | [KV cache and sampling (Phase 2)](05-kv-cache-and-sampling.md) | Explain prefill vs decode, the cache layout and its memory cost, and temperature/top-k/top-p with a worked example | 75 min |
| 6 | [Batching, scheduler, engine (Phase 3)](06-batching-scheduler-engine.md) | Explain continuous batching, trace the scheduler step by step, walk through `forward_batch` and `LLMEngine.step` | 90 min |
| 7 | [The server and measuring it (Phase 3)](07-server-and-measurement.md) | Explain the async bridge, SSE streaming, disconnects, TTFT/TPOT/ITL/percentiles, closed vs open loop, and read every Phase 3 number | 75 min |
| 8 | [The paged KV cache (Phase 4)](08-paged-kv-cache.md) | Explain why reserved memory is wasted, blocks and block tables, the slot formula, preemption by recomputation and why it can't deadlock; trace it; read every Phase 4 number | 90 min |
| 9 | [A paged-attention kernel (Phase 5)](09-paged-attention-kernel.md) | Explain how a GPU runs code, Triton, the online softmax (by hand), every line of the kernel, how a GPU kernel was proven on a CPU, and read the profile | 90 min |
| 10 | [Prefix caching (Phase 6)](10-prefix-caching.md) | Explain why reusing another request's K/V is correct, chained hashes, reference counts and eviction, the one-step registration rule; trace it; read every Phase 6 number | 75 min |
| 11 | [Against the standard library (Phase 7)](11-comparison-and-results.md) | Explain what makes a comparison fair, read the HF comparison without overclaiming, say what a GPU/vLLM run would add; the whole project in one table | 45 min |
| 12 | [Rebuild it yourself](12-rebuild-it-yourself.md) | Rebuild the engine from an empty folder, in order, with a test at every step | 40 min to read |
| 13 | [Interview preparation](13-interview-prep.md) | Pitch the project in 30 s / 2 min / 10 min; answer ~120 questions; do the whiteboard calculations | 90 min |
| – | [Glossary](glossary.md) | Look up any term | – |

Total: about 15 hours of reading. Plan for four sittings: chapters 1–4, 5–7, 8–10, 11–13.

Already read the Phases 1–4 version? The rebuild and interview chapters were renumbered (now 12
and 13). Read Chapters [9](09-paged-attention-kernel.md), [10](10-prefix-caching.md) and
[11](11-comparison-and-results.md) (new), then steps 19–24 and the last traps of
[Chapter 12](12-rebuild-it-yourself.md), and the parts of [Chapter 13](13-interview-prep.md)
marked *Phase 5*, *Phase 6* and *Phase 7*.

## The whole project on one page

**What it is.** A small version of vLLM (the most widely used open-source LLM server), written
from scratch around the model **Qwen2.5-0.5B-Instruct** (494 million learned numbers). Code
lives in `src/minivllm/`.

**The seven phases, each standing on the one before:**

```
Phase 7  CHECK AGAINST THE WORLD  compare_bench.py ─ benchmarks/hf_baseline.py ─ make_plots.py
           "a blind taste test"     same 24 requests through HF and minivllm: identical tokens
                │ measures, never changes
Phase 6  DON'T REPEAT WORK        prefix_cache.py  (+ scheduler lookup and registration)
           "a shared recipe card"   hash full blocks, share them, evict the least recently used
                │ shares blocks between requests; same attention math
Phase 5  FASTER ATTENTION         decode_attention.py ─ kernels/paged_attention.py
           "one trip to the shelf"  all decode rows in one call; a GPU kernel reads blocks in place
                │ swaps how attention reads the pool; same results
Phase 4  FIT MORE PEOPLE          block_manager.py ─ paged_cache.py ─ paged_model.py  (+ scheduler, engine)
           "one shared notebook"    hand out blocks   one pool of blocks   one pass over the pool
                │ swaps where the cache lives; same attention math
Phase 3  SERVE MANY PEOPLE        server.py ─ AsyncEngine ─ engine.py ─ scheduler.py ─ batch_model.py
           "a restaurant"           HTTP + streaming     step loop     who runs now    many requests, one pass
                │ uses, never changes
Phase 2  ONE ANSWER, EFFICIENTLY  generation.py ─ kv_cache.py ─ sampling.py
           "a notepad and dice"     the loop       remember past work   choose the next token
                │ uses, never changes
Phase 1  ONE PASS OF THE MODEL    model.py ─ layers.py ─ weights.py ─ config.py ─ tokenizer.py
           "the kitchen"            text in → a score for every possible next token
```

**The one fact everything hangs on.** Producing one token requires reading all of the model's
weights from memory (2 GB in fp32), but only about 1 billion arithmetic operations. Memory is
much slower than arithmetic, so the processor mostly *waits*. Every later idea follows from it:

- the **KV cache** (Phase 2) avoids redoing past work, so each new token costs exactly one weight read;
- **batching** (Phase 3) makes that one weight read serve many users at once;
- **paged memory** (Phase 4) hands out cache memory in small blocks as it is actually used, so
  more requests fit in the same memory and share each pass;
- **batched decode attention** (the default) and an optional **Triton kernel** (Phase 5, for
  GPUs) remove the per-request attention loop, and the kernel also removes the gather copy;
- **prefix caching** (Phase 6) skips recomputing prompt text that many requests share;
- a **comparison with Hugging Face** (Phase 7) shows identical answers, equal speed one at a
  time, and what batching and scheduling buy.

**The headline numbers** (laptop CPU, fp32):

| Phase | Result |
|---|---|
| 1 | Matches Hugging Face's official implementation: same top token at every position, identical 50-token text, scores within 0.00015 |
| 2 | Each new token costs a flat ~62 ms however long the text; 14.9× faster whole requests at 512-token prompts (27× per token) |
| 3 | 3.7× more tokens/s at batch 16; 3.5× through the HTTP server with 16 users; continuous batching 1.2× static; answers identical to Phase 2 |
| 4 | Same memory, real chat answers: 50% → 95% of held cache memory actually used, 4.7 → 8.2 requests per step, 43% fewer steps, 1.3–1.5× tokens/s; half the memory paged still beat full memory reserved; answers identical even after 27 preemptions |
| 5 | Batched decode attention: 1.9× faster batch-16 decode step (median of paired timings), 1.41× end to end, 6× fewer operator calls; the Triton kernel matches the reference in Triton's interpreter (GPU speed pending) |
| 6 | Shared 320-token system prompt: 86% less prompt compute, time to first token 18.4 s → 4.5 s (all at once) and 1.6 s → 0.3 s (staggered); identical answers |
| 7 | All four systems (HF and minivllm, one at a time and batched) produce the same 3,700 tokens; minivllm = HF one at a time (1.02×); engine 4.56× HF one at a time, mean finish 31 s vs 56 s for HF's static batch |

**How correctness is chained.** Phase 1 is checked against Hugging Face; Phase 2 against Phase 1;
Phase 3 against Phase 2; Phase 4 against Phases 3 and 2; Phase 5's batched path and kernel against
Phase 4's loop; Phase 6 with caching on against caching off. So every answer is, transitively,
Hugging Face's answer, and Phase 7 closes the loop by checking the whole engine against Hugging
Face directly on 24 real requests (all 3,700 tokens identical).

**How the project is run.** All code is AI-written (Claude plans and reviews, Codex writes much of
it). Every design choice is written up in [DECISIONS.md](../../DECISIONS.md) (D-001 to D-049) with
alternatives and reasons, and approved before building (Phases 3 to 7 were delegated and are marked for
review). Chapter 13 covers how to talk about this honestly in an interview.

## Other documents

- [docs/overview.md](../overview.md): a shorter map, following one request through the system.
- [docs/report.md](../report.md): the whole project as one 15-minute report.
- [docs/phase1.md](../phase1.md), [phase2.md](../phase2.md), [phase3.md](../phase3.md),
  [phase4.md](../phase4.md), [phase5.md](../phase5.md), [phase6.md](../phase6.md),
  [phase7.md](../phase7.md): the
  per-phase reports with full measurement tables. This course repeats their key content and goes
  deeper.
- [DECISIONS.md](../../DECISIONS.md): every decision record.
- [docs/gpu.md](../gpu.md): the exact steps for the GPU and vLLM measurements still to be taken.
- [benchmarks/results/](../../benchmarks/results/): raw benchmark data.
