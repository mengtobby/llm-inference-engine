# Design decisions

Every design choice in this project is proposed, explained, and approved before it is built.
Each entry records the choice, the alternatives considered, the trade-offs, and why.

Format:

```
## D-NNN: <title>
Status: proposed | approved | superseded by D-MMM
Date: YYYY-MM-DD
Phase: <roadmap phase>

Context:      what problem is being solved
Options:      the alternatives, with trade-offs
Decision:     what was chosen
Why:          the reasoning and the theory behind it
Consequences: what this commits us to, and what it rules out
```

---

## D-001: Where the code runs
Status: approved
Date: 2026-12-01
Phase: all

Context: The dev machine (Windows, Intel Core Ultra 7, 16 GB RAM) has no NVIDIA GPU. Phases 1–2
can run on CPU. Phases 3–7 need a GPU (a server under load, a Triton kernel, Nsight profiling, the
vLLM comparison). Triton does not officially support Windows.

Options:
- A. Free Colab/Kaggle T4 (16 GB). Free, but sessions time out, a long-running server plus a load
  generator is awkward, Nsight Compute is often blocked, and the T4 has no fast bf16 (fp16 only).
- B. A rented Linux GPU (RunPod/Lambda/Vast L4 24 GB, about $0.40–0.80/hr). SSH, long runs, the
  full profiler, the same setup as industry. Costs about $15–30 for the project if the box is shut
  down between sessions.
- C. CPU locally for Phases 1–2, then A or B.

Decision: C, then B. Phases 1–2 on the local CPU in fp32; Phases 3+ on a rented L4.

Why: Generating one token reads every weight once, so decode speed is bounded by memory bandwidth,
not compute. That effect, and the kernel profiling that proves it (Phase 5), only show up on a real
GPU with a real profiler. Doing correctness work in fp32 on CPU first keeps debugging exact and free.

Consequences: Code must be device-agnostic from day one (no hard-coded `cuda`). GPU sessions cost
money, so GPU work is batched into planned sessions.

## D-002: Model
Status: approved
Date: 2026-12-01
Phase: all

Context: The roadmap allows Qwen 0.5B or Llama 3.2 1B.

Options:
- Qwen2.5-0.5B-Instruct: 24 layers, hidden size 896, 14 query heads : 2 KV heads (7:1 GQA),
  head dim 64. KV cache per token in bf16 = 24 layers × 2 (K,V) × 2 heads × 64 × 2 B = 12 KB.
  Open download. Quirks: bias on the Q/K/V projections; 152k vocabulary, so about 136M of 494M
  parameters are embeddings (tied with the output head).
- Llama 3.2 1B: 16 layers, hidden size 2048, 32:8 (4:1 GQA). KV cache per token = 32 KB.
  Gated download (Meta license). Needs the extra "llama3" RoPE frequency-scaling formula.

Decision: Qwen2.5-0.5B-Instruct.

Why: Grouped-query attention lets several query heads share one key/value head, which shrinks the
KV cache: the per-token, per-request memory a server holds for every request in flight. KV cache
size, not weights, is what limits how many users fit at once. Qwen's 7:1 ratio makes that clear in
Phases 4 and 6. The Instruct variant has a chat template with a real system prompt, which prefix
caching (Phase 6) needs.

Consequences: The forward pass must handle Q/K/V bias and tied embeddings. Results are specific to
a very small model; we say so in the write-up.

## D-003: What the forward pass is built from
Status: approved
Date: 2026-12-01
Phase: 1+

Options:
- A. Hand-written PyTorch tensor operations. Triton kernels operate directly on PyTorch tensors;
  vLLM and SGLang are built this way (PyTorch plus custom kernels).
- B. NumPy. Most "from scratch", but no GPU path, so a rewrite at Phase 3.
- C. C++/CUDA (llama.cpp-style). Doesn't fit the schedule and overlaps Project 2.

Decision: A, with rules.
- Allowed: matmul, elementwise math, softmax, reading weights directly from safetensors files.
- Forbidden: `transformers` model classes and `F.scaled_dot_product_attention`.
- `transformers` is used only as the reference oracle in tests.

Why: It keeps every piece of model math visible and written by us, while leaving a direct path to
GPU and custom kernels later.

Consequences: `transformers` is a test-only dependency.

## D-004: What "logits match Hugging Face" means
Status: approved; check 1 tolerance amended by D-012
Date: 2026-12-01
Phase: 1+

Context: Floating-point addition is not associative, so two correct implementations that sum in a
different order differ slightly. Bit-exact equality is the wrong bar.

Decision: Three checks, run against the HF oracle on a fixed prompt set:
1. fp32 on CPU: max absolute logit difference ≤ 1e-4 (catches real bugs: wrong RoPE layout,
   missing bias, wrong GQA head mapping).
2. Same argmax token at every position.
3. Greedy generation of 50 tokens is identical to HF.

In bf16/fp16 on GPU, checks 2–3 stay and the tolerance in check 1 is loosened (to be set then).

Why: Check 1 catches anything structurally wrong; checks 2–3 confirm the model behaves identically
where it matters. Tests are written first.

Consequences: Every later phase (KV cache, batching, paging, kernel) must keep passing these
checks, which makes them the project's regression suite.

## D-005: Tooling
Status: approved
Date: 2026-12-01
Phase: all

Decision: Python 3.12 managed with uv (fast, lockfile) and `pyproject.toml`; `src/` layout with
package `minivllm`; pytest for tests; ruff for lint and format; the PyTorch CPU build locally and
the CUDA build on the cloud box.

Why: uv's lockfile makes the local and cloud environments reproducible. The src layout makes tests
import the installed package, not stray files in the working directory.

Consequences: uv must be installed locally (it is not yet). The CPU vs. CUDA torch build differs
per machine, handled through uv's index configuration.

## D-006: How the model code is organized
Status: approved
Date: 2026-12-01
Phase: 1+

Options:
- A. `nn.Module` classes shaped like Hugging Face's. Familiar, and device moves and parameter
  tracking come free, but those features mainly help training (which we don't do) and they hide
  each step's inputs inside objects.
- B. Plain functions plus read-only (frozen) weight objects:
  `forward(weights, config, token_ids, positions) -> logits`.

Decision: B. `positions` is an explicit input.

Why: A naive forward pass assumes token i is at position i. That holds only for one prompt run
from scratch. With a KV cache (Phase 2) the new query is at position n while cached keys span
0..n. With continuous batching (Phase 3) every request in a batch is at a different position.
Making positions an input means RoPE and the causal mask stay correct without a rewrite.

Consequences: Derived tables (RoPE cos/sin) travel inside the weights object, so the signature
stays as approved.

## D-007: Loading the weights
Status: approved
Date: 2026-12-01
Phase: 1+

Decision: Download with `huggingface_hub`; read `model.safetensors` memory-mapped with
`safetensors`; upcast bf16 to fp32 on CPU. Read `config.json` and validate it on load (for
example, query heads divisible by KV heads; unsupported features such as RoPE scaling or sliding
window are rejected), failing with a clear error. Check every tensor's name and shape; missing or
unexpected tensors fail loading. The tied embedding matrix is referenced twice (input embedding
and output head), not copied, which saves 136M parameters (about 0.5 GB in fp32).

Why: A safetensors file is a JSON header plus raw tensor bytes, so it can be memory-mapped and
cannot run code on load. The older `.bin` format is Python pickle, which can run arbitrary code.

## D-008: RoPE layout
Status: approved
Date: 2026-12-01
Phase: 1+

Context: RoPE rotates pairs of dimensions of q and k by angle position × θ_i, so q·k depends only
on the distance m − n. Two conventions decide which dimensions pair up: interleaved (GPT-J: 0↔1,
2↔3, ...) and split-half (GPT-NeoX / HF `rotate_half`: i ↔ i + d/2).

Decision: Split-half, because Qwen's weights were trained with it. θ base = 1,000,000. cos/sin
tables are precomputed once in fp32 and indexed by the explicit `positions` input.

Why: The wrong layout produces plausible-looking garbage; check 1 of D-004 exists to catch it.

## D-009: Attention and GQA
Status: approved
Date: 2026-12-01
Phase: 1+

Options:
- A. Copy K/V 7× to make 14 heads (HF's `repeat_kv`). Simple, but 7× the memory traffic.
- B. Reshape Q to [2 KV heads, 7, ...] and broadcast against K/V, with no copy.

Decision: B. Softmax runs in fp32 and subtracts the row maximum before exponentiating. The causal
mask compares query positions with key positions instead of using a fixed triangle.

Why: During generation, attention is limited by reading the KV cache from memory. GQA exists to
read 7× less; copying K/V throws that away. Real kernels (including our Phase 5 Triton kernel)
work like B. The max-subtraction trick is the basis of FlashAttention's online softmax. The
position-based mask works unchanged once a KV cache exists.

## D-010: Tokenizer, tests, and setup
Status: approved
Date: 2026-12-01
Phase: 1

Decision:
- Tokenizer: Hugging Face `tokenizers` (Rust). Writing a BPE tokenizer is out of scope.
- Tests, written first: (1) each component against HF's version; (2) the output of every layer
  against HF, so a failure names the layer; (3) the three D-004 checks on 5 fixed prompts
  (single token, short, chat template with system prompt, ~500 tokens, unusual Unicode).
- Setup: uv installed via winget; environment at `~/.venvs/minivllm` (outside
  OneDrive) via `UV_PROJECT_ENVIRONMENT`; CPU-only PyTorch on Windows.

Risk: fp32 rounding error accumulates over 24 layers and might exceed 1e-4 in check 1. If so,
the per-layer error growth is shown and the bar is changed only with approval.

## D-011: Tiny random-checkpoint test oracle
Status: approved
Date: 2026-12-01
Phase: 1+

Context: huggingface.co is unreachable from the dev machine, so the real Qwen weights cannot be
downloaded yet and the D-004 checks on real weights cannot run.

Decision: Add a test layer that builds tiny Qwen2 checkpoints locally with `transformers`
(random weights, no download), saved in the same safetensors/config format as the real model.
Every parameter is randomised, including Q/K/V biases and norm weights, so no code path is
trivially zero or one. Our forward pass is compared with HF on these per layer and on logits
(≤ 1e-5), argmax, and 20-token greedy decoding, for GQA group sizes 1, 2 and 3, tied and untied.
Real-model tests are marked `model` and skip (with the reason) until weights are available.

Why: It proves the architecture (RoPE layout, GQA head mapping, biases, tied embeddings, explicit
positions) now, independent of the network. It does not replace the D-004 checks on real
weights, which still gate Phase 1.

Consequences: Phase 1 is complete only after the real-model tests pass. Measured on tiny
models: per-layer and logit differences vs HF ≈ 1e-6; with RoPE deliberately switched to the
interleaved layout, logits differ by ≈ 2 and argmax agrees on only ≈ 50% of positions, and 8
tests fail.

## D-012: Logit tolerance for real weights (amends D-004 check 1)
Status: approved
Date: 2026-12-02
Phase: 1+

Context: On the real Qwen weights, checks 2 and 3 pass on all five prompts (same top token at
every position; identical 50-token greedy output, including the 494-token prompt). Check 1 failed
on two prompts: max logit difference 1.21e-4 (chat) and 1.49e-4 (unicode) against a 1e-4 bar.

Diagnosis (measured, chat prompt): from layer 2 on, a few hidden values reach ~1,700 ("massive
activations"). In fp32 the spacing between representable numbers at that size is ~1.2e-4, so our
2.4e-4 per-layer difference is 2 representable steps (relative error 1.4e-7, the fp32 limit).
Layer 21 cancels the huge value (catastrophic cancellation), leaving that absolute error on small
numbers, which then flows into the logits. Our copy-free attention (D-009) sums in a different
order than HF, so rounding differs. HF's own eager and SDPA implementations differ from each other
by up to 5.9e-5 on the same prompts. The 1e-4 bar was picked before measuring and ignored the
magnitudes that set fp32 precision.

Options:
- A. Absolute logit tolerance 1e-3 (~8 fp32 steps at the ~1,700 scale).
- B. Tolerance relative to HF's own noise (≤ 4× the HF eager-vs-SDPA gap). Principled but loads
  the model twice and needs a floor, since that gap can be exactly 0.
- C. Keep 1e-4 and reproduce HF's summation order exactly. Would mean copying K/V, undoing D-009.

Decision: A. Checks 2 and 3 are unchanged.

Why: The bar is derived from the number format and the measured magnitudes, not tuned to pass.
Worst observed difference 1.5e-4 leaves ~7x headroom; a real bug (wrong RoPE layout, diff ≈ 2) is
still caught by ~2,000x; and 1e-3 is 6x below the smallest top-1/top-2 gap seen (0.006), so it
cannot hide a top-token flip. Lesson: tolerances come from the format and the data, not upfront.

Consequences: In bf16/fp16 on GPU (later phases) the tolerance is re-derived the same way.

## D-013: KV cache storage
Status: approved
Date: 2026-12-02
Phase: 2

Context: Each generated token adds one token's keys and values (K/V) per layer to the cache.

Options:
- A. Grow by concatenation (`torch.cat` each step). Simple, but copies the whole cache every step,
  so total copying grows with the square of the length.
- B. Preallocate `[layers, max_len, kv_heads, head_dim]` buffers for K and V per request
  (max_len = prompt + max new tokens), write each new token into the next slot, track a length.

Decision: B.

Why: No copying; it is what engines do before paging. Its weakness (space reserved but never
used when generation stops early) is exactly what Phase 4 (paged KV cache) fixes, so we measure
reserved vs. used bytes now as Phase 4's "before".

Consequences: Deliberate, documented exception to the project's immutability rule: the cache's
buffers are written in place (copying them per step would be option A). Everything else stays
immutable; the cache object returned after a step is a new value carrying the new length.

## D-014: Cache API
Status: approved
Date: 2026-12-02
Phase: 2

Decision: Keep `forward(...)` unchanged (Phase 1 code and tests untouched). Add
`forward_with_cache(weights, config, token_ids, positions, cache, logit_positions)` that processes
only the new tokens, writes their K/V into the cache, attends over cache + new tokens, and returns
scores for the requested positions plus the updated cache. Prefill = one call with the prompt;
decode = one call per new token. `logit_positions` selects which tokens get vocabulary scores
(during generation only the last), removing the ~15% lm_head waste measured in Phase 1.

Why: Prefill and decode are the same operation ("process new tokens, looking back at everything
before them"). D-006's explicit positions and the separate query/key positions in
`gqa_attention` make decode a call with q_positions = [n] and k_positions = 0..n.

## D-015: Sampling
Status: approved
Date: 2026-12-02
Phase: 2

Decision: `SamplingParams(temperature, top_k, top_p)`; temperature 0 means greedy (argmax).
Applied in the HF/vLLM order: temperature, then top-k, then top-p, then sample from the softmax,
computed in fp32. Randomness from a per-request `torch.Generator` with an explicit seed (same
seed → same text; independent requests in Phase 3). Repetition penalty is deliberately left out
(a quality tweak, not infrastructure); it can be added later.

## D-016: Benchmark method
Status: approved
Date: 2026-12-02
Phase: 2+

Decision: Warm-up runs discarded; repeated runs reported as the median; fixed thread count;
greedy decoding for no-cache vs. cache so both do identical work; machine info (CPU, threads,
torch version) recorded with every result. Measures: (1) forward time vs. tokens per pass;
(2) no-cache vs. cache at prompt lengths 16, 128, 512 with 32 new tokens: time to first token,
time per output token, total, speedup; (3) cache bytes reserved vs. used. Timing helpers live in
the package (tested); a thin script in `benchmarks/` runs them and saves results. Benchmarks are
not part of the test suite (slow, noisy).

## D-017: Cache correctness tests
Status: approved
Date: 2026-12-02
Phase: 2

Decision: (1) cached greedy output identical to no-cache greedy / HF greedy, token for token,
on tiny models (CI) and the real model (all five prompts); (2) at every decode step, cached
scores match a full no-cache forward of the same text (1e-5 tiny, 1e-3 real per D-012);
(3) cache overflow raises a clear error; (4) sampling: same seed same output, temperature → 0 is
greedy, top-k / top-p never pick outside their sets, and empirical frequencies on a tiny
vocabulary match the probabilities (fixed seed, so not flaky).

## D-018: Demo command
Status: approved
Date: 2026-12-02
Phase: 2

Decision: `python -m minivllm.generate "prompt"`: chat formatting by default (`--raw` to send
text as-is), streams text as it is generated, then prints time to first token and tokens/s.
Options: `--max-new-tokens`, `--temperature`, `--top-k`, `--top-p`, `--seed`, `--no-cache`.
Stops at the model's end-of-answer token. Streaming decodes the full text so far and prints only
the new complete part, so characters spread over several tokens (emoji, CJK) never print broken.

---

# Phase 3: continuous batching and a streaming server

The user delegated every Phase 3 decision ("build phase 3 entirely including all decisions") and
will review them afterwards. Each entry below is marked `decided (delegated)`: made by Claude on
the user's behalf, open to being overturned.

## D-019: Where Phase 3 runs
Status: decided (delegated), pending review
Date: 2026-12-03
Phase: 3

Context: D-001 planned a rented L4 GPU from Phase 3 on. Renting needs the user's account and
money, which cannot be spent unattended.

Options:
- A. Wait for the GPU before building anything. Blocks all progress.
- B. Build and measure on the local CPU now; keep every piece device-agnostic (`--device`), and
  repeat the measurements on the GPU later.

Decision: B. All Phase 3 code takes a device argument and never assumes CPU. Results in
`benchmarks/results/phase3.*` are labelled CPU fp32. The GPU rerun is a single command once a
box exists (see docs/phase3.md, "Running on a rented GPU").

Why: Continuous batching is about scheduling, and its main effect (one weight read shared by many
requests) already shows on a CPU because decoding is memory-bound there too (Phase 1: 1 token
62 ms, 16 tokens 108 ms). Absolute numbers will change on a GPU; the shape of the results will not.

Consequences: Phase 3 numbers are CPU numbers. D-001's GPU plan is unchanged for Phases 4–7
(the Triton kernel in Phase 5 truly needs a GPU).

## D-020: How several requests share one forward pass ("flattened" batch)
Status: decided (delegated), pending review
Date: 2026-12-03
Phase: 3

Context: To serve many users, each forward pass should carry tokens from many requests at once.
Requests have different lengths and are at different stages (some reading their prompt, some
writing one token at a time).

Options:
- A. Padded batch `[batch, max_len]`: pad every request to the longest with dummy tokens and mask
  them. Simple tensor shapes, but wastes compute on padding (a 500-token prompt next to a
  1-token decode pads the decode to 500) and needs a padded KV cache.
- B. Flattened ("ragged") batch: concatenate all requests' new tokens into one list of T tokens.
  Everything except attention (embeddings, Q/K/V/O projections, MLP, norms, lm_head) works on
  rows independently, so it runs once over all T rows. Attention is the only step where a token
  must look at its own request's history, so it runs per request over that request's cache.
- C. Run each request separately (Phase 2, one at a time). No sharing of weight reads.

Decision: B, in a new `minivllm.batch_model.forward_batch`. The existing `forward` and
`forward_with_cache` stay unchanged and become the reference that the batch version must match.

Why: In decode, the time goes into reading ~2 GB of weights per pass (memory-bound, Phase 1).
With B, the weights are read once for all T rows, so 16 requests cost about as much as one pass
with 16 tokens instead of 16 passes. No padding is computed. This is the layout vLLM uses, and it
lets prompt chunks and single decode tokens ride in the same pass. The per-request attention loop
is the part Phase 4 (paged cache) and Phase 5 (a single Triton kernel over all requests) replace.

Consequences: A Python loop over requests inside each layer (24 layers × batch) adds overhead
that grows with batch size; measured in the benchmark. Results can differ from one-at-a-time in
the last bits because matrix multiply sums in a different order for different row counts, so
batch-vs-single tests use a tolerance (1e-5 tiny, D-012's 1e-3 on the real model) plus exact
greedy-token equality.

## D-021: Scheduler (who runs in each step)
Status: decided (delegated), pending review
Date: 2026-12-03
Phase: 3

Context: Requests arrive at random times and finish at different times. Something must decide,
every step, which requests run and how many of their tokens.

Options:
- A. Static batching: form a batch, run it until every request finishes, then form the next.
  Short requests wait for the longest one; newcomers wait for the whole batch.
- B. Continuous (iteration-level) batching: re-decide every step. Finished requests leave at once
  and waiting requests join at once (the Orca idea, used by vLLM, TGI, SGLang).
- C. B plus preemption (pause a request and free its memory when memory runs out).

Decision: B, with these rules, in a pure-Python `minivllm.scheduler` (no torch, unit-testable):
1. One unified rule for prompt and output tokens: each request has "known" tokens (prompt plus
   generated) and "computed" tokens (already in its cache). Each step it is given
   `min(known - computed, budget left)` tokens. A decoding request needs 1; a new request needs
   its whole prompt. A request whose chunk reaches its last known token gets logits and samples.
2. Limits per step: at most `max_num_seqs` requests running (default 16) and at most
   `max_num_batched_tokens` tokens per pass (default 512). Running requests are served first
   (their 1 decode token each always fits, since the budget must be ≥ max_num_seqs), then waiting
   requests are admitted first-come-first-served.
3. Chunked prefill: a prompt longer than the budget left is split across steps, so one long
   prompt cannot freeze everyone else's output for a whole long pass.
4. Memory: each admitted request reserves its whole worst case up front,
   `prompt + max_new_tokens - 1` slots (Phase 2's `cache_slots_needed`), against a total
   `max_cache_tokens` (default 16384 slots × 24,576 bytes ≈ 403 MB fp32 on Qwen 0.5B). The head of the queue waits
   until it fits (no skipping ahead, so big requests are not starved). A request that could never
   fit is rejected when submitted.
5. A `static` policy flag (admit only when nothing is running) exists purely to measure option A
   against B.

Why: Reserving the worst case means a running request can never run out of memory, so no
preemption (C) is needed. The cost is waste: most requests stop early, yet their full reservation
was held. Measuring that waste is the motivation for Phase 4 (paged cache, memory on demand,
which then needs preemption).

Consequences: Admission is limited by worst-case memory, not real use. Fairness is plain FCFS.
No priorities.

## D-022: Engine API (the loop that runs steps)
Status: decided (delegated), pending review
Date: 2026-12-03
Phase: 3

Decision: `minivllm.engine.LLMEngine`, synchronous and step-based:
`add_request(prompt_ids, max_new_tokens, params, seed, request_id) -> id`,
`abort_request(id)`, `step() -> list[RequestOutput]` (one scheduling decision + one
`forward_batch` + sampling), `has_unfinished()`, `stats()`. Each request keeps its own
`SamplingParams`, seeded generator (D-015) and Phase 2 `KVCache`, allocated when it is first
scheduled and dropped when it finishes. A request finishes on a stop token (`stop`), on reaching
`max_new_tokens` (`length`) or on `abort`. Request bookkeeping inside the engine is mutable and
owned by the single thread that calls `step()`: a second documented exception to the
immutability rule (after D-013), because a scheduler's job is to update state every few
milliseconds. Everything handed out (`RequestOutput`, `EngineStats`) is a frozen dataclass.

Why: A synchronous core is deterministic and easy to test: tests call `step()` in a loop and
compare against Phase 2 `generate`. Network and concurrency live in a thin layer on top (D-023).

## D-023: Server (HTTP streaming)
Status: decided (delegated), pending review
Date: 2026-12-03
Phase: 3

Options for the API shape: our own JSON format, or the OpenAI `/v1/completions` format.

Decision:
- FastAPI app with `GET /health` and `POST /v1/completions` in the OpenAI completions shape
  (the subset that matters): `prompt` as text or a list of token ids, `max_tokens` (default 16),
  `temperature` (1.0), `top_p` (1.0), plus the vLLM extensions `top_k`, `seed` and `ignore_eos`;
  `stream: true` returns Server-Sent Events, one `data: {...}` chunk per generated token, a final
  chunk with `finish_reason` and `usage`, then `data: [DONE]`. Bad requests get HTTP 400 with an
  OpenAI-style `{"error": {...}}` body.
- `AsyncEngine` bridges the web server and the engine: one background task runs `engine.step()`
  in a worker thread (`asyncio.to_thread`) so the web server keeps accepting connections while
  the model computes; new requests and cancellations are queued and applied between steps, so the
  engine is only ever touched by one thread at a time. Each request gets an `asyncio.Queue` of
  outputs. A client that disconnects is aborted so its memory is freed.
- Text streaming reuses Phase 2's `new_text` (never prints half a character).
- `python -m minivllm.server` binds to 127.0.0.1 by default (not exposed to the network).

Why OpenAI format: the same load generator can then measure vLLM in Phase 7 without changes,
and the API is familiar to anyone reviewing the project.

## D-024: Load generator and serving metrics
Status: decided (delegated), pending review
Date: 2026-12-03
Phase: 3

Decision: `minivllm.loadgen` (async httpx client, also a CLI) sends N requests with seeded random
token-id prompts of a fixed length, `ignore_eos` so every request produces exactly
`max_tokens`, greedy. Two arrival modes: fixed concurrency (C requests always in flight, a
closed loop) and a request rate (Poisson arrivals, an open loop, like real users). Per request it
records time to first token (TTFT), time per output token after the first (TPOT), gaps between
chunks (ITL) and end-to-end latency; the summary reports output tokens/s, requests/s and
p50/p90/p99 of each.

Benchmark (`benchmarks/run_phase3.py`, method from D-016):
1. Engine only (no HTTP): output tokens/s for the same 16 requests at max batch size
   1, 2, 4, 8, 16. Batch 1 is Phase 2 behaviour, so this isolates the gain from batching.
2. Continuous vs static on requests with mixed output lengths: total time and average latency.
3. Through the server: concurrency 1, 4, 16: throughput, TTFT and TPOT percentiles.
4. Cache reservation waste: reserved vs actually used slots.

## D-025: Phase 3 tests
Status: decided (delegated), pending review
Date: 2026-12-03
Phase: 3

Decision:
1. `forward_batch` vs one-at-a-time `forward_with_cache`: mixed prompt chunks and decode tokens,
   logits within 1e-5 (tiny models), caches identical.
2. Engine vs Phase 2 `generate`: many requests, different lengths, greedy and seeded sampling,
   under several scheduler settings (batch 1, small budgets that force chunked prefill, tight
   memory, static policy): every request's tokens identical. On the real model (marked `model`):
   the five standard prompts batched together match Phase 2 greedy exactly.
3. Scheduler alone: budgets, FCFS order, memory admission, chunking, abort, rejection, static.
4. Server: streaming and non-streaming format, validation errors, concurrent requests match the
   engine, cancellation frees the request.
5. Load generator: percentile maths on fixed numbers; an end-to-end run against the in-process
   app.

---

# Phase 4: paged KV cache

The user started Phase 4 on 2026-12-06 ("move onto phase 4 ... continue") while away, the same
way Phase 3 was delegated. Each entry is marked `decided (delegated)`: made by Claude on the
user's behalf, open to being overturned.

## D-026: What Phase 4 changes, and where it runs
Status: decided (delegated), pending review
Date: 2026-12-06
Phase: 4

Context: Phase 3 gives every admitted request its own contiguous cache sized for its worst case
(`prompt + max_new_tokens - 1` slots), reserved up front. Most requests stop well before
`max_new_tokens`, so most reserved memory is never written, and fewer requests fit at once.

Options:
- A. Keep worst-case reservation; shrink waste by asking clients for tight `max_tokens`. Depends
  on clients; does not help when answers vary in length.
- B. Paged cache (vLLM's PagedAttention idea): one shared pool of fixed-size blocks; a request
  takes blocks only as its tokens are written; a per-request block table maps its token positions
  to blocks anywhere in the pool. Memory now tracks real use, so more requests fit. When the pool
  runs out mid-generation, some request must give memory back (preemption, D-029).
- C. Grow each request's contiguous buffer on demand (reallocate and copy when full). Copies the
  whole history each time it grows, and contiguous free space fragments as requests come and go.

Decision: B. Built and measured on the laptop CPU, like Phase 3 (D-019), with every piece
device-agnostic. Attention reads a request's history by gathering its blocks into a contiguous
tensor (a copy, D-030); a GPU kernel that reads blocks in place is Phase 5.

Why: Memory, not compute, limits how many requests a server runs at once. Paging is the
operating-system answer to the same problem (virtual memory pages): fixed-size pieces, a table
per process, no need for contiguous space. Waste drops from "everything a request might need" to
"at most one partly filled block per request".

Consequences: More requests share each forward pass, which Phase 3 showed is where throughput
comes from. New costs: the gather copy, block-table bookkeeping, and preemption. Phase 2's
`generate` keeps its own contiguous `KVCache` and stays the reference that the engine must match.

## D-027: Paged storage layout and block size
Status: decided (delegated), pending review
Date: 2026-12-06
Phase: 4

Decision:
- One pool per engine, allocated once at start: keys and values each shaped
  `[num_layers, num_blocks, block_size, num_kv_heads, head_dim]`, fp32 zeros, in
  `minivllm.paged_cache` (`PagedKVCache`, `allocate_paged_cache`). The pool size is
  `max_cache_tokens` slots, which must be a multiple of `block_size`
  (`num_blocks = max_cache_tokens // block_size`). Default 16,384 slots = 1,024 blocks
  ≈ 403 MB on Qwen 0.5B, the same total memory as Phase 3's default.
- A block table is a tuple of block ids. Token position `p` of a request lives in block
  `table[p // block_size]` at offset `p % block_size`; its flat slot number is
  `table[p // block_size] * block_size + p % block_size`.
- A block holds the same token positions for every layer (one table per request, not per layer).
- `block_size = 16` by default (vLLM's default), configurable.

Options for block size: small blocks (1–8) waste almost nothing (at most `block_size - 1` empty
slots per request) but mean long tables and more index work per step; large blocks (64–256) mean
short tables but waste up to a whole block per request, and a request shorter than a block still
takes the whole block. 16 is a small waste (≤ 15 slots, under 6% of a 256-token request) with
short tables. The benchmark sweeps block sizes (D-033) to show the trade-off.

Why: The layout keeps each block a contiguous `[block_size, kv_heads, head_dim]` piece, which is
what a Phase 5 GPU kernel wants to read. Allocating the pool once means no memory allocation in
the step loop and a fixed, predictable memory footprint (servers size the pool at start-up).

## D-028: Block allocator
Status: decided (delegated), pending review
Date: 2026-12-06
Phase: 4

Decision: `minivllm.block_manager` (pure Python, no torch): `BlockAllocator(num_blocks)` keeps a
free list of block ids (a deque); `allocate(n)` is all-or-nothing (returns `n` ids, or `None` if
fewer than `n` are free, changing nothing); `free(ids)` returns blocks and rejects unknown or
already-free ids; `num_free`. Helper `blocks_needed(num_tokens, block_size)` = ceiling division.

Options: a free list (O(1) allocate and free, any free block is as good as any other, because a
block table makes physical position irrelevant) vs a contiguous-range allocator (needed only if
blocks had to be adjacent, which paging removes). No reference counts yet: no two requests share
a block until prefix caching (Phase 6), which adds them.

Why: With a block table, fragmentation of free space no longer matters: any free block can serve
any request. That is the whole point of paging.

## D-029: Scheduler: memory on demand, preemption by recomputation
Status: decided (delegated), pending review
Date: 2026-12-06
Phase: 4

Context: With memory taken on demand, the pool can run out while requests are mid-generation.
Something must give memory back, or the system deadlocks.

Options when memory runs out:
- A. Refuse to admit unless the worst case fits (Phase 3). Never runs out, but wastes memory.
- B. Preempt by swapping: copy a victim's blocks to slower memory (CPU RAM when the cache is on a
  GPU) and copy them back later. Meaningless here (the cache is already in CPU RAM) and adds a
  copy path.
- C. Preempt by recomputation: free the victim's blocks, put it back at the front of the waiting
  line, keep the tokens it has already generated. When re-admitted it recomputes its cache from
  its prompt plus generated tokens (one prefill), then continues. vLLM's default in its current
  (V1) engine.

Decision: C, with A kept as a switch for comparison. In `minivllm.scheduler`:
1. `SchedulerConfig` gains `block_size` (default 16) and `allocation`: `"on_demand"` (default)
   or `"reserve"` (Phase 3's worst-case admission rule, expressed in blocks, on the same paged
   storage, so the benchmark isolates the policy).
2. The scheduler owns a `BlockAllocator` and each request's block table. Before a request is
   given `n` tokens to compute, its table is extended to cover `computed + n` tokens.
3. Running requests are served in admission order. If one cannot get its blocks, the most
   recently admitted running request is preempted (its blocks freed, `computed` reset to 0, put at
   the front of the waiting queue), repeatedly, until the allocation succeeds or the request
   preempts itself.
4. If anything was preempted this step, no waiting request is admitted this step (stops an
   immediate re-admit and re-preempt cycle). Otherwise waiting requests are admitted FCFS while
   their first chunk's blocks are free (in `reserve` mode: while their worst case fits).
5. A request whose worst case can never fit in the whole pool is rejected when submitted.
6. Counters: `num_preemptions` and `recomputed_tokens` (cache tokens thrown away and redone).

Why recomputation works with no new machinery: Phase 3's scheduler already describes a request by
`known` tokens (prompt + generated) and `computed` tokens (in its cache). Preemption just sets
`computed = 0`; the normal rule then re-runs a prefill over all known tokens, the last chunk
samples, and generation continues. The request's random generator is untouched, so its next
sampled token is the same as without preemption.

Why it cannot deadlock: the oldest running request is served first and only ever preempts younger
ones; since its worst case fits in the whole pool (rule 5), it always finishes, then the next
oldest, and so on.

Cost: recomputed tokens are wasted compute; the benchmark counts them. Preempting the youngest
request loses the least work and keeps FCFS fairness.

## D-030: Paged forward pass
Status: decided (delegated), pending review
Date: 2026-12-06
Phase: 4

Decision: `minivllm.paged_model.forward_paged(weights, config, cache, chunks) -> logits` where a
`PagedChunk` is `(token_ids, start, block_table, needs_logits)` (`start` = tokens already cached).
Same flattened batch as Phase 3 (D-020): row-wise work once over all tokens. In each layer:
1. compute Q, K, V for all rows and apply RoPE;
2. write all new K and V rows into the pool in one indexed copy, at their slots;
3. per request: gather its history (positions `0 .. start + n - 1`) from the pool with one
   indexed read, and run Phase 1's `gqa_attention` on it.
Slot indices are computed once per forward pass, not per layer. Everything is validated before
any write (token ids, positions within the model limit, tables long enough, block ids in range
and not repeated, no block shared by two chunks, pool shape, dtype and device).

Options: gather (simple, uses the tested attention function, costs one copy of the history per
layer per step) vs computing attention block by block without copying (what a PagedAttention
kernel does; in plain PyTorch on CPU it would be a slow Python loop over blocks). Gather is the
standard CPU fallback; Phase 5 replaces it with a GPU kernel that reads blocks in place.

Why: Correctness first, with an exact reference (Phase 3's contiguous `forward_batch`), and the
copy cost measured (D-033) so Phase 5 has a number to beat. Phase 3's `forward_batch` stays
unchanged as that reference.

## D-031: Engine and server changes
Status: decided (delegated), pending review
Date: 2026-12-06
Phase: 4

Decision: `LLMEngine` allocates one `PagedKVCache` at start and no longer creates per-request
caches; each step builds `PagedChunk`s from the scheduler's chunks and block tables and calls
`forward_paged`. A preempted request keeps its generated tokens, sampling settings and generator.
`EngineStats` keeps its fields (`reserved_cache_tokens` now means slots unavailable to new
requests: allocated blocks in `on_demand` mode, worst-case reservations in `reserve` mode) and
adds `allocated_cache_tokens`, `num_preemptions` and `recomputed_tokens`. The server gains
`--block-size` and `--allocation` flags; its API does not change.

## D-032: Phase 4 tests
Status: decided (delegated), pending review
Date: 2026-12-06
Phase: 4

Decision (tests first, as before):
1. Allocator: all-or-nothing, free list reuse, double free and unknown ids rejected, no leaks.
2. Paged storage: slot numbers for hand-worked tables; write then gather returns what was written;
   invalid tables rejected before any change.
3. `forward_paged` vs Phase 3 `forward_batch` on the same mixed batch (prompt chunks + decode
   tokens), using shuffled, non-adjacent block tables (an identity table would hide indexing
   bugs): logits within 1e-5 on tiny models, gathered K/V equal to the contiguous caches.
4. Scheduler: on-demand growth one block at a time; preemption picks the most recently admitted;
   a preempted request is re-admitted first and recomputes; no admission in a step that preempted;
   `reserve` mode reproduces Phase 3's admission; random simulations checking at every step that
   allocated blocks + free blocks = pool size, and every request finishes.
5. Engine vs Phase 2 `generate` under pools small enough to force preemptions (greedy and seeded
   sampling): every request's tokens identical, and `num_preemptions > 0` to prove the path ran.
   Real model (`model` mark): the five standard prompts in a tight pool with preemption = Phase 2.
6. Existing server, load generator and benchmark tests keep passing.

## D-033: Phase 4 benchmark
Status: decided (delegated), pending review
Date: 2026-12-06
Phase: 4

Decision: `benchmarks/run_phase4.py` (method from D-016), on a realistic workload: 24 fixed chat
questions (short and long answers), greedy, `max_tokens = 256` declared, stopping naturally at the
end-of-answer token, so declared length and real length differ as they do in practice.
1. Reservation vs on demand: the same 2,048-slot pool (≈ 50 MB), `reserve` vs `on_demand`, plus
   `on_demand` in a 1,024-slot pool to force preemptions. Reports total time, output tokens/s,
   mean requests running per step, slots held vs used, preemptions, recomputed tokens, latency,
   and whether every answer is identical across configurations.
2. Block size sweep (1, 8, 16, 64, 256) at 2,048 slots: throughput, mean running, wasted slots.
3. Gather cost: one decode step with B requests (B = 1, 16) of 256 tokens of history, Phase 3
   contiguous `forward_batch` vs `forward_paged`.

---

# Phase 5: a paged-attention kernel

On 2026-12-09 the user delegated the rest of the roadmap ("do the rest of the project with the
same style writeup"): Phases 5, 6 and 7. Every entry from here on is `decided (delegated)`: made
by Claude on the user's behalf, open to being overturned.

## D-034: Where Phase 5 runs, and what can be proven without a GPU
Status: decided (delegated), pending review
Date: 2026-12-09
Phase: 5

Context: The roadmap's Phase 5 is a Triton paged-attention decode kernel, "profiled". Triton
compiles kernels for NVIDIA (and AMD) GPUs. This machine has no GPU, and renting one needs the
user's account and money (D-019).

Options:
- A. Wait for a GPU. Blocks Phases 5–7.
- B. Write the kernel in Triton and prove it **correct** on the CPU with Triton's interpreter
  (`TRITON_INTERPRET=1` runs the same kernel source with NumPy, one program at a time: exact
  semantics, no speed). Measure its **speed** later with one command on a GPU. Also build a
  vectorized PyTorch version of the same idea, which removes Phase 4's per-request loop and *can*
  be measured on the CPU now.
- C. Skip Triton; only the PyTorch version. Loses the GPU-kernel half of the roadmap.

Decision: B. Dependencies: `triton` on Linux and `triton-windows` (a community build of the same
compiler) on Windows, both `>= 3.3`. The kernel module turns on the interpreter only when no CUDA
GPU is present and the user has not set `TRITON_INTERPRET` themselves.

Why: Correctness is the part that needs care (index arithmetic, online softmax, masking), and the
interpreter checks exactly that, in CI, on every push. Speed numbers from the interpreter are
meaningless and will not be reported; GPU speed is a documented, pending measurement.

Consequences: Phase 5's CPU results are about the PyTorch path and the profile. The Triton
kernel's GPU speed is unmeasured until a GPU is rented (`benchmarks/run_phase5.py --device cuda`).

## D-035: Scope: decode rows only, behind a switchable attention backend
Status: decided (delegated), pending review
Date: 2026-12-09
Phase: 5

Context: A step mixes single-token decode chunks (most rows, the memory-bound hot path) and
multi-token prompt chunks (few per step, compute-bound). Phase 4 runs a Python loop over every
chunk: gather its history, call attention.

Options: one general kernel for any chunk length (a "varlen" FlashAttention-style prefill kernel
over pages: much more complex), or a decode kernel for single-token chunks with prompt chunks kept
on the Phase 4 path (what vLLM's original PagedAttention kernel did).

Decision: decode only. `forward_paged(..., attention=...)` takes `"loop"` (Phase 4, every chunk
in the per-request loop), `"batched"` (decode chunks through the vectorized PyTorch path, D-037)
or `"triton"` (decode chunks through the kernel, D-036). In both new backends, multi-token chunks
still use the loop. `LLMEngine(..., attention=...)` and the server's `--attention` flag select it;
the default becomes `"batched"` (fastest correct option on a CPU). `"triton"` is meant for GPUs.

Why: Decode dominates: in a typical step all but one or two chunks are single tokens, and Phase 3
measured the per-request loop at half of a batch-16 decode step. A decode kernel attacks exactly
that, with far less complexity than a general prefill kernel.

## D-036: The Triton decode kernel
Status: decided (delegated), pending review
Date: 2026-12-09
Phase: 5

Decision: `minivllm.kernels.paged_attention.paged_attention_decode(q, key_cache, value_cache,
block_tables, context_lens, scale)` for one layer: `q [N, H, d]` (one new token per sequence),
caches `[num_blocks, block_size, Hkv, d]`, `block_tables [N, max_blocks]` int32 (padded),
`context_lens [N]` int32; returns `[N, H, d]`.
- Grid: one program per (sequence, KV head). Each program handles all `H / Hkv` query heads that
  share that KV head (GQA), so each key/value block is read from memory once per group, not once
  per query head.
- It walks the sequence's block table, loading one block of keys and values at a time **straight
  from the pool** (no gather copy), and combines blocks with the **online softmax**: keep a
  running maximum `m`, running sum `l` and running output `acc`; for each block rescale the old
  `l` and `acc` by `exp(m_old − m_new)`. This is the FlashAttention trick: softmax over a long row
  without ever materialising the whole row.
- Scores, softmax and accumulation in fp32. Slots beyond `context_len` are masked to `−inf`.
- Constraints checked by the launcher (ValueError otherwise): `block_size` and `head_dim` powers
  of two (Triton's `tl.arange` needs them); the group is padded to a power of two and masked.
- Products are elementwise multiply-and-sum rather than `tl.dot`: `tl.dot` needs every dimension
  ≥ 16 and decode has 1 query row; for a memory-bound kernel the arithmetic style matters less
  than reading each byte once.

## D-037: The batched PyTorch decode path
Status: decided (delegated), pending review
Date: 2026-12-09
Phase: 5

Decision: per layer, for all decode chunks at once: one `index_select` gathers every decode
sequence's history into a padded `[N, L_max, Hkv, d]` tensor (padding points at slot 0 and is
masked), queries are reshaped to `[N, Hkv, group, d]` (copy-free GQA, as in Phase 1), then one
score einsum, a masked softmax and one output einsum. The slot-index and mask tensors are built
once per forward pass, not per layer.

Why: It replaces `N` small gathers and `N` attention calls per layer with one of each: the
Python-overhead problem Phase 3 measured. It still copies (a padded gather); only a kernel avoids
that. Padding wastes some work when context lengths differ a lot; the benchmark shows the net.

## D-038: Phase 5 tests
Status: decided (delegated), pending review
Date: 2026-12-09
Phase: 5

Decision: the reference is Phase 4's per-request path (gather + Phase 1 `gqa_attention`), already
proven against Phase 3, 2, 1 and Hugging Face.
1. Batched path and Triton kernel (interpreter) vs the reference on random inputs: GQA group
   sizes 1, 2 and 7 (Qwen's), block sizes 1, 4 and 16, context lengths 1, exactly one full block,
   a partial last block and many blocks, shuffled block tables; tolerance 1e-5.
2. Launcher validation errors (non-power-of-two sizes, shape and dtype mismatches).
3. `forward_paged` with each backend = the loop backend on mixed batches (prompt chunks + decode
   rows), and the engine with each backend = Phase 2 `generate`, including under preemption.
4. Real model (`model` mark): the five standard prompts through the engine with `batched` =
   Phase 2 greedy. For `triton`: one decode step through all 24 layers for two real prompts,
   logits equal to `loop` within 1e-3 and the same next tokens. (Revised after measuring: one
   interpreted kernel call at Qwen's size takes ~21 s on this laptop, so full 24-token generation
   for five prompts would take ~3.5 hours (576 batched calls of ~21 s). Full generation with `triton` is still checked token
   for token on the tiny model, including under preemption.)
5. Two deliberate mutations, run once by hand and recorded: skipping the online-softmax rescale,
   and ignoring the block table (reading block `i` instead of `table[i]`). Both must fail tests 1.

## D-039: Phase 5 benchmark and profile
Status: decided (delegated), pending review
Date: 2026-12-09
Phase: 5

Decision: `benchmarks/run_phase5.py`:
1. Decode-step time for B = 1, 4, 8, 16 requests with 256 tokens of history: `loop` vs `batched`
   (and `triton` when on a GPU), timed round-robin: every repeat runs each backend once, in an
   order rotated each repeat, and each backend's speedup is the median of its same-repeat ratio
   to `loop` (Phase 4's paired method, generalized to more than two backends after review).
2. End to end: Phase 4's 24-question chat workload, `loop` vs `batched`, in the same run;
   deterministic counts plus within-run time ratio.
3. Profile: `torch.profiler` over one batch-16 decode step per backend; the top operators by
   self time and the number of operator calls, saved as a table: the "profile shows where time
   goes" deliverable.
On a GPU the same script adds the `triton` backend and records CUDA time.

# Phase 6: prefix caching

The user delegated Phases 5–7 on 2026-12-09 ("do the rest of the project"); each decision below
is recorded with its options and reasons so it can be reviewed and reversed.

## D-040: Which kind of prefix caching
Status: decided (delegated), pending review
Date: 2026-12-09
Phase: 6

Context: Many requests start with the same tokens: a system prompt, a few-shot preamble, the
earlier turns of a chat. Their keys and values for those tokens are identical (attention is
causal: the K/V at position p depends only on tokens 0..p), so computing them again is waste.
Prefix caching keeps finished blocks around and lets a new request reuse them.

Options:
- A. Hash-based, block-granular (vLLM's "automatic prefix caching"): each full block gets a hash
  of its tokens *and everything before it*; a dictionary maps hash -> physical block; a new
  request looks up its blocks one by one and stops at the first miss.
- B. Radix tree (SGLang's RadixAttention): a token-level tree of all cached sequences; matches at
  token granularity and makes branching structure explicit, but needs a tree with splitting,
  per-node reference counts and its own eviction walk.
- C. Explicit API (the caller names a prefix to pin). Simple, but every client must cooperate.

Decision: A.

Why: It reuses Phase 4's blocks and block tables directly: a hit is just "put an existing block id
in the new request's table". It is automatic (no client changes), and the data structure is a
dictionary plus reference counts. Cost: reuse happens only in whole blocks, so up to
`block_size − 1` tokens of a shared prefix are recomputed (a whole block if the entire prompt is
shared, since the last token is always run) (block size now also sets hit
granularity, another side of the Phase 4 trade-off).

## D-041: The block hash
Status: decided (delegated), pending review
Date: 2026-12-09
Phase: 6

Decision: only **full** blocks get a hash. `hash_i = sha256(hash_{i−1} ‖ tokens of block i)` with
the tokens packed as 8-byte little-endian integers and `hash_{−1}` a fixed 32-byte seed. Pure
Python (`hashlib`), in `minivllm.prefix_cache.block_hashes(token_ids, block_size)`.

Why chained: two blocks with the same 16 tokens at different places in different conversations
have different K/V (the earlier tokens differ), so the hash must cover the whole prefix. Chaining
does that in O(block) work per block instead of rehashing the prefix.

Why sha256 rather than Python's `hash()`: a collision would hand one request another request's
keys and values: wrong output, and across users a data leak. Python's 64-bit hash of a tuple is
not collision-resistant (and is randomized per process); vLLM offers sha256 for this reason.
Hashing costs microseconds per block, negligible next to a forward pass.

Why only full blocks: a partly filled block is still being written; its contents (and hash) are
not final.

## D-042: Reference-counted blocks and an evictable cache
Status: decided (delegated), pending review
Date: 2026-12-09
Phase: 6

Decision: a new `PrefixCachingAllocator` in `minivllm/prefix_cache.py` (the Phase 4
`BlockAllocator` stays for caching-off runs):
- every block has a **reference count** (how many running requests have it in their table);
- a **hash table** maps hash -> block for blocks whose contents are complete and known;
- the **free queue** (an `OrderedDict`, so a block can be pulled out of the middle in O(1)) holds
  every block with count 0, *including cached ones*. A cached block with count 0 is "free but
  still remembered": a later request can revive it (hit), or `allocate` can take it when it
  reaches the front of the queue, at which point its hash is forgotten (eviction).
- `free` decrements counts and appends blocks that reach 0 to the back of the queue **in reverse
  table order**, so a request's last blocks (least likely to be shared) are evicted before its
  first ones (most likely shared: system prompts).

Why: Eviction is lazy and LRU-like for free: nothing is thrown away until memory is actually
needed, and the least recently released block goes first. Cached-but-unused blocks count as
free memory, so caching never reduces capacity.

## D-043: Scheduler integration
Status: decided (delegated), pending review
Date: 2026-12-09
Phase: 6

Decision:
- `SchedulerConfig(..., enable_prefix_caching: bool = False)`. It requires `allocation="on_demand"`
  (ValueError otherwise): with sharing, "slots promised to a request" stops being a clean sum.
- The scheduler must now know token ids: `add(request_id, prompt_len, max_new_tokens,
  prompt_ids=None)` and `append_token(request_id, token_id=None)`; both are required when
  caching is on (ValueError otherwise) and optional when it is off, so Phase 3–5 callers keep
  working unchanged.
- **Lookup at admission** (also re-admission after preemption): hash the full blocks inside the
  first `known − 1` tokens, take the longest run of cached blocks from the start, increment their
  counts, put them at the front of the table and set `computed` to the hit length. At least one
  token is always computed, because the model must produce logits for the last token.
- **Registration is delayed one step.** The scheduler marks tokens computed when it hands out a
  chunk, *before* the engine runs the forward pass that writes their K/V. So a block's hash is
  registered at the start of the next `schedule()` (and in `finish` and `_preempt`, before the
  blocks are released). Otherwise a request admitted in the same step could "hit" a block whose
  K/V the scheduler has only promised, not yet seen written. (Our forward pass writes every new
  key before reading any, per layer, so such a hit would happen to read correct data; relying on
  that would tie the scheduler to the forward pass's internal order and break the simple rule
  "no block is written by one chunk while in another's table". The delay only costs a hit when
  two identical prompts arrive in the very same step.)
- Newly written tokens always go to private blocks: a hit covers only full blocks before position
  `known − 1`, so every position the request writes is in a block allocated for it alone.
- Counters: `prefix_hit_tokens` and `prefix_query_tokens` (tokens looked up), cumulative.
- Liveness is unchanged: the oldest request only preempts younger ones; once alone it holds every
  referenced block, and its own table never repeats a block (the chain hash includes the
  position's whole prefix), so the Phase 4 "any single request fits" argument still holds.

Why: Admission is the only moment a request's history is empty, so it is the natural place to
skip work. Preempted requests benefit automatically: their own blocks are often still cached when
they return, which makes recompute-preemption cheaper.

## D-044: Forward pass, engine, server
Status: decided (delegated), pending review
Date: 2026-12-09
Phase: 6

Decision:
- `forward_paged` validation is relaxed: a block may appear in several chunks' tables if no
  chunk writes to it this step; the blocks a chunk writes (those covering `[start, end)`) must
  appear in no other chunk's table. The kernel paths need no change (they already read through
  tables).
- `LLMEngine` passes prompt and sampled token ids to the scheduler. `RequestOutput` gains
  `num_cached_tokens` (prompt tokens reused at first admission); `EngineStats` gains
  `prefix_hit_tokens`, `prefix_query_tokens` and `computed_tokens` (every token run through the
  model so far: the deterministic measure of work the benchmark compares).
- Server: `--enable-prefix-caching`; responses report reused tokens in OpenAI's field
  `usage.prompt_tokens_details.cached_tokens`.
- Default off. vLLM's current engine turns it on by default because it costs almost nothing; here
  it stays off so Phases 3–5 numbers remain reproducible and Phase 6 compares on vs off
  explicitly.

## D-045: Phase 6 tests
Status: decided (delegated), pending review
Date: 2026-12-09
Phase: 6

Decision:
1. Hashes: deterministic; same tokens in a different prefix give a different hash; partial blocks
   get none.
2. Allocator: counts, hit revival from the free queue, eviction forgets the hash, reverse-order
   release, duplicate registration ignored, accounting invariants.
3. Scheduler: a second request with the same prompt hits after the first is computed; no hit in
   the same step; the hit stops at `known − 1`; a preempted request re-hits its own blocks;
   seeded random simulations with shared prefixes check at every step that block counts add up,
   that each written block has count 1, and that every request finishes.
4. `forward_paged`: shared read-only blocks allowed; a shared written block rejected.
5. Engine: with caching on, every request's tokens equal Phase 2 `generate` (greedy and seeded),
   including under preemption, with `prefix_hit_tokens > 0`.
6. Real model (`model` mark): prompts with a common system prompt, caching on = Phase 2 greedy.

## D-046: Phase 6 benchmark
Status: decided (delegated), pending review
Date: 2026-12-09
Phase: 6

Decision: `benchmarks/run_phase6.py` on the real model, caching off vs on, same run:
1. **Shared system prompt** (a long instruction block of a few hundred tokens) in front of
   Phase 4's 24 chat questions, 64 new tokens each, arriving (a) all at once and (b) staggered,
   one new request every 2 engine steps (step-based so the counts are deterministic).
2. **Control**: the same 24 questions with no shared prefix, to show the cost when nothing hits.
Metrics: prompt tokens actually computed, hit tokens and hit rate, steps, wall time, time to first
token (mean and p90, ms), and whether outputs match caching-off token for token.

# Phase 7: comparison, plots and the write-up

The user delegated Phases 5–7 on 2026-12-09; these decisions are recorded for review.

## D-047: What to compare against, and what can't run here
Status: decided (delegated), pending review
Date: 2026-12-09
Phase: 7

Context: The roadmap says "benchmarks vs HF/vLLM". This machine is a Windows laptop with no
GPU, no WSL and no Docker. vLLM supports Linux only; its CPU backend must be built from source on
Linux, and its real target is a CUDA GPU.

Options:
- A. Compare only against Hugging Face `transformers` (runs here) and document the vLLM run.
- B. Rent a GPU now for vLLM. Needs the user's account and money (D-019): not done unattended.
- C. Skip comparisons.

Decision: A. Two baselines that run here, in the same process and run as minivllm:
1. **HF one at a time**: `model.generate` per request (greedy, fp32, the library's default
   attention), the way most people first run a model.
2. **HF static batch**: all requests in one left-padded `generate` call: batching, but static
   (Chapter 6): the batch runs until its longest answer is done.

against **minivllm one at a time** (Phase 2 `generate`) and the **minivllm engine** (continuous
batching, paged cache, batched decode attention). Same 24 chat questions as Phases 4–5, up to 256
new tokens, stop at end-of-turn, same thread count, every system warmed up first; systems run in
alternating order twice and the two times averaged (drift control, Chapter 8.10).

Metrics: wall time, generated tokens, tokens per second, per-request latency (mean, p90), and
**output agreement**: for each request, whether minivllm's greedy tokens equal HF's, and if not,
where they first differ (both are fp32 greedy, but the two implementations add numbers in
different orders, so a near-tie between two tokens can flip: Chapter 3).

vLLM: `docs/gpu.md` gives the exact procedure (rent a GPU, start `vllm serve` and `minivllm.server`
with the same model, run `minivllm.loadgen` against each at the same request rates, and
`benchmarks/run_phase5.py --device cuda` for the kernel). The comparison is marked pending.

Why: An honest, reproducible comparison beats an unrunnable one. HF is the standard reference
implementation, so beating it shows the serving ideas, and matching its tokens shows correctness.
Using `transformers` in `benchmarks/` (not `src/`) keeps the engine itself free of it (D-003 is
unchanged for `src/`); it is already a dev dependency.

## D-048: Plots
Status: decided (delegated), pending review
Date: 2026-12-09
Phase: 7

Decision: `matplotlib` in a new `bench` dependency group (never imported by `src/`).
`benchmarks/make_plots.py` reads the saved `benchmarks/results/*.json` and writes PNGs to
`benchmarks/results/plots/`, so plots can be redrawn without re-running anything. One chart per
claim:
1. Phase 7: tokens per second for the four systems (the headline).
2. Phase 4: concurrent requests and memory, reserved vs on-demand allocation.
3. Phase 5: decode-step time vs batch size, loop vs batched attention.
4. Phase 6: prompt tokens computed and time to first token, prefix caching off vs on.

Why: Results stay data first (JSON + Markdown tables, as in every phase); plots are a view of them.

## D-049: The final write-up
Status: decided (delegated), pending review
Date: 2026-12-09
Phase: 7

Decision: `docs/phase7.md` (the comparison, like other phase reports), a **project report**
`docs/report.md` (one document a reviewer can read in 15 minutes: what was built, the evidence,
the numbers, the limits, what a GPU would add), the course's Chapter 11, and the README's results
section rewritten around the final numbers and plots.
