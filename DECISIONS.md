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
