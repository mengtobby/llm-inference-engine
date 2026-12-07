# Chapter 9: Interview preparation

Everything here is drawn from Chapters 1–8. Practise the pitches out loud, memorise the cheat
sheet, and answer each question yourself before reading the answer.

---

## 9.1 Being honest about how it was built

The README says all code is AI-written. Interviewers will find that, so say it first, plainly,
and steer to what you own:

> "I built it AI-native on purpose: an AI wrote the code, and I owned the engineering. Every design
> decision was written up with alternatives and trade-offs. For Phases 1 and 2 I approved each one
> before anything was built. For Phase 3 I delegated the decisions and reviewed them afterwards.
> There are 25 decision records in the repo. I can walk you through any line, and I can
> tell you why each choice was made and what it cost."

Then *prove* it by explaining things in depth (that's what this course is for). What you must be
able to do without notes: draw the architecture, derive the KV-cache size and the
memory-bound argument, trace the scheduler, explain the tolerance story, and read every
benchmark number. Phase 3's decisions were delegated to the AI; once you've reviewed D-019..D-025,
you can say you reviewed and accepted (or changed) them.

---

## 9.2 Pitches

### 30 seconds

> "I built a mini vLLM from scratch: a hand-written transformer forward pass for Qwen2.5-0.5B that
> matches Hugging Face (same top token everywhere, identical generated text), then a KV cache and sampling, then continuous batching with an
> OpenAI-compatible streaming server and a load generator. Each step is measured. The cache made
> decoding a flat 62 ms per token instead of growing with length, up to 15× faster requests.
> Batching gave 3.7× more throughput, with answers proven identical to the unbatched path. Next
> is a paged KV cache and a Triton attention kernel."

### 2 minutes (add the why)

1. **Premise**: generating a token reads all the weights (2 GB) but does only ~1 GFLOP, so decode
   is memory-bound. I measured it: 1 token 62 ms, 16 tokens 108 ms.
2. **Phase 1**: forward pass with explicit positions, split-half RoPE, copy-free GQA. Proven
   against HF per layer: same top token everywhere, identical greedy text, logits within 1.5e-4.
   And I derived the tolerance from fp32 precision at the model's ~1,700-sized activations
   instead of guessing it.
3. **Phase 2**: preallocated KV cache, one function for prefill and decode. Per-token cost flat;
   27× per token at 512-token prompts, 14.9× whole request (Amdahl: prefill is unchanged).
4. **Phase 3**: flattened batch (row-wise ops once, attention per request), an iteration-level
   scheduler with chunked prefill and worst-case reservations, a synchronous engine, an async
   bridge to a FastAPI SSE server. 3.7× throughput; continuous 1.2× static on a CPU.
5. **What the numbers exposed**: 20% of reserved cache memory is empty, and half of a batch-16 step
   is the per-request attention loop. That's exactly why the next phases are paged KV and a single
   batched attention kernel.

### 10 minutes

Use the one-page summary in [the course README](README.md) as the outline: premise → Phase 1
(with the tolerance story) → Phase 2 (with the cache maths) → Phase 3 (draw the flattened batch,
trace the scheduler, show the server diagram) → measurements → limitations → roadmap.

---

## 9.3 Numbers to know cold

| Fact | Value |
|---|---|
| Model | Qwen2.5-0.5B-Instruct: 24 layers, hidden 896, 14 Q heads / 2 KV heads (7:1 GQA), head dim 64, MLP 4,864, vocab 151,936, 32,768 positions, tied embeddings, RoPE θ = 1e6 |
| Parameters | 494,032,768 (MLP 63.5%, embeddings 27.6%, attention 8.9%) |
| Weights in fp32 / bf16 | ~2 GB / ~1 GB |
| KV cache per token | 2 × 24 × 2 × 64 = 6,144 numbers = 24 KB fp32, 12 KB bf16 (7× more without GQA) |
| FLOPs per token | ~2 × params ≈ 1 GFLOP |
| Laptop | ~299 GFLOP/s, ~46 GB/s → ridge ~6.5 FLOPs/byte → crossover ~13 tokens per pass |
| Floors, one token | memory ~43 ms, compute ~3.3 ms; measured 62 ms |
| Phase 1 parity | max logit diff 1.5e-4 (bar 1e-3), same argmax, identical 50-token greedy |
| Phase 2 | decode ~62 ms/token flat; 2.8× / 6.9× / 14.9× at prompts 16 / 128 / 512; 27× per token at 512 |
| Phase 3 engine | 16.6 → 61.9 tokens/s at batch 16 (3.7×) |
| Phase 3 server | 14.7 → 51.4 tokens/s at 16 users (3.5×); TPOT 63 → 239 ms; TTFT p50 2.46 s; ITL p99 1.38 s |
| Continuous vs static | 41.3 vs 34.1 tokens/s (1.2×); mean latency 6.3 vs 7.6 s (−17%) |
| Cache waste | used/reserved ≈ 0.81 even with no early stops |
| Step breakdown, batch 16 | 253 ms step = 129 ms shared + 124 ms per-request attention (49%) |
| Tests | 173 fast (CI) + 28 real-model; 95% coverage |

---

## 9.4 Whiteboard exercises (do these with a pen)

1. **KV cache size** for a model: `2 × layers × kv_heads × head_dim × bytes`. Qwen 0.5B bf16 → 12 KB.
   Then: how many 4k-token users fit in 20 GB of cache? 20 GB ÷ (4,096 × 12 KB) ≈ 400 users.
2. **Decode time lower bound**: weight bytes ÷ bandwidth. 1 GB (bf16) on 300 GB/s ≈ 3.3 ms/token
   at batch 1.
3. **Arithmetic intensity** of a T-token pass: 2·P·T FLOPs ÷ (P × bytes per weight) = 2T ÷ bytes.
   Crossover T = ridge × bytes ÷ 2.
4. **Parameter count** of one attention block or MLP from the config (Chapter 2).
5. **Trace the scheduler** for three requests with a given budget and memory limit (Chapter 6).
6. **Sampling**: apply temperature, top-k, top-p to 4 logits by hand (Chapter 5).
7. **Little's law**: given concurrency and E2E latency, predict throughput.
8. **Draw** the flattened batch and the AsyncEngine diagram.

---

## 9.5 Question bank

### Fundamentals

**What is a forward pass?** One run of the model: token IDs in, a logit for every vocabulary token
at every position out. Embedding → 24 × (attention + MLP, pre-norm, residual) → final norm →
lm_head.

**Why is generating one token at a time slow?** Memory-bound: ~2 GB of weight reads for ~1 GFLOP
of math. Reading takes ~43 ms on the laptop, math ~3 ms. Measured 62 ms.

**What is arithmetic intensity?** FLOPs per byte moved. For a T-token pass ≈ T/2 in fp32. Below the
machine's ridge point (~6.5 here), memory-bound.

**Prefill vs decode?** Prefill: whole prompt in one pass, compute-bound, sets TTFT. Decode: one
token per pass, memory-bound, sets TPOT.

**Where are the parameters?** 63.5% MLP, 27.6% embedding (shared with the output head), 8.9%
attention.

### Model architecture

**What is attention?** Each token's query is compared (dot product, scaled by 1/√d) with keys of
itself and earlier tokens; softmax gives weights; output is the weighted sum of values. Multi-head
runs it in parallel subspaces.

**Why scale by √d?** Dot products of d-dim unit-variance vectors have variance d. Unscaled, softmax
saturates (one-hot) and gradients vanish in training.

**Why subtract the max in softmax?** Prevents exp overflow; softmax is shift-invariant. Applied
block by block, it's FlashAttention's online softmax.

**What is GQA and why?** Groups of query heads share one KV head (7:1 here). The KV cache and its
memory traffic shrink 7×. Implement it without copying K/V, or you lose the benefit.

**What is RoPE?** Rotating q and k pairs by position-proportional angles at several frequencies;
their dot product then depends only on relative distance. No learned parameters.

**Split-half vs interleaved RoPE?** Which dimensions pair up: (i, i+d/2) vs (2i, 2i+1). Equivalent
up to a weight permutation, so use what the model was trained with (Qwen: split-half). The wrong
one gives fluent garbage.

**RMSNorm vs LayerNorm?** No mean subtraction, no bias. Cheaper, works as well. Computed in fp32.

**Pre-norm vs post-norm?** Pre-norm normalises each block's input and leaves the residual stream
untouched, which keeps deep models stable.

**SwiGLU?** `down(silu(gate(x)) * up(x))`: a gated MLP, better quality per parameter.

**Tied embeddings?** The input embedding matrix doubles as the output head. Saves 136M parameters
here, and we share the tensor rather than copying it.

**Qwen-specific quirks?** Biases on Q/K/V (only), large vocabulary, θ = 1e6, ChatML chat format.

### Correctness

**How did you verify correctness?** Oracle testing against HF: per component, per layer, logits,
argmax, 50-token greedy; tiny random models with randomised biases/norms for fast CI; real-model
tests on 5 diverse prompts; mutation testing; a profiler test for hidden copies. Then each later
phase is tested against the previous one.

**Why not require exact equality?** Floating-point addition isn't associative; different
summation orders round differently. HF's own two attention paths disagree by up to 5.9e-5.

**How did you choose the tolerance?** Measured: massive activations ~1,700, where an fp32 ULP is
~1.2e-4. 1e-3 ≈ 8 ULPs: 7× above our worst error, 2,000× below a RoPE bug, 6× below the
smallest top-1/top-2 gap. The original 1e-4 was picked before measuring.

**What changes in bf16?** 8 significant bits: at 1,700 the ULP is 8. Accumulate in fp32 and
re-derive tolerances.

**Hardest bug?** Attention silently copied K/V 7× via broadcasting inside a batched matmul. Right
numbers; found only with the profiler. Fixed by folding query groups into rows; now guarded by a
test.

**How do you know batching doesn't change answers?** Every request in the batched engine equals
the single-request path token for token, under many scheduler settings, greedy and seeded, and on
the real model. Each request has its own RNG. Logits get a tolerance (summation order changes
with row count); tokens must be exact.

### KV cache

**What is it and why is it valid?** Stored keys/values of past tokens per layer. Valid because
causal attention means past tokens' K/V never change.

**Why not cache queries?** Only the newest token's query is used.

**Why cache after RoPE?** Positions never change; rotate once.

**Size?** 2 × layers × KV heads × head dim × bytes per token: 12 KB bf16 here.

**Why preallocate, and what does it cost?** Concatenation copies the whole cache every step
(quadratic). Preallocation reserves worst-case space that may go unused. Paging fixes it.

**Why did the whole request get 14.9× but per token 27×?** Prefill is identical in both modes
(Amdahl's law).

**What breaks if you get positions wrong with a cache?** RoPE rotations and the causal mask both
use positions. Off-by-one gives subtly wrong logits; the per-step logit test catches it.

### Sampling

**Temperature, top-k, top-p?** Divide logits by T; keep the k best; keep the smallest top set with
cumulative probability ≥ p. Applied in that order (HF/vLLM), and order matters (worked example in
Chapter 5).

**Why one generator per request?** Reproducible per seed, and batch neighbours can't change your
random draws.

**Numerical trap?** Tiny temperatures overflow; shift by the max before dividing.

### Batching and scheduling

**What is continuous batching?** Re-deciding the batch every step (Orca's iteration-level
scheduling): finished requests leave and waiting ones join immediately.

**Why does batching speed up decode?** The weight read is shared across B tokens; intensity grows
with B until compute-bound.

**How do you batch different lengths without padding?** Flatten all new tokens into one [T,
hidden] matrix; row-wise ops run once; attention per request against its own cache (vLLM's kernel
does this in one launch using block tables).

**Explain your scheduler.** known vs computed counters; each step a request gets min(known −
computed, budget left); running first, then FCFS admission under max_num_seqs, a 512-token budget,
and worst-case cache reservation; head-of-line blocking to avoid starvation; chunked prefill
falls out of the rule.

**What is chunked prefill and its trade-off?** Splitting long prompts across steps under a
token budget. Smaller budget → shorter decode stalls (better ITL) but slower prompts (worse TTFT).
My 1.4 s ITL p99 at 16 users shows a large-budget stall.

**Why reserve worst-case memory?** No running request can run out, so no preemption is needed.
Cost: ~20% reserved-but-empty even without early stops; fewer users fit.

**What is preemption, and when would you need it?** Pausing a running request to free memory, then
recomputing or swapping its cache back. Needed once memory is allocated on demand (paging) and
runs out.

**Why is continuous only 1.2× static here?** CPU steps get cheaper with fewer requests, partly
refunding static's empty seats. On a GPU step cost is nearly flat in batch size, so the gap should
grow.

**Throughput up 3.5× but each user slower. Good?** It's the operator's trade-off: set batch size and
budget to meet a latency SLO (e.g. p99 TPOT < 100 ms) at maximum throughput.

**Your batch-16 step is 253 ms but a 16-token forward is 129 ms. Why?** 384 small per-request
attention calls per step (24 layers × 16), with Python and validation overhead. Fix: one batched
attention kernel over a paged pool (Phases 4–5); on GPU also CUDA graphs to cut launch overhead.

### Serving

**Why run the step in a thread? What about the GIL?** The step blocks for 60–250 ms. In the event
loop it would freeze all connections. PyTorch releases the GIL in heavy ops, so the loop stays
responsive.

**How do you avoid races without locks?** Only the loop task mutates the engine, only between
steps; handlers enqueue adds/aborts; outputs go through per-request queues; the worker thread runs
only `step()`.

**What happens when a client disconnects?** Streaming: the generator closes, its `finally` queues
an abort; non-streaming: a 100 ms disconnect poll cancels the collector. The seat and cache
reservation are freed before the next step.

**What is SSE?** Server-Sent Events: `text/event-stream`, one `data: {...}` per token, `data:
[DONE]` at the end. Errors after the 200 header become an error event.

**Why the OpenAI API?** Tool compatibility, and the same load generator can benchmark vLLM.

**What would you need to expose it publicly?** Authentication, rate limiting, request size
limits, TLS, timeouts. It binds to 127.0.0.1 by default for that reason.

### Measurement

**TTFT, TPOT, ITL?** First-token wait; average gap after the first; individual gaps (stalls).

**Why p99?** Averages hide the worst experiences; at scale 1% is many users.

**Closed vs open loop? Coordinated omission?** Closed: fixed in-flight count, so a slow server
slows the test and hides queueing. Open: Poisson arrivals regardless, revealing queue growth.

**How do you sanity-check results?** Little's law (throughput ≈ concurrency ÷ latency), floors from
bandwidth/compute, consistency between engine-only and server numbers.

**How did you make comparisons fair?** Warm-up discarded; medians of repeats where timings were
repeated (Phase 2, step breakdown); Phase 3 workloads are single runs, quoted as ±15%; fixed
threads; identical work (greedy, ignore_eos); same token budget for engine and server runs;
machine info recorded.

### Design and process

**Why plain functions instead of nn.Module?** Inference only; explicit inputs (especially
positions) are visible and testable; no hidden state.

**Why is positions an explicit input?** With a cache and in batches, tokens aren't at 0..T−1.
That one choice let Phases 2 and 3 reuse Phase 1 untouched.

**Where did you break immutability, and why?** KV cache buffers (copying per step would be
quadratic) and engine bookkeeping (a scheduler updates state every step; single-threaded owner).
Everything handed out is frozen.

**Why CPU first?** Free, exact fp32 debugging; the memory-bound effects already show. Device-agnostic
code makes the GPU rerun a flag.

**What would you change with hindsight?** (Your choice. Good candidates:) a smaller default token
budget to cut decode stalls; moving input validation off the hot path for GPU; measuring a
Poisson-arrival run for the server too.

### How it compares with vLLM

**What does vLLM do that you don't (yet)?**

| vLLM feature | What it does | This project |
|---|---|---|
| PagedAttention | KV cache in fixed-size blocks allocated on demand, with a block table per request; near-zero waste | Phase 4 |
| Fused attention kernels | One kernel handles all requests' attention (FlashAttention-style tiling, online softmax) | Phase 5 (Triton) |
| Prefix caching | Reuse KV blocks of shared prompt prefixes (system prompts) | Phase 6 |
| Preemption | Recompute or swap requests out when memory runs out | Needed after Phase 4 |
| CUDA graphs | Record a decode step once, replay it, removing per-kernel launch overhead | Future (GPU) |
| Quantization, tensor parallelism, speculative decoding | Smaller weights; multi-GPU; draft-and-verify to emit several tokens per step | Out of scope |

---

## 9.6 Limitations to state before they're asked

- CPU fp32 only so far; no GPU numbers; no bf16.
- Worst-case reservation wastes ~20% of reserved cache memory (more with early stops).
- Per-request attention loop costs half of a batch-16 step.
- FCFS only; no priorities, no preemption.
- Shared prompt prefixes recomputed per request.
- No chat endpoint (send ChatML text to `/v1/completions`), no auth or rate limiting.
- Benchmarks are single laptop runs (±15%), with the load generator on the same CPU as the server.

## 9.7 Questions to ask the interviewer

- "How do you trade TTFT against throughput in your serving stack? Do you use chunked prefill?"
- "Where is your inference bottleneck today: memory bandwidth, KV capacity, or scheduling
  overhead?"
- "How do you validate numerical correctness when you change kernels or precision?"
