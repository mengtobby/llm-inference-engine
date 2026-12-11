# Chapter 13: Interview preparation

Everything here is drawn from Chapters 1–9. Phase 4 material is marked *Phase 4* so you can
find it if you studied the earlier version. Practise the pitches out loud, memorise the cheat
sheet, and answer each question yourself before reading the answer.

---

## 13.1 Being honest about how it was built

The README says all code is AI-written. Interviewers will find that, so say it first, plainly,
and steer to what you own:

> "I built it AI-native on purpose: an AI wrote the code, and I owned the engineering. Every design
> decision was written up with alternatives and trade-offs. For Phases 1 and 2 I approved each one
> before anything was built. For Phases 3 and 4 I delegated the decisions and reviewed them
> afterwards. There are 33 decision records in the repo. I can walk you through any line, and I can
> tell you why each choice was made and what it cost."

Then *prove* it by explaining things in depth (that's what this course is for). What you must be
able to do without notes: draw the architecture, derive the KV-cache size and the
memory-bound argument, trace the scheduler, explain the tolerance story, and read every
benchmark number, trace a preemption. Phases 3 and 4's decisions were delegated to the AI; once
you've reviewed D-019..D-033, you can say you reviewed and accepted (or changed) them. Until then,
say "delegated, and I'm reviewing them".

---

## 13.2 Pitches

### 30 seconds

> "I built a mini vLLM from scratch: a hand-written transformer forward pass for Qwen2.5-0.5B that
> matches Hugging Face (same top token everywhere, identical generated text), then a KV cache and sampling, then continuous batching with an
> OpenAI-compatible streaming server and a load generator. Each step is measured. The cache made
> decoding a flat 62 ms per token instead of growing with length, up to 15× faster requests.
> Batching gave 3.7× more throughput, and a paged KV cache with preemption raised cache
> utilisation from 50% to 95%, nearly doubling how many requests run at once, with answers proven
> identical at every step. Next is a Triton paged-attention kernel."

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
5. **Phase 4** *(Phase 4)*: the numbers showed reserved cache memory sitting empty, so the cache
   became a pool of 16-token blocks taken on demand via per-request block tables, with
   preemption by recomputation when the pool runs out (youngest first, which guarantees progress).
   On real chat answers in the same memory: 50% → 95% utilisation, 4.7 → 8.2 requests per step,
   43% fewer steps, 1.3–1.5× throughput; half the memory paged beat the full memory reserved.
6. **What's left**: half of a batch step is still the per-request attention loop, plus the paged
   gather copy (~6%). That's exactly what one batched paged-attention kernel (Phase 5) removes.

### 10 minutes

Use the one-page summary in [the course README](README.md) as the outline: premise → Phase 1
(with the tolerance story) → Phase 2 (with the cache maths) → Phase 3 (draw the flattened batch,
trace the scheduler, show the server diagram) → Phase 4 (the waste numbers, a block table and the
slot formula, a preemption trace, the liveness argument) → measurements → limitations → roadmap.

---

## 13.3 Numbers to know cold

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
| *Phase 4* workload | 24 chat questions, max_tokens 256, natural stops; answers 8–256 tokens (13 stopped early, 11 hit the cap) |
| *Phase 4* same 2,048 slots | reserve vs on demand: held memory used 50% → 95%; requests per step 4.7 → 8.2; steps 776 → 446; 1.3–1.5× tokens/s; 8 preemptions, 1,441 recomputed tokens |
| *Phase 4* half memory | 1,024 slots on demand: 680 steps (vs 776 reserved at 2,048), 1.16–1.17× tokens/s, 27 preemptions |
| *Phase 4* block size | 1 / 16 / 256 → used 100% / 95% / 54% of held memory; 437 / 446 / 600 steps |
| *Phase 4* gather copy | +6% on a batch-16 decode step with 256-token histories (paired timing) |
| Block | 16 tokens × 24,576 B = 393 KB fp32; default pool 1,024 blocks ≈ 403 MB |
| Tests | 212 fast (CI) + 29 real-model = 241; 96% coverage |

---

## 13.4 Whiteboard exercises (do these with a pen)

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
9. *Phase 4* **Slot formula**: block size 4, table (9, 1, 6): slots of positions 0, 5, 10?
   (36, 5, 26.)
10. *Phase 4* **Capacity**: pool 2,048 slots, block 16, requests with 37-token prompts and
    max_tokens 256. Reserved: worst case 292 slots = 19 blocks → 6 fit. On demand, if a request
    averages 37 + 80 tokens while running: ~8 blocks each → ~16 fit (the measured 8.2 includes the
    tail of the run).
11. *Phase 4* **Trace a preemption** (Chapter 8.7), then redo it with one more block.

---

## 13.5 Question bank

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
(quadratic). Preallocation reserves worst-case space that may go unused. Paging (Phase 4) fixes
it: one preallocated pool, but handed out in blocks as tokens are actually written.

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

**Why did Phase 3 reserve worst-case memory?** No running request can run out, so no preemption
is needed. Cost: ~20% reserved-but-empty even without early stops, half on real chat answers
(Phase 4's measurement); fewer users fit. Phase 4 replaced it with on-demand blocks.

**What is preemption, and when would you need it?** Taking memory back from a running request,
then recomputing or swapping its cache back later. Needed once memory is allocated on demand
(paging) and runs out. Phase 4 does it by recomputation (details below).

**Why is continuous only 1.2× static here?** CPU steps get cheaper with fewer requests, partly
refunding static's empty seats. On a GPU step cost is nearly flat in batch size, so the gap should
grow.

**Throughput up 3.5× but each user slower. Good?** It's the operator's trade-off: set batch size and
budget to meet a latency SLO (e.g. p99 TPOT < 100 ms) at maximum throughput.

**Your batch-16 step is 253 ms but a 16-token forward is 129 ms. Why?** 384 small per-request
attention calls per step (24 layers × 16), with Python and validation overhead. Paging (Phase 4)
didn't change that loop; the fix is one batched attention kernel over the paged pool (Phase 5);
on GPU also CUDA graphs to cut launch overhead.

### Paged KV cache *(Phase 4)*

**What problem does paging solve?** Contiguous per-request caches must be sized for the worst
case: memory reserved for tokens not yet written, for tokens never written (early stops), and
(in a fixed pool) external fragmentation. Measured: half of held memory empty on real chat
answers. Admission is limited by reserved memory, so fewer requests share each pass.

**Explain the paged KV cache in one breath.** One preallocated pool of fixed-size blocks (16
tokens each, all layers, K and V); each request has a block table listing its blocks; it takes a
new block only when it crosses into one; any free block serves any request.

**How do you find a token's K/V?** `slot = table[p // B] * B + p % B`. Then index the pool,
viewed as a flat list of slots per layer.

**Where's the remaining waste?** Internal fragmentation: at most B − 1 empty slots in each
request's last block (measured ~7.5 per request at B = 16).

**How did you choose the block size?** 16, vLLM's default. Smaller wastes less but means longer
tables and more scattered reads; larger wastes more: at 256 the utilisation fell to 54%, about as bad as
worst-case reservation. The sweep showed 1–16 nearly equal in steps (437–446).

**What does the allocator look like?** A deque free list: allocate pops from the left,
all-or-nothing; free validates the whole list, then appends. O(1). No search for contiguous
space because paging makes position irrelevant.

**Why all-or-nothing allocation?** A partial allocation would hold memory while the request
still can't run. **Why validate before freeing?** A double free would later hand one block to two
requests: silent K/V corruption, the worst kind of bug.

**How does attention read a paged history?** On this CPU: gather the request's slots into a
contiguous copy (`index_select`), then the unchanged Phase 1 attention. A GPU PagedAttention
kernel instead follows the table inside the kernel and reads blocks in place.

**What does the gather cost?** Measured with paired timing: ~6% of a batch-16 decode step at
256-token histories (~100 MB copied per step). Bandwidth explains ~2%; the rest is per-call
overhead (384 gathers per step, 768 `index_select` calls), an inference. It grows with history and batch, which is why
Phase 5 removes it.

**What happens when the pool runs out?** Preempt the most recently admitted running request:
free its blocks, set its computed count to 0, put it at the front of the waiting queue. It keeps
its generated tokens; when re-admitted it recomputes its cache in one (chunked) prefill and
continues.

**Why recompute instead of swap?** Swap needs a second memory tier (GPU → CPU RAM) and copy
bandwidth; here the cache already is in CPU RAM. Recompute needs no new machinery (the scheduler's
known/computed rule handles it) and prefill is the efficient kind of work. vLLM's V1 engine also
recomputes by default.

**How does recompute fall out of your scheduler?** Requests are described by known (prompt +
generated) and computed (cached) tokens, and get `min(known − computed, budget)` each step.
Preemption only sets computed = 0; the same rule then schedules a prefill over everything and the
last chunk samples.

**Does preemption change answers?** No. Each request keeps its own seeded generator, which is
untouched, and the recomputed cache holds the same tokens at the same positions (equal up to
floating-point rounding, since a batched prefill sums in a different order). Tests
check that engine output under forced preemption equals Phase 2 exactly, greedy and seeded, and
on the real model; the benchmark's 27-preemption run produced identical answers.

**Why preempt the youngest?** It usually has the least computed work (cheapest to redo), and it keeps
FCFS: older requests are never disturbed by newer ones.

**Can it deadlock or livelock?** No. The oldest running request is served first and only preempts
younger ones; at worst it runs alone, and every request is checked at submission to fit the pool
alone. So the oldest always finishes; induct. Thrashing (lots of recomputation) is possible in a
far-too-small pool, but progress continues; the benchmark counts recomputed tokens.

**Why no admission in a step that preempted?** The victim, now at the queue's front, would be
re-admitted into memory the running requests are about to need, then preempted again: churn.

**Why did throughput rise less than the step count fell?** 43% fewer steps (1.74× more requests
per step), but on a CPU a bigger step costs more, and recomputation added about a third more
tokens processed (1,441 on top of ~4,560), all as prefill.
Throughput rose 1.3–1.5×. On a GPU, step cost is nearly flat in batch size, so the gain should be
closer to the step ratio.

**How did you test the paged path?** Against Phase 3's contiguous forward with **shuffled** block
tables (adjacent tables would hide a bug that ignores the table); engine vs Phase 2 under pools
that force preemption; random scheduler simulations checking block accounting every step. And a
review found two rules ("requeue first", "no admission after preempting") that tests didn't pin:
breaking either (deleting the admission check, or requeueing at the back) kept everything green, so a test with another request already waiting was added.

**Your timings vary 2× between runs. How can you claim anything?** I rest conclusions on
deterministic counts (steps, requests per step, waste, preemptions: identical in all runs),
compare configurations only within one run (ratios were 1.29–1.46×), and time small differences
(the gather) in alternating pairs so drift cancels.

**What would you add next to the memory system?** Prefix caching (share blocks of identical
prompt prefixes via reference counts and block hashing: Phase 6), a free-block watermark, smarter
victim choice (e.g. by priority), and on GPU swapping as an alternative to recompute for long
histories.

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
| PagedAttention | KV cache in fixed-size blocks allocated on demand, with a block table per request; near-zero waste | Phase 4 done (block pool + tables; attention via a gather copy, not a kernel) |
| Fused attention kernels | One kernel handles all requests' attention (FlashAttention-style tiling, online softmax) | Phase 5 (Triton) |
| Prefix caching | Reuse KV blocks of shared prompt prefixes (system prompts) | Phase 6 |
| Preemption | Recompute or swap requests out when memory runs out | Phase 4: recompute, youngest first |
| In-place paged attention kernel | Reads K/V blocks where they live; no gather copy | Phase 5 (Triton) |
| CUDA graphs | Record a decode step once, replay it, removing per-kernel launch overhead | Future (GPU) |
| Quantization, tensor parallelism, speculative decoding | Smaller weights; multi-GPU; draft-and-verify to emit several tokens per step | Out of scope |

---

## 13.6 Limitations to state before they're asked

- CPU fp32 only so far; no GPU numbers; no bf16.
- Paged attention gathers each history into a copy every step (~6% of a batch-16 step here).
- Per-request attention loop costs half of a batch-16 step.
- FCFS only; no priorities; preemption is recompute-only, youngest first, no watermark.
- Shared prompt prefixes recomputed per request.
- No chat endpoint (send ChatML text to `/v1/completions`), no auth or rate limiting.
- Benchmarks are laptop runs: wall-clock speed varies up to 2× between runs, so conclusions use
  deterministic counts and within-run ratios; the load generator shares the CPU with the server.

## 13.7 Questions to ask the interviewer

- "How do you trade TTFT against throughput in your serving stack? Do you use chunked prefill?"
- "Where is your inference bottleneck today: memory bandwidth, KV capacity, or scheduling
  overhead?"
- "How often do you preempt in production, and do you recompute or swap?"
- "How do you validate numerical correctness when you change kernels or precision?"
