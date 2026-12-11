# Chapter 13: Interview preparation

Everything here is drawn from Chapters 1–12. Material from later phases is marked *Phase 4*,
*Phase 5*, *Phase 6* or *Phase 7* so you can find it if you studied an earlier version. Practise
the pitches out loud, memorise the cheat sheet, and answer each question yourself before reading
the answer.

---

## 13.1 Being honest about how it was built

The README says all code is AI-written. Interviewers will find that, so say it first, plainly,
and steer to what you own:

> "I built it AI-native on purpose: an AI wrote the code, and I owned the engineering. Every design
> decision was written up with alternatives and trade-offs. For Phases 1 and 2 I approved each one
> before anything was built. For Phases 3 to 7 I delegated the decisions and reviewed them
> afterwards. There are 49 decision records in the repo. I can walk you through any line, and I can
> tell you why each choice was made and what it cost."

Then *prove* it by explaining things in depth (that's what this course is for). What you must be
able to do without notes: draw the architecture, derive the KV-cache size and the
memory-bound argument, trace the scheduler, explain the tolerance story, and read every
benchmark number, trace a preemption, run the online softmax by hand, and explain why a prefix
cache hit is correct. Phases 3 to 7's decisions were delegated to the AI; once you've reviewed
D-019..D-049, you can say you reviewed and accepted (or changed) them. Until then,
say "delegated, and I'm reviewing them".

Two more honesty points that come up in GPU-heavy interviews *(Phase 5, Phase 7)*:

- **The Triton kernel has never run on a GPU.** It is proven correct in Triton's interpreter (on
  the CPU, in CI, on every push), but its speed is unmeasured. Say so before you're asked: "the
  kernel is correct at Qwen's real shapes; its GPU timing is pending a rental, and the exact
  procedure is written down."
- **The vLLM comparison is a procedure, not a result.** vLLM needs Linux and a GPU; this laptop
  has neither. The Hugging Face comparison is real and ran here.

---

## 13.2 Pitches

### 30 seconds

> "I built a mini vLLM from scratch: a hand-written transformer forward pass for Qwen2.5-0.5B that
> matches Hugging Face (same top token everywhere, identical generated text), then a KV cache and sampling, then continuous batching with an
> OpenAI-compatible streaming server and a load generator. Each step is measured. The cache made
> decoding a flat 62 ms per token instead of growing with length, up to 15× faster requests.
> Batching gave 3.7× more throughput, and a paged KV cache with preemption raised cache
> utilisation from 50% to 95%, nearly doubling how many requests run at once. Then a Triton
> paged-attention kernel plus a batched CPU path (1.9× faster decode steps), prefix caching (a
> shared system prompt: 4× faster time to first token), and a head-to-head with Hugging Face: the
> same 3,700 tokens exactly, the same speed one at a time, and 4.6× faster with continuous
> batching."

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
6. **Phase 5** *(Phase 5)*: half of a batch step was the per-request attention loop. Decode rows
   now go through one batched path (one gather each for keys and values, one `einsum` each for
   scores and output) on CPU: 1.9× faster at batch 16 (median of paired timings), 1.41× end to end, 6× fewer operator calls. For GPUs, a Triton kernel reads
   K/V blocks in place through the block table with an online softmax, one program per (sequence,
   KV head) so GQA's shared keys are read once. Proven in Triton's interpreter, plus deliberate
   bugs that the tests caught.
7. **Phase 6** *(Phase 6)*: real traffic repeats prompt starts (system prompts). Full blocks get a
   chained SHA-256 fingerprint; a new request reuses matching blocks by reference count; free
   blocks keep their contents until memory is needed. With a 320-token system prompt: 86% less
   prompt compute, time to first token 18.4 s → 4.5 s, identical outputs.
8. **Phase 7** *(Phase 7)*: against Hugging Face on 24 real chat requests: the same 3,700 tokens
   exactly; one at a time we tie (1.02×, both read 2 GB of weights per token); batched we're 4.56×
   faster than one at a time, and versus HF's static batch the throughput is similar but the mean
   request finishes at 31 s instead of 56 s, because short answers leave early.

### 10 minutes

Use the one-page summary in [the course README](README.md) as the outline: premise → Phase 1
(with the tolerance story) → Phase 2 (with the cache maths) → Phase 3 (draw the flattened batch,
trace the scheduler, show the server diagram) → Phase 4 (the waste numbers, a block table and the
slot formula, a preemption trace, the liveness argument) → Phase 5 (the profile that motivated it,
the online softmax on the board, the kernel's grid, how it was proven without a GPU) → Phase 6
(causality argument, chained hash, reference counts, the one-step registration rule visible in
the data) → Phase 7 (fairness rules, the four-system table, what not to claim) → limitations →
what a GPU run would add. The [project report](../report.md) is this outline written out.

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
| *Phase 5* decode step | loop vs batched, 256-token histories: B1 204/185 ms (1.0×), B4 1.2×, B8 1.5×, B16 416/247 ms (**1.9×**); speedups are medians of paired ratios, not ratios of the medians; logits identical |
| *Phase 5* end to end | Phase 4 chat workload: 111 s → 78.6 s, 33.3 → 47.1 tokens/s (**1.41×**); same 446 steps, identical outputs |
| *Phase 5* profile | operator calls per batch-16 step 50,264 → 8,392 (6×); gathers and attention products 768 → 48 calls each |
| *Phase 5* kernel | grid (sequences × KV heads); Qwen: group 7 padded to 8; one interpreted call ≈ 21 s; mutation tests: 10 of 17 fail for each bug |
| *Phase 6* workload | 320-token system prompt + 24 questions = 8,184 prompt tokens; 64 new tokens; block 16 |
| *Phase 6* all at once | computed tokens 9,171 → 2,131; hit rate 86% (7,040 = 22 × 320); TTFT mean 18.4 → 4.5 s, p90 33.3 → 6.7 s; 2.7× tokens/s |
| *Phase 6* staggered | hits 23 × 320; TTFT 1.63 → 0.31 s (5.3×) |
| *Phase 6* control | default template: 160 hit tokens (10 × 16); 3.8 → 3.6 s; no cost |
| *Phase 7* | 3,700 identical tokens across 4 systems; HF 1-at-a-time 244 s / 15.1 tok/s; ours 239 s (1.02×); HF static batch 55.6 s (4.40×); engine 53.6 s (4.56×); mean finish 84 / 84 / 56 / **31 s** |
| Tests | 324 fast (CI) + 31 real-model = 355; 96% coverage (fast suite) |
| Decisions | D-001..D-049 (49); D-019 onward delegated |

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
12. *Phase 5* **Online softmax by hand**: scores `[1, 3 | 2, 5]`, values `[10, 20 | 30, 40]`, two
    blocks. Carry `(m, l, acc)` through both blocks and check against the two-pass answer
    (36.88; Chapter 9.4).
13. *Phase 5* **Kernel grid**: how many programs does one decode step launch per layer for 16
    requests on Qwen? (16 × 2 KV heads = 32.) How many times is each K/V block read per program,
    and why not one program per query head? (Once; per query head would read it 7×.)
14. *Phase 5* **Batched slots**: block size 4, A has table (3, 1) and 6 tokens, B has (0,) and 2.
    Write the `slots` and `mask` rows (Chapter 9.6).
15. *Phase 6* **Cache hit length**: block 16, a 341-token prompt whose first 320 tokens are shared
    and already cached. How many tokens hit? (`(341 − 1) // 16 = 21` blocks are candidates; 20 are
    shared → 320 tokens hit, 21 computed.) What if the prompt were exactly the 320 shared tokens?
    (`319 // 16 = 19` blocks → 304 hit, 16 computed: the last token must be run.)
16. *Phase 6* **Why 22, not 23?** Explain from the step budget why request 1 missed (Chapter
    10.10).
17. *Phase 7* **Static vs continuous finish times**: 4 requests needing 10, 10, 10, 100 tokens,
    all batched. Static: everyone finishes at step 100 (mean 100). Continuous: 10, 10, 10, 100
    (mean 32.5). Same tokens, same throughput, very different waiting.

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

**What would you add next to the memory system?** Prefix caching (done in Phase 6), a free-block
watermark, smarter victim choice (e.g. by priority), and on GPU swapping as an alternative to
recompute for long histories.

### Attention kernels and the GPU *(Phase 5)*

**What did Phase 5 change, in one sentence?** Decode attention for all requests in a step now
happens in one batched path (a batched PyTorch gather, the default everywhere) or one Triton
kernel launch that reads the paged cache in place (chosen with `attention="triton"`; meant for
GPUs) instead of one gather and one attention call per request per layer.

**Why did you build it? What evidence?** Phase 3's step breakdown: at batch 16, 124 ms of a
253 ms step was the per-request attention loop. Phase 4 added a gather copy (~6%). The profile
confirmed it: 50,264 operator calls in one loop step, 768 of them gathers.

**How does a GPU run code, in two sentences?** Thousands of simple cores grouped into streaming
multiprocessors run the same small program (a *kernel*) on many pieces of data at once; you
launch a *grid* of program instances, each finds its piece by its program id. Each launch costs
microseconds, and global memory (HBM) is fast but far, so good kernels read each byte once and do
as much as possible per launch.

**What is Triton and why use it instead of CUDA?** A Python-embedded language from OpenAI where
you write one program over *blocks* of data (`tl.arange`, `tl.load` with masks) and the compiler
handles threads, memory coalescing and registers. Far less code than CUDA for a decode kernel,
used by vLLM and PyTorch itself; the trade-off is less control than hand-written CUDA.

**Explain the online softmax.** Keep a running max `m`, a running sum `l` of `exp(s − m)` and a
running weighted sum `acc` of `exp(s − m)·v`. When a block brings a bigger max, multiply the old
`l` and `acc` by `alpha = exp(m_old − m_new)` before adding the new block's terms; at the end
output `acc / l`. It's exact (algebra, not approximation) and visits each block once, so the
kernel never stores all scores or reads the cache twice. (Do the example on the board.)

**What happens if you forget the rescale?** Silent wrong answers: blocks summed relative to
different maxima. I deleted it on purpose (mutation test): 10 of 17 tests failed. The 7 survivors
(5 validation tests and 2 tests that check Triton isn't imported unless asked for) never reach the arithmetic.

**Why is the grid (sequence, KV head) and not (sequence, query head)?** GQA: 7 query heads share
one KV head in Qwen. One program per KV head loads each K/V block once and uses it for all 7; per
query head would read the same bytes 7 times, and decode attention is memory-bound.

**Why pad the group from 7 to 8?** `tl.arange` sizes must be powers of two. Row 8 is masked on
load (zeros) and on store, so it costs a little arithmetic and nothing else.

**How do you handle the last, partial block?** A `valid` mask (`position < context length`)
masks the loads and sets those scores to −∞, so their weight is `exp(−∞) = 0`. Block 0 always has
a valid token, so the running max is finite after the first block and no `NaN` appears.

**Why not `tl.dot` / tensor cores?** `tl.dot` needs every dimension ≥ 16, and decode has one
query row per head. Decode attention is memory-bound anyway: what matters is reading bytes once.
Prefill kernels (many query rows) do use `tl.dot`.

**What is `constexpr`, and what bug did review catch there?** Compile-time constants: Triton
specializes and caches the compiled kernel per distinct value. Shapes used by `tl.arange` must be
constexpr. The first version also made strides constexpr; the block table's row stride grows by
one every 16 tokens during serving, so on a GPU the kernel would have recompiled again and again.
Tests in the interpreter can't see that; a reviewer reading the code did. Now strides are runtime
arguments.

**How did you test a GPU kernel without a GPU?** `TRITON_INTERPRET=1` runs the kernel in Python
with NumPy, same semantics, on the CPU and in CI. Unit tests against the reference over group
sizes 1/2/7, block sizes 1/4/16, lengths around block boundaries, shuffled tables; model-level
equality with the loop; one full 24-layer real-model decode step (within 1e-3, same next tokens);
and the two mutation tests. What it can't tell you: speed, and GPU-only performance bugs.

**Why not test full generation through the kernel on the real model?** One interpreted call at
Qwen's size takes ~21 s; 24 tokens × 24 layers = 576 calls (the five prompts share each call)
≈ 3.4 hours. So: one real decode step
for real shapes, full generation token-for-token on the tiny model (including preemption).

**Why validate block ids in the launcher?** On a GPU an out-of-range index doesn't raise; it
silently reads other memory. The check needs a device-to-host sync, so the hot path
(`forward_paged`, which validated already) skips it with `validate=False`.

**What's the batched CPU path's weakness?** Padding: every sequence is padded to the longest
history, so one 2,000-token request makes fifteen 50-token ones compute 2,000 slots each. The
kernel has no padding: each program loops over its own blocks.

**Why is the batch-16 speedup 1.9× but end to end only 1.41×?** Many steps run fewer than 16
requests (the win grows with batch size), and prompt chunks still use the loop.

**Why did the profiler say the loop step took 2.8 s when it takes 416 ms?** Profiler overhead is
per operator, and the loop step has 50,000 tiny operators. Use the profiler for *what runs and how
often*, plain timing for *how long*.

**How would you make the kernel faster for few, long requests?** Split each history across
several programs and merge the partial `(m, l, acc)` triples with the same rescaling rule
(flash-decoding / PagedAttention V2). One Qwen request launches only 2 programs today.

**What would a GPU run show?** The batched path should gain more than on CPU (launch overhead is
a bigger share), and the kernel should beat it when histories are long or uneven (no copy, no
padding). Both predictions are written down with the procedure (docs/gpu.md).

### Prefix caching *(Phase 6)*

**What is prefix caching?** Reusing the keys and values that one request already computed for
the start of its prompt in another request with the same start, so that prefix is never prefilled
twice.

**Why is it correct?** Causal attention: the K/V at position `p` depend only on tokens `0..p`.
Same tokens from the very start, same model → identical K/V. Same text at a different position
or after different text is *not* reusable (different context, different RoPE rotation).

**Why hash blocks and not keep a token tree?** Blocks fit Phase 4: a hit is just putting an
existing block id into the new request's table; the structure is a dictionary plus a counter per
block. Cost: only full blocks share (up to 16 shared tokens recomputed with 16-token blocks). A radix
tree (SGLang) matches per token and handles branching chats, but is more machinery.

**Why a chained hash?** Each block's digest is `sha256(previous digest ‖ this block's tokens)`, so
it identifies the whole prefix while hashing only one block of new data. Two identical blocks
after different histories get different digests, as correctness requires.

**Why SHA-256 and not Python's `hash`?** A collision hands one request another request's K/V:
wrong answers, and on a shared server, one user's text affecting another's output. `hash` is 64
bits, not collision-resistant against an adversary, and randomized per process. vLLM offers
SHA-256 for the same reason. Cost: microseconds per block.

**What happens to a block when its last user finishes?** Its count drops to 0 and it joins the
free queue *still holding its digest*. A later request with that prefix revives it; if memory is
needed first, `allocate` takes it and only then forgets the digest. So cached blocks are free
memory: caching never reduces how many requests fit.

**What's the eviction order?** The free queue is FIFO (least recently released first), and a
finished request's blocks are released in reverse, so its answer blocks go before its
system-prompt blocks.

**Why can't a request hit its whole prompt?** The model must run on the last prompt token to get
the logits for the first new token. Capping hits at `(known − 1) // block_size` blocks also
guarantees a request never writes into a shared block.

**Why does registration wait a step?** Tokens are marked "computed" when the scheduler hands out
a chunk, before the forward pass writes them. Registering at the next `schedule()` guarantees any
shared block was written in an earlier step. (Our forward pass writes before reading, so a
same-step hit would have worked here, but the scheduler shouldn't depend on that.) The cost shows
in the data: 22, not 23, requests hit when all arrived together.

**What changed in the forward pass's validation?** Phase 4 rejected any block in two tables. Now
sharing is fine for blocks nobody writes this step; a block being written must appear in no other
chunk's table.

**Does preemption still work?** Yes, and it gets cheaper: a preempted request registers its
completed blocks before releasing them, so on re-admission its old blocks are often still cached.
Liveness is unchanged (the oldest request's table never repeats a block, so Phase 4's argument
holds). The first review round blocked the merge because tests never combined caching with
preemption; the fix added tests that force it, and the second reviewer ran 3,200 random
simulations (~12,000 preemptions) without a violation.

**What did it buy?** With a 320-token system prompt: 86% of prompt compute skipped, mean time to
first token 18.4 s → 4.5 s (all at once) and 1.6 s → 0.3 s (staggered), identical outputs. With
almost nothing shared, no measurable cost.

**Are there security concerns?** A timing side channel: a hit makes the first token come faster,
so a tenant could probe whether some prefix was recently sent by someone else. vLLM supports a
per-tenant cache salt in the hash. Here one engine is one trust domain.

**How do clients see it?** `usage.prompt_tokens_details.cached_tokens`, the same field OpenAI's
API uses (hosted APIs bill cached tokens at a discount because they're cheaper to serve).

**What would you add?** Cache-aware scheduling (group waiting requests by shared prefix), admitting
one request per new prefix per step to avoid same-step misses, offloading evicted blocks to CPU
memory, and a cache salt for multi-tenant use.

### Comparing with Hugging Face *(Phase 7)*

**What did you compare, and what didn't you?** Hugging Face `transformers` (one at a time and as a
static batch) vs minivllm (one at a time and the engine), same process, same machine. Not vLLM:
it needs Linux and a GPU, which this laptop lacks; the exact procedure is written down.

**What makes the comparison fair?** Same weights, fp32, threads, prompts and chat template; greedy
decoding, same stop tokens, outputs cut at the first stop; setup excluded for everyone; warm-ups;
two passes in alternating order, averaged.

**What was the trap?** Qwen's `generation_config.json` turns on sampling (temperature 0.7, top-p,
top-k) and a repetition penalty of 1.1, and HF's `generate()` uses it by default. The baseline
overrides every field, and a test with a tiny model whose config turns them on proves HF still
matches minivllm token for token.

**Why left padding for the static batch?** Generation continues from the last position of each
row; right padding would make short prompts continue from pad tokens.

**What are the results?** Identical 3,700 tokens across all four systems. One at a time: 1.02×
(a tie). Engine 4.56× faster than one at a time; HF's static batch 4.40×. Mean finish: engine
31 s vs 56 s for the static batch.

**Why only a tie one at a time?** Both read 2 GB of weights per token; that's the floor. There is
nothing left to win in single-request code without lower precision or a different device.

**Why does the engine finish requests sooner at similar throughput?** A static batch ends only
when the longest answer ends; continuous batching lets each request leave when done and (with
arrivals over time) join without waiting for a batch.

**What caveats do you state?** HF ran 24 at once vs our 16-seat cap (favors HF on throughput);
HF uses fused SDPA attention; static batching only works if everyone arrives together (best case
for it); one CPU, fp32, two passes.

**What would you expect against vLLM on a GPU?** vLLM wins clearly (CUDA graphs, fused kernels,
years of tuning; both in fp32 so precision isn't the difference). The useful result is where: TTFT under load measures scheduling; time per
output token measures kernels.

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
| PagedAttention | KV cache in fixed-size blocks allocated on demand, with a block table per request; near-zero waste | Phase 4 done (block pool + tables) |
| Paged decode attention kernel | Reads K/V blocks where they live, online softmax, GQA-aware; V2 splits long histories | Phase 5 done: Triton kernel (one program per sequence and KV head, no split), proven in the interpreter; GPU timing pending. CPU uses a batched gather |
| Prefill attention kernels | FlashAttention-style tiles over paged caches | Not done: prompt chunks gather and use plain PyTorch |
| Prefix caching | Reuse KV blocks of shared prompt prefixes (system prompts) | Phase 6 done: same design (chained hash per full block, refcounts, free-queue eviction); off by default here, on in vLLM |
| Preemption | Recompute or swap requests out when memory runs out | Phase 4: recompute, youngest first |
| CUDA graphs | Record a decode step once, replay it, removing per-kernel launch overhead | Future (GPU) |
| Quantization, tensor parallelism, speculative decoding | Smaller weights; multi-GPU; draft-and-verify to emit several tokens per step | Out of scope |

---

## 13.6 Limitations to state before they're asked

- CPU fp32 only so far; no GPU numbers; no bf16. The Triton kernel is proven correct in the
  interpreter but has never been timed on a GPU; no vLLM numbers yet (procedure in docs/gpu.md).
- On CPU the batched decode path still copies (gathers) histories and pads to the longest one.
- Prompt chunks still use the per-request gather + attention loop (no paged prefill kernel).
- FCFS only; no priorities; preemption is recompute-only, youngest first, no watermark.
- Prefix caching shares only full blocks, loses hits for identical prompts admitted in the same
  step, has no cache-aware scheduling, and is off by default.
- The HF comparison is one machine, two passes, and HF's batch was larger than our seat cap.
- No chat endpoint (send ChatML text to `/v1/completions`), no auth or rate limiting.
- Benchmarks are laptop runs: wall-clock speed varies up to 2× between runs, so conclusions use
  deterministic counts and within-run ratios; the load generator shares the CPU with the server.

## 13.7 Questions to ask the interviewer

- "How do you trade TTFT against throughput in your serving stack? Do you use chunked prefill?"
- "Where is your inference bottleneck today: memory bandwidth, KV capacity, or scheduling
  overhead?"
- "How often do you preempt in production, and do you recompute or swap?"
- "How do you validate numerical correctness when you change kernels or precision?"
- "How much of your traffic shares prefixes, and do you schedule with the cache in mind?"
- "Do you write kernels in Triton, CUDA, or rely on FlashAttention/FlashInfer?"
