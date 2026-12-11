# Phase 4: the paged KV cache, explained

What Phase 4 built, why, how we know it is correct, what it bought us (measured), and what it
cannot do yet. Part 1 is plain language. The full teaching version, with worked examples,
exercises and code walkthroughs, is [Chapter 8 of the course](lesson/08-paged-kv-cache.md). For
how Phase 4 connects to Phases 1–3, read [overview.md](overview.md).

Decisions D-026 to D-033 in [DECISIONS.md](../DECISIONS.md). Phase 4 was delegated (built while
you were away, like Phase 3): every decision is marked "decided (delegated), pending review".

---

## Part 1: The short version

**The problem.** Every token of every request stores keys and values in every layer: 24,576 bytes
per token. Phase 3 gave each admitted request its own cache sized for its **worst case**
(`prompt + max_tokens − 1` slots) and held it until the request finished. Real answers are
usually much shorter than `max_tokens`, so most of that memory sat empty. Memory decides how many
requests can run at once, and Phase 3 showed that requests per step is where throughput comes
from.

**The fix: paging.** Borrowed from operating systems. The cache becomes **one shared pool of
blocks** (16 token slots each). A request takes a block only when it actually writes into it, and
keeps a **block table**: the list of its blocks, in order, wherever they are in the pool. A
token's place is `table[position // 16] * 16 + position % 16`. Any free block serves any request,
so nothing is reserved in advance and free memory never fragments.

**The catch: running out.** With memory handed out on demand, the pool can fill up while requests
are mid-answer. Then the scheduler **preempts** the most recently admitted request: frees its
blocks, puts it at the front of the waiting line, and keeps the text it has written. When it gets
back in, its cache is **recomputed** in one pass and it carries on. Because the oldest request is
always served first and only ever pushes out younger ones, every request is guaranteed to finish.

**The result** (24 real chat questions, answers 8 to 256 tokens, the same 2,048-slot memory):

| | Reserve worst case (Phase 3 rule) | Paged, on demand (Phase 4) |
|---|---|---|
| Held memory actually used | 50% | **95%** |
| Requests running per step | 4.7 | **8.2** |
| Steps to finish everything | 776 | **446** (−43%) |
| Tokens per second | 1× | **1.3–1.5×** (three runs) |
| Preemptions / recomputed tokens | 0 / 0 | 8 / 1,441 |

With **half** the memory (1,024 slots), the paged cache still finished in fewer steps (680) and
1.16–1.17× faster than worst-case reservation with the full 2,048. Every configuration produced the
same 24 answers, token for token, including the run with 27 preemptions.

---

## Part 2: What was built

| File | What it does | Decision |
|---|---|---|
| `block_manager.py` | `BlockAllocator`: a free list of block ids; all-or-nothing `allocate`, validated `free`; `blocks_needed` (ceiling division). Pure Python | D-028 |
| `paged_cache.py` | `PagedKVCache`: K and V pools `[layers, num_blocks, block_size, kv_heads, head_dim]`; `slots` (the formula), `write` (`index_copy_`), `gather` (`index_select`, a copy) | D-027 |
| `paged_model.py` | `forward_paged`: Phase 3's flattened batch over the pool; one write of all new K/V per layer, then per request a gather and the unchanged Phase 1 attention; validation once per pass | D-030 |
| `scheduler.py` | Owns the allocator and block tables; grows tables just in time; preempts the youngest running request when there aren't enough free blocks; no admission in a step that preempted; `allocation="reserve"` keeps Phase 3's rule for comparison | D-029 |
| `engine.py` | One pool allocated at start; builds `PagedChunk`s; new stats: allocated tokens, preemptions, recomputed tokens | D-031 |
| `server.py` | `--block-size` and `--allocation` flags; API unchanged | D-031 |
| `paging_bench.py`, `benchmarks/run_phase4.py` | Reserve vs on demand, block-size sweep, gather cost (paired timing) | D-033 |

Unchanged on purpose: Phase 3's `batch_model.forward_batch` (now the reference the paged pass is
tested against) and Phase 2's `KVCache` and `generate` (the reference for every answer).

---

## Part 3: The measurements (laptop CPU, fp32)

Raw data: [benchmarks/results/phase4.md](../benchmarks/results/phase4.md) and `phase4.json`.

### 3.1 The workload

24 fixed chat questions, `max_tokens = 256`, greedy, natural stops, all submitted at once.
Prompts 34–40 tokens. Answer lengths: 8, 11, 11, 12, 12, 13, 46, 49, 60, 64, 129, 215, 254, and
eleven at the 256 cap (3,700 tokens in all).

### 3.2 Reserve vs on demand (2,048 slots) and on demand with half (1,024)

Deterministic (identical across three runs):

| | Reserve, 2,048 | On demand, 2,048 | On demand, 1,024 |
|---|---|---|---|
| Steps | 776 | 446 | 680 |
| Requests running per step | 4.74 | 8.25 | 5.41 |
| Slots held / used (mean) | 1,440 / 724 | 1,323 / 1,261 | 867 / 827 |
| Held memory used (mean used ÷ mean held) | 50.3% | 95.3% | 95.4% |
| Preemptions | 0 | 8 | 27 |
| Recomputed tokens | 0 | 1,441 | 2,527 |
| Same answers | – | yes | yes |

(The raw results also have a `mean_cache_use` column: the average of each step's used ÷ held
ratio, 0.55 for reserve. It weighs every step equally, including the late steps when few requests
remain, so it differs from mean used ÷ mean held. The documents quote the latter.)

Throughput, three separate runs:

| Run | Reserve | On demand 2,048 | On demand 1,024 | Ratio (2,048) | Ratio (1,024) |
|---|---|---|---|---|---|
| 1 | 18.6 tok/s | 24.6 | 21.5 | 1.32× | 1.16× |
| 2 | 16.1 | 23.5 | – | 1.46× | – |
| 3 (published json) | 11.5 | 14.8 | 13.5 | 1.29× | 1.17× |

Mean latency was lower on demand in all three runs (−3% to −27%), p90 by 15–30%.

**Why throughput rose less than steps fell (1.3–1.5× vs 1.74×):** on a CPU a step with more
requests costs more (Phase 3: ~108 ms at 4 requests, ~158 ms at 8), and recomputation added about
a third more prompt-style tokens. On a GPU, step cost is nearly flat in batch size, so the gain
should approach the step ratio (prediction, not yet measured).

**About the timing noise.** The same on-demand configuration took 150, 157 and 250 s in
experiment 1 of the three runs, and 123–124 s when the block-size sweep repeated it later, always
in exactly 446 steps. This laptop's speed drifts up to 2× (heat, power state, background work).
So conclusions use deterministic counts, comparisons are made within one run, and small timing
differences are measured in alternating pairs.

### 3.3 Block size (on demand, 2,048 slots)

| Block size | Steps | Running per step | Wasted slots (mean) | Held memory used |
|---|---|---|---|---|
| 1 | 437 | 8.42 | 0 | 100% |
| 8 | 442 | 8.32 | 29 | 98% |
| 16 | 446 | 8.25 | 62 | 95% |
| 64 | 469 | 7.84 | 245 | 83% |
| 256 | 600 | 6.13 | 812 | 54% |

Waste is about half a block per running request. At 256 the paged cache is about as wasteful as
reserving the worst case (54% vs 50%): blocks must be small compared to requests. 1–16 are nearly equal in
steps; 16 keeps tables short.

### 3.4 Cost of the gather copy

One decode step, 256-token histories, contiguous (Phase 3) vs paged, 15 alternating pairs:

| Requests | Block size | Contiguous | Paged | Paired overhead |
|---|---|---|---|---|
| 1 | 16 | 75 ms | 79 ms | ≈ 0 (−1.5%) |
| 16 | 16 | 319 ms | 324 ms | +6% |
| 16 | 1 | 306 ms | 327 ms | +9% |
| 16 | 256 | 315 ms | 311 ms | +1% |

~100 MB is gathered per batch-16 step. Bandwidth accounts for ~2% of the step; the rest of the
~6% is most likely per-call overhead (384 gathers per step, each two `index_select` calls;
inferred, not separately timed).
Single-token blocks cost the most (worst locality). A GPU kernel that reads blocks in place
(Phase 5) removes the copy (reading through a block table still costs something: the vLLM paper
reports its paged kernel 20–26% slower than a contiguous one).

---

## Part 4: How we know it is correct

- **Storage**: hand-worked slot numbers; write-then-gather returns exactly what was written; a
  rejected write leaves the pool unchanged; allocator accounting after random operations.
- **Forward pass**: the same multi-step mixed batch through Phase 3's `forward_batch` and through
  `forward_paged` with **shuffled** block tables: logits within 1e-5, stored K/V identical.
- **Scheduler**: Phase 3's tests pass unchanged with `block_size=1, allocation="reserve"`;
  growth, self-preemption, requeue-first and no-admission-after-preemption (a test the
  independent review asked for, after showing that breaking either rule, by deleting the
  admission check or putting the victim at the back, kept the old tests green);
  random simulations checking block accounting at every step.
- **Engine**: every request's tokens equal Phase 2 `generate` under 7 scheduler settings (greedy),
  including one pool that forces preemption; a separate seeded-sampling test in that pool; and on
  the real model, the five prompts in a tight pool with preemption.
- **Totals**: 212 fast tests (CI) + 29 real-model tests, 96% coverage.

---

## Part 5: Running it

```bash
# Serve with the paged cache (default); compare with Phase 3's rule via --allocation reserve
uv run python -m minivllm.server --block-size 16 --allocation on_demand

# The Phase 4 benchmark (~25-40 min on the laptop CPU)
uv run python benchmarks/run_phase4.py --threads 8
```

---

## Part 6: Limitations

- Attention reads a **copy** of each history (gather), every layer, every step.
- The per-request attention loop from Phase 3 remains (half of a batch-16 step).
- Preemption is recompute-only, youngest first; no swap, no priorities, no spare-block watermark.
- No block sharing between requests yet (prefix caching is Phase 6).
- CPU fp32 only; timings vary up to 2× between runs on this laptop.

---

## Part 7: Likely interview questions

See [Chapter 13, "Paged KV cache"](lesson/13-interview-prep.md) for ~20 questions with answers.
The five most likely:

1. **Why page the KV cache?** Contiguous worst-case caches leave memory empty (half of it here), and
   memory limits how many requests share each pass.
2. **How do you find a token's K/V?** `table[p // B] * B + p % B`.
3. **What happens when memory runs out?** Preempt the youngest; recompute its cache later from
   its prompt plus generated tokens.
4. **Why can't it deadlock?** Oldest-first service, younger-only victims, and every request fits
   the pool alone.
5. **What does it cost?** A gather copy (~6% here) and recomputation (1,441 tokens for 8
   preemptions); both measured.
