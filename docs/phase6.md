# Phase 6: prefix caching, explained

What Phase 6 built, why, how we know it is correct, what it bought us (measured), and what it
cannot do yet. Part 1 is plain language. The full teaching version (the causality argument, the
chained hash, a traced example, every number) is
[Chapter 10 of the course](lesson/10-prefix-caching.md). For how Phase 6 connects to the other
phases, read [overview.md](overview.md).

Decisions D-040 to D-046 in [DECISIONS.md](../DECISIONS.md). Phase 6 was delegated: every
decision is marked "decided (delegated), pending review".

---

## Part 1: The short version

**The problem.** Real requests often start the same way: a product's **system prompt** (a few
hundred tokens of instructions sent in front of every user message), few-shot examples, or the
earlier turns of a conversation. Without caching, every request recomputes the keys and values
for that shared start, which is work the server already did.

**Why reuse is allowed.** Attention is **causal**: a token's keys and values depend only on the
tokens before it. If two requests have the same tokens from the very first one up to position
`p`, their keys and values up to `p` are identical, in every layer. Computing them once is enough.

**The fix.**

1. **Fingerprint full blocks.** Every full 16-token block gets a **SHA-256 digest** of its tokens
   *and* the previous block's digest (a *chained hash*). So one digest identifies the entire
   prefix up to that block, and the same 16 tokens after different text get a different digest.
2. **Look up before computing.** When a request is admitted, the scheduler hashes its prompt's
   full blocks and asks the cache for the longest run of matching digests from the start. Those
   blocks go straight into the new request's **block table**; the request computes only the rest.
3. **Count users per block.** A shared block has a **reference count** (how many running requests
   use it). It's free only at zero.
4. **Keep finished blocks until the space is needed.** A block whose count reaches zero goes on
   the free queue *still remembering its digest*. A later request can revive it; only when memory
   is actually needed is it overwritten (*evicted*), oldest-released first. So caching never
   reduces how many requests fit.

**The result** (a 320-token support-assistant system prompt in front of each of 24 chat
questions; laptop CPU, fp32):

| All 24 arrive at once | Caching off | Caching on |
|---|---|---|
| Prompt tokens actually computed | 8,184 | **1,144 (−86%)** |
| Mean time to first token | 18.4 s | **4.5 s (4.1× faster)** |
| p90 time to first token | 33.3 s | 6.7 s |
| Tokens per second | 21.5 | 57.7 (2.7×) |
| Outputs | – | identical |

With requests arriving one every two steps, time to first token fell from 1.63 s to 0.31 s.
With almost nothing shared (Qwen's own short default system line), caching saved a little and
cost nothing measurable.

---

## Part 2: What was built

| File | What it does | Decision |
|---|---|---|
| `prefix_cache.py` | `block_hashes` (chained SHA-256 over full blocks, tokens packed as 8-byte integers, starting from 32 zero bytes) and `PrefixCachingAllocator`: reference counts, a free queue that keeps digests (an `OrderedDict`, so a revived block can be pulled from the middle), `lookup`, `revive_cost`, `acquire`, `allocate` (evicts), `free` (releases in reverse table order), `register` (first writer wins) | D-041, D-042 |
| `scheduler.py` | `enable_prefix_caching` (needs `allocation="on_demand"`); lookup at admission, capped at `(known − 1) // block_size` blocks; registration of completed blocks at the start of the next step (and before release in finish and preemption); `prefix_hit_tokens` / `prefix_query_tokens` counters | D-043 |
| `paged_model.py` | Validation now allows a block in several tables **if nobody writes it this step**; a shared block being written is rejected | D-044 |
| `engine.py` | Passes token ids for hashing; `RequestOutput.num_cached_tokens`; stats for hits, queries and total computed tokens | D-044 |
| `server.py` | `--enable-prefix-caching`; `usage.prompt_tokens_details.cached_tokens` in every response (OpenAI's field name) | D-044 |
| `prefix_bench.py`, `benchmarks/run_phase6.py` | Caching off vs on in three scenarios, each run off, on, on, off; checks outputs match and counts are deterministic | D-046 |

Caching is **off by default**, so the numbers of Phases 3–5 stay reproducible.

---

## Part 3: The measurements (laptop CPU, fp32, 8 threads)

Raw data: [benchmarks/results/phase6.md](../benchmarks/results/phase6.md) and `phase6.json`.
Chart: `benchmarks/results/plots/phase6_prefix.png`.

Workload: a 320-token system prompt + each of the 24 chat questions (8,184 prompt tokens, ~341
per request), up to 64 new tokens, 16-token blocks, a pool big enough that nothing is preempted.
Times are the mean of two runs; counts are identical in both (checked).

### 3.1 Everyone arrives at once

| | Off | On |
|---|---|---|
| Tokens run through the model | 9,171 | 2,131 |
| Reused (hit) tokens | 0 | 7,040 (86%) |
| Steps | 81 | 77 |
| Wall time | 47 s | 17.5 s |
| Mean / p90 time to first token | 18.4 s / 33.3 s | **4.5 s / 6.7 s** |

Why so much: the step budget is 512 tokens. Without caching each prompt costs ~341 of them, so
about 1.5 prompts start per step and the last request waits through ~16 prefill steps. With
caching each new prompt costs ~21 tokens (its last partial block plus the question).

7,040 = 22 × 320: **22 of 24** requests reused the first 20 full blocks of the shared prefix
(chat-template opening + system prompt, 328 tokens; the last 8 sit in a partial block). Requests 0 and
1 were admitted in the same step, and a block is registered only after the step that wrote it, so
request 1 couldn't hit request 0's blocks. The design rule is visible in the data.

### 3.2 One new request every two steps

| | Off | On |
|---|---|---|
| Tokens run through the model | 9,171 | 1,811 |
| Reused tokens | 0 | 7,360 = 23 × 320 (every request after the first) |
| Mean / p90 time to first token | 1.63 s / 1.75 s | **0.31 s / 0.31 s (5.3×)** |
| Steps / wall time | 110 / 55.5 s | 110 / 22.8 s |

### 3.3 Control: almost nothing shared

Qwen's default chat template (its short "You are Qwen…" system line is one full shared block):

| | Off | On |
|---|---|---|
| Prompt tokens | 888 | 888 |
| Tokens run through the model | 2,046 | 1,886 |
| Reused tokens | 0 | 160 = 10 × 16 |
| Mean time to first token / wall time | 3.8 s / 21.5 s | 3.6 s / 21.0 s |

Only 10 hit: the first 14 short prompts were all admitted in the first step. With little to
share, caching costs nothing measurable (hashing is microseconds per block).

---

## Part 4: How we know it is correct

- **Hashes**: deterministic; same block after a different prefix → different digest; partial
  blocks ignored.
- **Allocator**: reference counts, revival, eviction forgetting digests, reverse-order release,
  first writer wins, and a seeded random sequence of operations checking after every one that
  free + used = total, that exactly the queued blocks have count 0, and that the two maps agree.
- **Scheduler**: a second identical prompt hits after the first is computed; two in the same step
  don't; hits stop before the last token; a preempted request re-admits by reusing its own
  blocks; random simulations check at every step that every block a chunk writes has count 1,
  that accounting is exact, that preemptions really happen, and that everyone finishes.
- **Forward pass**: shared read-only blocks give the same logits as private copies; a shared
  written block is rejected.
- **Engine**: with caching on, every request equals Phase 2 `generate` (greedy and seeded
  sampling), including a pool that forces preemptions, with hits > 0.
- **Server**: the second identical 13-token request reports `cached_tokens = 12` (3 blocks of 4).
- **Real model**: the five standard prompts behind a shared system prompt, caching on, equal
  Phase 2 greedy.
- **Review.** Round 1 **blocked** the merge: the code was right, but no test combined caching with
  preemption (the engine test's pool never filled; the simulation preempted once in six
  configurations). The fix round added a deterministic preempt-and-re-hit test and a pool that
  forces preemptions. Round 2 approved, after the reviewer ran its own 3,200 random simulations
  (about 12,000 preemptions and 128,000 hit tokens) checking that every position a chunk reads
  holds K/V written for exactly that token and prefix: no violations.

---

## Part 5: Running it

```bash
# Serve with prefix caching on
uv run python -m minivllm.server --enable-prefix-caching

# The Phase 6 benchmark (off vs on, three scenarios)
uv run python benchmarks/run_phase6.py --threads 8
```

---

## Part 6: Limitations

- **Whole blocks only**: up to 16 shared tokens (with 16-token blocks) are recomputed per request:
  up to 15 in a partial block, or a whole block when the entire prompt is shared (the last token
  must always be run).
- **Same-step misses**: identical prompts admitted in the same step can't share (2 of 24 lost
  here; 14 of 24 in the control).
- **No cache-aware scheduling**: the queue is first come, first served (SGLang reorders to
  maximize hits).
- **Simple eviction**, no second tier (production systems can offload evicted blocks to CPU
  memory or disk), and the cache dies with the process.
- **A timing side channel**: a hit makes the first token arrive faster, so on a server shared by
  several customers one could probe whether a prefix was recently sent. vLLM offers a per-tenant
  "cache salt"; here, one engine is one trust domain.

---

## Part 7: Likely interview questions

See [Chapter 13, "Prefix caching"](lesson/13-interview-prep.md) for about 15 questions with
answers. The five most likely:

1. **Why is reusing another request's K/V correct?** Causal attention: K/V at position `p` depend
   only on tokens `0..p`. Same tokens from the start, same model, same K/V.
2. **Why a chained hash?** One digest identifies the whole prefix, at the cost of hashing one
   block; the same block after different text gets a different digest.
3. **Why SHA-256?** A collision would serve one user another user's K/V. A cryptographic hash
   makes that practically impossible, for microseconds per block.
4. **What happens to blocks after a request finishes?** Count 0, back on the free queue with
   their digest; revived on a hit, evicted only when memory is needed.
5. **Why does registration wait a step?** Blocks are marked computed when handed out, before the
   forward pass writes them; waiting guarantees nobody reads a block before it's written. Cost:
   same-step misses, visible in the data.
