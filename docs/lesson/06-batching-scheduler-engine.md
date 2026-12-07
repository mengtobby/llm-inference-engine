# Chapter 6: Batching, the scheduler and the engine (Phase 3)

After Phase 2, each new token costs ~62 ms, almost all of it spent *reading the weights*. That read
produces one token for one person. Phase 3 makes the same read produce tokens for many people.
This chapter covers the core: how unrelated requests share one forward pass, how the scheduler
decides who runs each step, and the engine loop that ties them together. Chapter 7 covers the
server on top.

Files: [batch_model.py](../../src/minivllm/batch_model.py),
[scheduler.py](../../src/minivllm/scheduler.py), [engine.py](../../src/minivllm/engine.py).
Decisions: D-019 to D-022 (delegated, pending your review).

> **Phase 4 note.** This chapter describes Phase 3 as it was built: each running request had its
> own contiguous Phase 2 `KVCache`, sized for its worst case. Phase 4 (Chapter 8) replaced that
> with one shared pool of blocks, changed the scheduler's memory rule and made the engine call
> `forward_paged` instead of `forward_batch`. Everything else here (the flattened batch, the
> known/computed rule, chunked prefill, FCFS, the engine loop) is unchanged and still true.

---

## 6.1 The idea: share the trip to the warehouse

From Chapter 4: a 1-token pass is memory-bound (62 ms), and a 16-token pass costs only ~108 ms
because the weight read is shared. If 16 different users each need one token, do them **in the
same pass**: ~16× the output for ~2–4× the time. That is **batching**.

Two questions follow:

1. Requests have different lengths and are at different stages (one reading a 64-token prompt,
   another writing its 30th word). **How can they share one calculation?** (6.2)
2. Requests arrive and finish at random times. **Who is in the batch each step?** (6.4)

---

## 6.2 The flattened batch (D-020)

Recall which parts of the model look at other tokens (Chapter 1): **only attention**. Everything
else (embedding, norms, Q/K/V/O projections, RoPE, MLP, output head) is **row-wise**: one row in,
one row out, independent of every other row. A row doesn't care which request it came from.

So:

1. **Concatenate** every request's new tokens into one list of T rows (a **flattened** or
   **ragged** batch, with no padding).
2. Run all the row-wise parts **once** over all T rows: one weight read for everyone.
3. Run **attention separately per request**, each against its own Phase 2 KV cache, so a token only
   ever sees its own request's history.

```
step input:  A: 5 prompt tokens (new request)   B: 1 decode token   C: 1 decode token
flattened:   [a0 a1 a2 a3 a4 | b | c]              T = 7 rows

per layer:
  [7 rows] RMSNorm → Q,K,V projections → RoPE (each row at its own position)
        ├── rows 0-4 → write A's cache → attend over A's cache ──┐
        ├── row 5    → write B's cache → attend over B's cache ──┤ concatenate
        └── row 6    → write C's cache → attend over C's cache ──┘
  [7 rows] O projection → residual → RMSNorm → MLP → residual

end: final norm + lm_head only on rows 4 (A's last prompt token), 5 and 6 → 3 logit rows
```

### Alternatives considered

- **Padded batch** `[batch, max_len]`: pad every request to the longest. Simple shapes, but a
  1-token decode next to a 500-token prompt gets padded to 500 tokens of wasted compute, and needs
  a padded cache.
- **One at a time** (Phase 2): no sharing.
- **Flattened** (chosen): no padding, shared weight reads, and prompt chunks and decode tokens ride
  in the same pass. This is the layout vLLM uses.

### The code: `forward_batch(weights, config, chunks) -> (logits, new_caches)`

A `SequenceChunk(token_ids, cache, needs_logits)` is one request's contribution to the step.

```python
ids = all chunks' token_ids concatenated                         # [T]
positions = cat(arange(c.cache.length, c.cache.length + len(c.token_ids)) for c in chunks)
x = embed(weights, ids)                                          # [T, 896]
for index, layer in enumerate(weights.layers):
    h = x + _attention(layer, index, ..., rms_norm(x, ...), positions, chunks)
    x = h + swiglu_mlp(rms_norm(h, ...), ...)
selected = index of the last row of each chunk with needs_logits
logits = final_logits(weights, config, x[selected])              # [n_selected, 151936]
return logits, tuple(c.cache.advance(len(c.token_ids)) for c in chunks)
```

`_attention` computes Q/K/V and RoPE for all T rows at once, then:

```python
for chunk, qi, ki, vi, pos in zip(chunks, q.split(lengths), k.split(lengths), ...):
    keys, values = chunk.cache.write(index, ki, vi)            # this request's cache only
    key_positions = arange(chunk.cache.length + len(chunk.token_ids))
    outputs.append(gqa_attention(qi, keys, values, pos, key_positions))   # Phase 1 function
return linear(cat(outputs).reshape(T, -1), layer.o_w)
```

It reuses Phase 1's `gqa_attention` and Phase 2's `KVCache` unchanged. `positions` per row is the
explicit-positions design (D-006) paying off a second time.

Validation, before any cache is written: chunks non-empty, IDs in vocabulary, each cache valid
and with room, positions within the model limit, and **no two chunks sharing a cache buffer**
(checked by data pointer). Two chunks writing one cache would corrupt it. A test checks that a bad
batch leaves every cache untouched.

### The honest cost

The Python loop runs 24 layers × B requests small attention calls per step. That overhead grows
with batch size and is measured below (6.8). Phases 4–5 replace it with one attention kernel over
all requests.

**Numerics:** with more rows, matrix multiplies may sum in a different order, so batched logits can
differ from single-request logits in the last bits. Tests use a tolerance for logits and exact
equality for tokens (Chapter 3).

---

## 6.3 Static vs continuous batching

**Static batching**: form a group, run it until *every* member finishes, then form the next group.

- A request wanting 5 tokens sits in a seat until the one wanting 500 finishes.
- Newcomers wait for the whole group to end, even when seats are empty.

**Continuous batching** (iteration-level scheduling, from the **Orca** paper, 2022; used by vLLM,
TGI, SGLang): **re-decide the batch every step**. A finished request leaves immediately; a waiting
one takes its seat on the very next step.

Illustration, at most 2 running, A wants 2 tokens, B wants 6, C waits:

```
step:        1   2   3   4   5   6   7   8
static:      AB  AB  B   B   B   B   C   C ...   C waits for the whole group; seat empty steps 3-6
continuous:  AB  AB  BC  BC  BC  BC              C joins at step 3, the moment A leaves
```

---

## 6.4 The scheduler (D-021)

`scheduler.py` is **pure bookkeeping**: no PyTorch, no model. It only decides *which tokens of which
requests* run each step. Being pure makes it easy to test in isolation.

### One unified rule: "known" vs "computed"

Each request tracks two counters:

- **known**: tokens that exist for it (prompt + generated so far),
- **computed**: tokens already processed through the model (in its cache).

Each step a request gets `min(known − computed, budget left)` tokens. That one rule covers
everything:

- A new request: known = prompt length, computed = 0 → gets its prompt (prefill).
- A decoding request: one new token was just appended → known − computed = 1 → gets 1 (decode).
- A long prompt that doesn't fit the remaining budget gets part of it now, the rest later:
  **chunked prefill**.

When a chunk reaches the last known token (`computed == known`), the chunk **samples**: its final
row gets logits and the request draws its next token.

### The limits

| Limit | Default | Meaning |
|---|---|---|
| `max_num_seqs` | 16 | most requests running at once |
| `max_num_batched_tokens` | 512 | most tokens in one forward pass (the step's "budget") |
| `max_cache_tokens` | 16,384 | total KV slots reserved across running requests (16,384 × 24,576 B ≈ 403 MB fp32) |
| `policy` | `"continuous"` | or `"static"`, kept only to measure against |

The budget must be ≥ `max_num_seqs`, so every running request's 1 decode token always fits.

### `schedule()` in order

1. **Running requests first**, in admission order, each given its share of the budget.
2. **Then admit waiting requests, first-come-first-served (FCFS)**, while:
   - fewer than `max_num_seqs` are running,
   - budget remains (continuous mode),
   - the head of the queue's **worst-case reservation** fits: `reserved + (prompt + max_new − 1)
     ≤ max_cache_tokens`.
   If the head doesn't fit, admission stops. **Nobody behind it skips ahead**, otherwise a big
   request could wait forever (**starvation**).
3. Return the chunks. `schedule()` marks them computed, so the caller must run every chunk.

Other methods: `add` (validates, rejects a request that could *never* fit at submission time),
`append_token` (a sampled token becomes known), `finish` (remove; release its reservation if it was
running), plus read-only counters.

**Static policy**: admission happens only when nothing is running, and then admits as many as the
seat and memory limits allow regardless of budget. Admitted requests whose prompt doesn't fit the
budget this step simply start next step.

### Why reserve the worst case? (and why no preemption)

A request admitted with its full worst case reserved **can never run out of memory mid-answer**.
So the engine never needs **preemption** (pausing a running request and freeing its memory, then
recomputing or swapping it back later), which is a whole subsystem of its own.

The price is **waste**: memory is held for tokens not written yet, and for tokens never written if
the answer stops early. Fewer requests fit than memory could hold. Phase 3 *measures* this (6.7).
Phase 4's paged cache allocates small blocks on demand instead (and then does need preemption;
Chapter 8).

### A traced example (work it through)

Limits: `max_num_seqs=3`, budget 8, `max_cache_tokens=40`. Three requests arrive together:

| Request | Prompt | Max new | Reserves (prompt + max − 1) |
|---|---|---|---|
| A | 5 | 3 | 7 |
| B | 10 | 2 | 11 |
| C | 3 | 4 | 6 |

| Step | Chunks (tokens) | Budget left | Who samples | After the step |
|---|---|---|---|---|
| 1 | admit A: A[0:5] (5); admit B: B[0:3] (3) | 0 → C not admitted (budget gone) | A | A has 1 token |
| 2 | A (1), B[3:10] (7) | 0 | A, B | A 2 tokens, B 1 |
| 3 | A (1), B (1), admit C: C[0:3] (3) | 3 | A, B, C | **A done** (3 = max), **B done** (2 = max), C has 1 |
| 4 | C (1) | 7 | C | C 2 |
| 5 | C (1) | 7 | C | C 3 |
| 6 | C (1) | 7 | C | **C done** |

Notice: B's 10-token prompt was **chunked** across steps 1–2 (3 + 7); A decoded alongside it; C
was admitted the moment budget allowed. Peak reservation 7 + 11 + 6 = 24 ≤ 40.

`tests/test_scheduler.py::test_simulation` runs random-ish workloads like this under both policies
and asserts at **every step**: tokens ≤ budget, reserved ≤ limit, running ≤ max, and every request
gets exactly its tokens.

---

## 6.5 The engine (D-022)

`LLMEngine(weights, config, scheduler_config, stop_ids)` is **synchronous**: it does nothing until
you call `step()`. That makes it deterministic and easy to test (call `step()` in a loop, compare
with Phase 2). Network and concurrency live in a thin layer on top (Chapter 7).

### Public API

| Method | Does |
|---|---|
| `validate(prompt_ids, max_new_tokens, params, seed)` | Check a request **without changing state** (safe to call from another thread) |
| `add_request(..., seed, request_id, ignore_eos) -> id` | Validate, create the request's own generator, queue it |
| `abort_request(id)` | Remove a waiting or running request, free its reservation |
| `step() -> list[RequestOutput]` | One scheduling decision + one `forward_batch` + sampling |
| `has_unfinished()`, `stats()` | Is there work? Occupancy counters |

`drain(engine)` (module function) steps until done and collects every request's tokens. Used by
tests and benchmarks.

### Per-request state (`_Request`)

Prompt, max new tokens, `SamplingParams`, **its own seeded `torch.Generator`**, `ignore_eos`, the
generated tokens, and its Phase 2 `KVCache` (allocated lazily the first time the request is
scheduled, sized `cache_slots_needed`; dropped when it finishes).

### `step()`, line by line

```python
chunks = self._scheduler.schedule()               # who runs, how many tokens each
if not chunks: return []
logits, caches = forward_batch(weights, config, [self._chunk(c) for c in chunks])
for chunk, cache in zip(chunks, caches):          # store each advanced cache value
    self._requests[chunk.request_id].cache = cache
row = 0
for chunk in chunks:
    if chunk.samples:                             # logits rows are in chunk order
        outputs.append(self._sample(chunk.request_id, logits[row])); row += 1
self._steps += 1
return outputs
```

`_chunk` turns a `ScheduledChunk(request_id, start, num_tokens, samples)` into a `SequenceChunk`:
the slice `(prompt + generated)[start : start + num_tokens]` plus the request's cache.

`_sample`:

```python
token = sample_next(logits, request.params, request.generator)   # its own dials and dice
request.generated.append(token)
if token in stop_ids and not request.ignore_eos: reason = "stop"
elif len(request.generated) == request.max_new_tokens: reason = "length"
if reason is None: scheduler.append_token(id)        # feeds back next step
else: scheduler.finish(id); delete the request       # frees reservation + cache
```

Each output is a frozen `RequestOutput(request_id, new_token_ids, finished, finish_reason,
num_prompt_tokens, num_output_tokens)`. `finish_reason` is `"stop"`, `"length"` or `"abort"` (the
OpenAI vocabulary).

`ignore_eos` (a vLLM extension) keeps generating past the stop token, so benchmarks always produce
exactly `max_tokens`.

### The second deliberate mutation

The engine's request bookkeeping is mutable (lists appended, counters incremented) because a
scheduler's job is updating state every few milliseconds. It is owned by **the single thread that
calls `step()`**, and everything handed out (`RequestOutput`, `EngineStats`) is frozen. This is the
second documented exception to the immutability rule, after the KV cache (D-022). The class
docstring says plainly: not thread-safe.

### `stats()`

`EngineStats(num_running, num_waiting, reserved_cache_tokens, used_cache_tokens,
reserved_cache_bytes, steps)`. Reserved comes from the scheduler; used is the sum of every live
cache's `length`. The gap between them is the waste Phase 4 targets.

---

## 6.6 Where Phase 3 runs (D-019)

D-001 planned a rented GPU from Phase 3 on. Renting needs your account and money, so it couldn't be
done unattended. Decision: **build and measure on the CPU now, device-agnostic everywhere**
(`--device` flags), GPU rerun later with one command. Continuous batching is about scheduling, and
its main effect (shared weight reads) already shows on a CPU because CPU decode is memory-bound
too. Absolute numbers will change on a GPU; the shape won't.

---

## 6.7 Measurements (engine only, no HTTP; laptop CPU fp32)

### Batch size: the core win

16 requests, 64-token prompts, 32 new tokens each, all submitted at once. Only `max_num_seqs`
changes. Batch 1 = Phase 2 behaviour.

| Max batch | Total | Output tokens/s | Avg step | Speedup |
|---|---|---|---|---|
| 1 | 30.9 s | 16.6 | 60 ms | 1.0× |
| 2 | 22.4 s | 22.9 | 87 ms | 1.4× |
| 4 | 13.8 s | 37.0 | 108 ms | 2.2× |
| 8 | 10.1 s | 50.6 | 158 ms | 3.1× |
| 16 | 8.3 s | 61.9 | 243 ms | **3.7×** |

A batch-16 step costs 4× a batch-1 step but produces 16× the tokens. Sanity check: 16 tokens ÷
0.243 s ≈ 66 tokens/s in pure decode steps; measured 61.9 overall because prefill steps are
included.

### Continuous vs static

16 requests with mixed answer lengths (8, 16, 32, 64 tokens repeating), at most 8 running. Latency
= submission until that request's last token.

| Policy | Total | Tokens/s | Mean latency | p90 latency | Avg reserved / used slots |
|---|---|---|---|---|---|
| continuous | 11.6 s | 41.3 | 6.3 s | 10.2 s | 526 / 415 |
| static | 14.1 s | 34.1 | 7.6 s | 12.8 s | 395 / 312 |

1. **Continuous: 1.2× throughput, 17% lower mean latency** (20% lower p90). Each static group of 8
   contains a 64-token answer, so the group runs 64 steps though half its seats emptied after 8
   or 16.
2. **Why only 1.2×?** On this CPU, a step with fewer requests is cheaper (6.8), so static's
   half-empty steps are partly "refunded". On a GPU, where a step costs nearly the same at 2 or 8
   requests, empty seats are pure waste: the gap should widen (prediction, not yet measured).
3. **~20% of reserved memory is empty at any moment** (used/reserved ≈ 0.81), even though no
   answer stops early here. It's space reserved for tokens not written *yet*. Real answers that stop
   early waste more. This is Phase 4's "before" number. (On real chat answers with early stops,
   Phase 4 measured 45% of reserved memory empty: Chapter 8.10.)

---

## 6.8 Where a step's time goes (`benchmarks/step_breakdown.py`)

One decode step with B requests (80 tokens of history each) vs one plain `forward` over B tokens.
The plain pass does the same shared work (one weight read) but no per-request attention.

| Requests | Shared work | Whole step | Per-request attention | Tokens/s |
|---|---|---|---|---|
| 1 | 57 ms | 62 ms | 5 ms | 16 |
| 4 | 84 ms | 111 ms | 28 ms | 36 |
| 8 | 103 ms | 183 ms | 80 ms | 44 |
| 16 | 129 ms | 253 ms | **124 ms (49%)** | 63 |

**Half of a batch-16 step is the per-request attention loop**: 24 layers × 16 requests = 384 small
attention calls, each with Python overhead and input validation. If attention were as cheap as the
shared work, batch 16 would run ~120 tokens/s instead of 63.

This is Phase 3's honest bottleneck, and it points straight at the roadmap: **Phase 4** puts every
request's cache in one shared pool of blocks (with a block table saying where each request's tokens
live), and **Phase 5** writes one GPU kernel that does attention for all requests in one call:
384 calls per step become 24.

---

## Check yourself

1. Why can unrelated requests share one forward pass? Which part must stay per-request?
2. Draw the flattened batch for: request X with 3 prompt tokens, Y and Z decoding. Which rows get
   logits?
3. Why not pad? Why not one at a time?
4. Static vs continuous batching: define both and give the failure mode of static.
5. State the scheduler's one rule. How does it produce prefill, decode and chunked prefill?
6. List the admission conditions. Why does the queue head block those behind it?
7. Why reserve the worst case, and what does it cost? What would the alternative require?
8. Redo the traced example with budget 6. What changes in step 1?
9. Walk through `LLMEngine.step()`. How are logit rows matched to requests?
10. When does a request finish, and what is freed?
11. Why is the engine synchronous and single-threaded?
12. Explain 3.7× at batch 16, and the 49% figure. What fixes the latter?
13. Why is continuous only 1.2× static here, and what do you predict on a GPU?

### Answers

1. All parts except attention are row-wise. Attention must use only the request's own history, so
   it runs per request over its own cache.
2. `[x0 x1 x2 | y | z]`; logits for rows x2, y, z (each the last row of a sampling chunk).
3. Padding wastes compute on dummy tokens (a decode padded to a long prompt's length). One at a time
   doesn't share the weight read.
4. Static: a group runs until all members finish; continuous: membership re-decided every step.
   Static holds seats for finished short requests and makes newcomers wait for the whole group.
5. Each step a request gets `min(known − computed, budget left)`. New request: whole prompt
   (prefill). Decoding: 1. Prompt bigger than the remaining budget: split across steps.
6. Running < max_num_seqs; budget left (continuous); worst-case reservation fits. Head-of-line
   blocking prevents starvation of large requests.
7. So a running request can never run out of cache, so no preemption is needed. It wastes memory
   reserved for unwritten tokens. On-demand allocation (paging) requires preemption when memory
   runs out.
8. A[0:5] (5), B gets only 1 token (B[0:1]), budget 0; C still not admitted.
9. schedule → build SequenceChunks (allocate caches lazily) → one forward_batch → store advanced
   caches → for each chunk with `samples`, in order, take the next logits row and sample.
10. Stop token (unless ignore_eos) → "stop"; max_new_tokens reached → "length"; abort → "abort".
    The scheduler releases the reservation; the request and its cache are dropped.
11. Deterministic and testable; concurrency is handled by a thin layer that only calls it from one
    thread (Chapter 7).
12. Steps cost ~4× more at batch 16 but yield 16× the tokens. 49%: the per-request attention loop
    (384 calls/step). Fix: paged pool + one batched attention kernel (Phases 4–5).
13. On the CPU, smaller steps are cheaper, which partly refunds static's empty seats. On a GPU,
    step cost is nearly flat in batch size, so empty seats are pure waste and the gap should grow.
