# Chapter 12: Rebuild it yourself

If you can rebuild something from an empty folder, you understand it. This chapter is the build
order, with the test that proves each step before moving on, and the traps this project actually
fell into. Use it as a study plan (rebuild in a scratch folder) or as an interview answer to
"how would you build an inference engine?".

The rule at every step: **write the test against a trusted reference first, then the code.**

---

## Step 0: Setup (30 minutes)

```bash
uv init --package minivllm      # src/ layout, pyproject.toml
uv add torch safetensors huggingface-hub tokenizers
uv add --dev pytest pytest-cov ruff transformers     # transformers = test oracle only
```

- Pin the model revision (a commit hash) so the reference never drifts.
- Download `Qwen/Qwen2.5-0.5B-Instruct`: `config.json`, `generation_config.json`,
  `model.safetensors`, `tokenizer.json`, `tokenizer_config.json`.
- Mark real-weight tests `@pytest.mark.model` and skip them when the files are absent, so CI works
  without weights.

## Step 1: Config (config.py)

Parse `config.json` into a frozen dataclass. Validate: positive integers, heads divisible by KV
heads, even head_dim; reject unsupported features (rope scaling, sliding window, other model types).

**Test**: parse the real config; each invalid variant raises a clear error.

## Step 2: Tiny oracle checkpoints (tests/hf_oracle.py)

Before any model code, build the test harness: create a `transformers.Qwen2ForCausalLM` with tiny
sizes (3 layers, hidden 64, 4 heads, 2 KV heads, vocab 256), **randomise every parameter including
biases and norm weights**, `save_pretrained` it to a temp folder. Write a hook-based helper that
records HF's per-layer outputs.

## Step 3: Weights (weights.py)

`expected_shapes(config)` → dict name → shape. `load_weights`: open with `safe_open`, check
missing / unexpected / wrong-shaped tensors, convert to fp32, pack into frozen dataclasses.
Share the embedding tensor as `lm_head` when tied. Precompute RoPE tables here.

**Test**: load the tiny checkpoint; parameter count equals HF's; a corrupted or incomplete file
fails loudly.

## Step 4: The layers (layers.py), one at a time, each against HF

| Function | Reference to compare with | Trap |
|---|---|---|
| `linear(x, w, b)` = `x @ w.T + b` | `torch.nn.functional.linear` | weights are `[out, in]` |
| `rms_norm` | `Qwen2RMSNorm` | compute in fp32 |
| `build_rope_tables`, `apply_rope` | HF `apply_rotary_pos_emb` | **split-half**, not interleaved; tables in fp32 |
| `stable_softmax` | `torch.softmax` | subtract the row max |
| `causal_mask(q_pos, k_pos)` | a triangle when positions are 0..T−1 | must be position-based |
| `gqa_attention` | a plain reference that copies K/V (`repeat_interleave`) | head h uses KV head h // group; **no K/V copy** in yours |
| `swiglu_mlp` | `Qwen2MLP` | `down(silu(gate(x)) * up(x))` |

Add the profiler test now: no allocation as large as a group-size × K copy.

## Step 5: The forward pass (model.py)

`forward(weights, config, token_ids, positions)`: embed → 24 × (pre-norm attention + residual,
pre-norm MLP + residual) → final norm → `@ lm_head.T`. Positions are an explicit input.

**Tests (tiny models)**: per-layer outputs and logits within 1e-5 of HF; same argmax; 20-token greedy
identical; parametrise GQA group sizes 1, 2, 3 and tied/untied heads. Non-default positions (an
offset) match HF given the same `position_ids`.

**Tests (real model)**: on 5 prompts (single token, short, chat, ~500 tokens, Unicode): logits
within 1e-3, same argmax everywhere, 50-token greedy identical.

**Mutation check**: switch RoPE to interleaved and confirm tests fail.

If the real-model tolerance fails, **measure** before changing it: find the largest activations,
compute the fp32 ULP there, compare HF's eager vs SDPA disagreement (Chapter 3).

## Step 6: Tokenizer and chat format (tokenizer.py, hub.py)

Wrap `tokenizers.Tokenizer` (`add_special_tokens=False`; decode keeping special tokens). `format_chat`
builds ChatML and inserts Qwen's default system prompt when none is given. Read stop IDs from
`generation_config.json` (`eos_token_id`: 151645 `<|im_end|>` and 151643 `<|endoftext|>`).

**Test**: token IDs and chat text identical to HF's `AutoTokenizer` and `apply_chat_template`.

## Step 7: KV cache (kv_cache.py) and `forward_with_cache` (model.py)

Preallocated `[layers, max_len, kv_heads, head_dim]` K and V buffers + length. `write` copies in
place and returns the full-history views; `advance` returns a new value. Validate before writing.
`forward_with_cache` requires positions `cache.length ..`, writes K/V **after RoPE**, attends over
the history with key positions `0..n`, advances once after all layers, and computes logits only for
`logit_positions`.

**Tests**: prefill + decode logits at every step = a full `forward` of the same text; chunked
prefill (5, 3, 1 tokens) = one prefill; a failed write leaves buffers untouched; overflow raises.

## Step 8: Sampling (sampling.py)

`SamplingParams(temperature, top_k, top_p)`, self-validating; T = 0 → argmax. `filter_logits`:
shift by max, divide by T, top-k mask, top-p mask (keep where `cumsum(probs) − probs < top_p`). `sample_next` with a
per-request `torch.Generator`.

**Tests**: same seed → same output; tiny temperature → greedy (no NaN); never outside top-k/top-p;
20,000 seeded draws match probabilities within 0.02; a case where the dial order changes the answer.

## Step 9: Generation loop and CLI (generation.py, generate.py)

`validate_request` up front (including prompt + new tokens ≤ 32,768); allocate
`prompt + max_new − 1` slots; prefill, then one token per step; yield the stop token, then stop.
Stream text with `new_text` (hold back on U+FFFD).

**Tests**: cached = no-cache = HF greedy; stop mid-sequence on both paths; position limit refused
before any output. **Benchmark**: no-cache vs cache at prompt 16/128/512 (Chapter 5 table).

## Step 10: Batched forward (batch_model.py)

`SequenceChunk(token_ids, cache, needs_logits)`; `forward_batch` concatenates tokens and positions,
runs row-wise parts once, splits Q/K/V by chunk lengths for per-request cache write + attention,
concatenates, continues; logits only at each sampling chunk's last row. Validate all chunks
(including "no shared cache buffers") before any write.

**Test**: a batch mixing prompt chunks and decode tokens = each request alone through
`forward_with_cache` (logits ≤ 1e-5, identical caches).

## Step 11: Scheduler (scheduler.py), pure Python

Known/computed counters; running first, then FCFS admission under `max_num_seqs`, token budget,
and worst-case reservation (`prompt + max_new − 1`); chunked prefill; head-of-line blocking;
`static` policy for comparison.

**Tests**: hand-traced cases (like Chapter 6's table) and a simulation asserting the limits at
every step.

## Step 12: Engine (engine.py)

`add_request` (validate, own generator), `step` (schedule → lazily allocate caches → forward_batch
→ per-request sampling → finish on stop/length or append), `abort_request`, `stats`, `drain`.

**Tests**: for many requests under batch 1, tiny budgets, tight memory, static policy, mid-run
arrivals, greedy and seeded: every request's tokens = Phase 2 `generate`. Real model: the 5 prompts
batched = Phase 2 greedy.

## Step 13: Server (server.py)

`AsyncEngine` (pending list + aborts + per-request queues + one loop task running `step` via
`to_thread`, shielded; abort in `generate`'s `finally`); FastAPI `/health` and `/v1/completions`
(pydantic strict types, 400 on ValueError, SSE `data:` chunks + `[DONE]`, usage in the final
chunk, stop-token text hidden, error event mid-stream, 500 non-streaming, disconnect polling).

**Tests**: with the tiny model in-process (FastAPI's `TestClient`, no network): formats, validation,
streamed = non-streamed = engine, concurrency, a failing step, disconnect frees the reservation.

## Step 14: Load generator and benchmarks (loadgen.py, serving_bench.py, benchmarks/)

Async httpx client; closed loop (semaphore) and open loop (exponential gaps); per-request
timestamps; TTFT/TPOT/ITL/E2E with interpolated percentiles; error records (including SSE error
events). Benchmarks: batch sizes, policies, server at concurrency 1/4/16, step breakdown. Warm up
first.

## Step 15: Block allocator and paged pool (block_manager.py, paged_cache.py)

`blocks_needed` (ceiling division); `BlockAllocator` with a deque free list, all-or-nothing
`allocate`, `free` that validates the whole list before changing anything. `PagedKVCache` with
buffers `[layers, num_blocks, block_size, kv_heads, head_dim]`, `slots(table, start, end)` using
`table[p // B] * B + p % B`, `write` (`index_copy_` on the flat view) and `gather`
(`index_select`).

**Tests**: hand-worked slot numbers (block size 4, table (5, 2, 7) → 20, 21, 22, 23, 8, …);
write-then-gather round trip; a rejected write leaves the pool unchanged; allocator accounting
(`used + free = total`) after random operations; double free rejected.

## Step 16: Paged forward pass (paged_model.py)

Copy `forward_batch`; replace per-request caches with one pool and `PagedChunk(token_ids, start,
block_table, needs_logits)`. Compute slot indices once per call; per layer, one write for all new
rows, then per request gather its history and call `gqa_attention`. Validate everything (including
"no block in two chunks") before any write, then use unchecked writes and gathers in the loop.

**Test**: the same multi-step mixed batch through `forward_batch` and `forward_paged` with
**shuffled** block tables (an identity table hides indexing bugs): logits within 1e-5, stored K/V
equal to the contiguous caches.

## Step 17: Scheduler with blocks on demand and preemption (scheduler.py)

Add `block_size` and `allocation` (`on_demand` | `reserve`) to the config (pool must be a multiple
of the block size). The scheduler owns the allocator and each request's table. Grow tables just
before scheduling tokens; when allocation fails, preempt the most recently admitted running
request (free blocks, `computed = 0`, front of the queue), repeatedly, until it fits or the
request preempts itself; admit nobody in a step that preempted; reject requests that could never
fit alone.

**Tests**: Phase 3's tests with `block_size=1, allocation="reserve"` (reproduces Phase 3
exactly); one-block-at-a-time growth; a hand-traced preemption; a test where *another request is
already waiting* when the preemption happens (otherwise "requeue first" and "no admission after
preempting" are untested, a gap the review found); random simulations asserting block accounting
at every step and that every request finishes.

## Step 18: Engine on the pool, and the Phase 4 benchmark (engine.py, paging_bench.py)

The engine allocates one pool at start, builds `PagedChunk`s from the scheduler's chunks and
tables, and calls `forward_paged`. Stats gain allocated tokens, preemptions and recomputed tokens.

**Tests**: engine = Phase 2 `generate` for every request under several settings including a pool
small enough to force preemption (greedy, and a seeded-sampling test), asserting
`num_preemptions > 0`; real model: the five prompts in a
tight pool. **Benchmark**: a chat workload with natural stops, reserve vs on demand in the same
pool, a block-size sweep, and the gather cost (Chapter 8).

## Step 19: Batched decode attention (decode_attention.py)

`make_decode_batch(tables, context_lens, block_size, device)` builds, once per forward pass, the
padded int32 block tables, int32 lengths, a `[N, L_max]` slot grid (the slot formula for every
position at once; padding → slot 0) and its mask. `batched_decode_attention` does one
`index_select` for all histories, a copy-free GQA reshape `[N, Hkv, group, d]`, two `einsum`s and
a masked softmax.

**Tests**: the hand example (block size 4, tables `(3, 1)` and `(0,)`, lengths 6 and 2 → slots
`12 13 14 15 4 5` and `0 1 0 0 0 0`); vs the Phase 4 path (gather + `gqa_attention`) over GQA
groups 1/2/7, block sizes 1/4/16, lengths 1, one block, one block + 1 and five blocks + 3, with
**shuffled** tables; tolerance 1e-5.

## Step 20: The Triton kernel (kernels/paged_attention.py)

Set `TRITON_INTERPRET=1` with `setdefault` before importing Triton when no GPU is present. Grid
`(N, Hkv)`; each program loads its group's queries, walks its block table, loads each key/value
block straight from the pool, and keeps `m`, `l`, `acc` (online softmax). Only shapes are
`constexpr`; strides and scale are runtime arguments. The launcher checks shapes, dtypes,
power-of-two sizes and (unless `validate=False`) that lengths and block ids are in range.

**Tests**: the same grid as step 19 plus Qwen's exact shape (14 heads, 2 KV heads, head dim 64);
then **break it on purpose**: delete the rescale, and read block `b` instead of `table[b]`; both
must fail (10 of 17 tests fail for each). A fresh-process test proves the package never imports
Triton unless asked.

## Step 21: Backend switch (paged_model.py, engine.py, server.py)

`forward_paged(..., attention="loop" | "batched" | "triton")`: single-token chunks go through the
chosen decode path in one call; multi-token chunks keep the loop. Build the decode plan once per
pass. Engine default `"batched"`; `"triton"` checks power-of-two shapes at construction.

**Tests**: each backend = `loop` on mixed, decode-only and prompt-only batches (logits and cache
contents); engine = Phase 2 `generate` per backend, including under preemption; real model: one
24-layer decode step through Triton = loop (full generation through the interpreter would take
hours: ~21 s per call).

## Step 22: Prefix cache (prefix_cache.py)

`block_hashes`: chained SHA-256 over full blocks. `PrefixCachingAllocator`: reference counts, an
`OrderedDict` free queue that keeps cached blocks (evicting their digest only when `allocate`
takes them), reverse-order release, first-writer-wins `register`, `lookup` that stops at the first
miss.

**Tests**: hash chaining and partial blocks; every allocator operation; a seeded random sequence
of operations checking the invariants after each.

## Step 23: Scheduler and engine with prefix caching (scheduler.py, paged_model.py, engine.py)

Requests carry token ids. At admission: hash the full blocks before `known − 1`, acquire the hits,
allocate the rest, start computing at the hit length. Register completed blocks at the **start of
the next** `schedule()` (and in `finish` and preemption). `forward_paged` allows shared blocks
that nobody writes this step.

**Tests**: hit after the first request ran; no hit in the same step; the `known − 1` cap;
preempted request re-hits its own blocks; random simulations where **preemptions really happen**
(assert it) checking that every written block has count 1; engine = `generate` with caching on,
under preemption; server reports `cached_tokens`.

## Step 24: Comparison (compare_bench.py, benchmarks/hf_baseline.py, run_phase7.py)

Run the same prompts through HF one at a time, HF as one static padded batch, minivllm one at a
time and the minivllm engine; time from a common start; truncate every output at the first stop
token; compare per request. Override **every** sampling default in HF's generation config
(Qwen's turns on sampling and a repetition penalty), and left-pad the batch.

**Tests**: on a tiny checkpoint whose generation config *enables* sampling and a repetition
penalty, HF one-at-a-time = HF batch = minivllm, token for token.

---

## The traps this project actually hit

| Trap | Symptom | Fix | Lesson |
|---|---|---|---|
| Hidden 7× K/V copy in attention | Correct numbers, wasted memory traffic | Fold query groups into rows | Profile; correct ≠ efficient |
| Tolerance picked before measuring | 1.5e-4 "failure" on correct code | Derive 1e-3 from fp32 ULP at activation scale | Tolerances come from the format and the data |
| Wrong RoPE layout (mutation test) | Fluent garbage, logits off by ~2 | Split-half, as trained | Test against the reference, not by eye |
| Sampling dial order untested | Swapping temperature/top-p passed all tests | Test with numbers where order matters | Tests must be able to fail |
| Tiny temperature | 1e-39 overflowed to inf → NaN | Shift by max before dividing | Edge cases in numerics |
| Position limit checked late | Streamed half an answer then crashed | Validate before generating | Fail fast at the boundary |
| One cache slot wasted per request | Inflated memory numbers | `prompt + max_new − 1` | Count exactly when you measure waste |
| No benchmark warm-up | First configuration paid start-up costs, inflating speedup | Warm-up run | Fair baselines |
| Stop token text shown | Real answers ended with `<|im_end|>` | Hide its text, keep its ID | Run the real thing end to end |
| Non-streaming disconnects | Abandoned requests kept seats and memory | Poll `is_disconnected` | Every resource needs a release path |
| SSE error events counted as success | Failed requests inflated throughput | Treat `{"error": …}` events as errors | Measurement code needs tests too |
| Pool-size rule broke other tests | A task changing the config rule couldn't fix the engine tests it broke | Build the scheduler and engine as one task | Split work along what tests depend on, not just files |
| Validation inside the hot loop | `write`/`gather` re-checked (with a sort) for every layer of every request | Validate once per pass, unchecked calls inside | Checks belong at boundaries; measure before trusting a timing |
| Preemption rules passed with code broken | Deleting "no admission after preempting", or requeueing the victim at the back, kept tests green | A test with another request already waiting | Mutation-check each rule you claim |
| `--basetemp` in pipeline gates | Test temp folders undeletable by the verifier | Use pytest's default temp | (Tooling) sandbox permissions differ per account |
| Kernel strides as compile-time constants | Fine in the interpreter; on a GPU, a recompile every time the block-table width grows | Strides as runtime arguments; only shapes `constexpr` | Some bugs only show on the real hardware: read the code with the hardware in mind |
| Kernel test on real model planned as full generation | 21 s per interpreted call → ~3.5 hours | One 24-layer decode step at real shapes; full generation on the tiny model | Measure a test's cost before writing it into the plan |
| Prefix caching tests never preempted | Engine pool big enough that nothing was evicted; simulation preempted once in six runs | Tight pool, assert `num_preemptions > 0` | A test that's meant to cover X must assert X happened |
| HF's shipped generation config | `generate()` silently samples with a repetition penalty | Override every option; test with a config that enables them | Library defaults are part of the experiment |
| Concurrent CPU jobs | A build worker's own test run was starved and gave up | Run heavy jobs one at a time | Shared machines distort both timing *and* timeouts |
