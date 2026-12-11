# Chapter 9: A paged-attention kernel (Phase 5)

Phase 4 stored the cache in blocks scattered around one shared pool. To use them, every layer of
every step **copied** each request's blocks back into one contiguous tensor, then ran attention
on the copy, one request at a time in a Python loop. Phase 5 removes both costs for the hot path
(decode). It builds two replacements for that loop and proves both give the same answer:

- a **batched PyTorch path**: all decode requests in one gather and one attention computation,
  which runs (and is measured) on this laptop;
- a **GPU kernel written in Triton** that reads keys and values **straight out of the blocks**,
  with no copy at all, using the same "online softmax" trick as FlashAttention.

There is no GPU here, so the kernel is proven *correct* on the CPU with Triton's interpreter, and
its *speed* is a measurement waiting for a rented GPU (D-034). This chapter teaches enough about
GPUs and Triton to explain every line of the kernel, derives the online softmax with numbers, and
reads the CPU measurements and the profile.

Decisions: D-034 to D-039 in [DECISIONS.md](../../DECISIONS.md), delegated like Phases 3–4
("decided (delegated), pending review").

---

## 9.1 Where Phase 4 left off

Look at what `forward_paged` did for one layer in Phase 4 (Chapter 8.5):

```
write the new keys/values of every chunk into the pool       (one call)
for each chunk (request) in the batch:                        (Python loop)
    gather this request's history out of the pool             (a copy)
    attention(its queries, the copied keys, the copied values)
```

Two separate costs hide in there:

1. **The loop.** With 16 requests decoding, that's 16 gathers and 16 small attention calls per
   layer, × 24 layers = 768 small operations per step, each paying Python and PyTorch dispatch
   overhead (~tens of microseconds each, whatever the size). Phase 3 measured the per-request
   loop at about **half** of a batch-16 decode step on this CPU (Chapter 6).
2. **The copy.** Each gather reads the history from the pool and writes it to a new tensor, then
   attention reads it again. Phase 4 measured it: copying 16 histories of 256 tokens costs a
   measurable slice of the step, and it grows with history length (Chapter 8.10, experiment 3).

Decode is where serving spends its time: a request has one prompt but hundreds of decode steps,
and in a typical step all but one or two chunks are single tokens. So Phase 5 attacks exactly
decode attention (D-035).

---

## 9.2 How a GPU runs code (from zero)

You can't explain a kernel without a picture of the machine, so here is the minimum.

**A CPU** has a few (8–16) powerful cores, each running its own stream of instructions fast,
with big caches to hide memory delays. Good at complicated, branchy work.

**A GPU** has many simple cores grouped into **streaming multiprocessors (SMs)**: an NVIDIA A100
has 108 SMs, each running up to 2,048 threads at once, so about 200,000 threads in flight. Threads
run in lock-step groups of 32 called **warps**: one instruction, 32 data items. Good at doing the
same simple thing to a huge amount of data.

**Memory, from slow and big to fast and tiny** (A100 numbers):

| Level | Size | Speed | Who sees it |
|---|---|---|---|
| HBM ("global memory", the "80 GB" on the box) | 40–80 GB | ~2 TB/s | every thread |
| L2 cache | 40 MB | several TB/s | every thread |
| Shared memory / L1 (SRAM, on each SM) | 192 KB per SM (L1 and shared together) | ~20 TB/s total | threads of one block |
| Registers | 256 KB per SM | fastest | one thread |

The A100 can do ~19.5 trillion fp32 operations per second (156 with TF32 tensor cores) but
read only ~2 trillion bytes per second from HBM. That is Chapter 4's lesson again, now on a GPU:
anything doing fewer than ~10 operations per byte it reads waits on memory. **Decode attention
does about 3.5 operations per byte it reads**: each 4-byte key number gets one multiply and one add
for each of the 7 query heads that share it (14 operations), and values the same. So it is
**memory-bound**: its speed is set by how many bytes it moves, not by arithmetic.

That single fact decides the kernel's design: **read every byte of the cache exactly once, write
nothing you don't have to.** The Phase 4 gather breaks that rule twice (read the pool, write the
copy, read the copy again).

**A kernel** is a function that runs on the GPU. You *launch* it with a **grid**: "run this
function N times in parallel". Each instance (CUDA calls it a *thread block*, Triton calls it a
*program*) gets its own id and works out from that id which piece of data it owns. Launching
costs a few microseconds, so one big launch beats many small ones: the same lesson as the Python
loop on the CPU.

---

## 9.3 Triton in one page

Writing GPU code in **CUDA** (NVIDIA's C++ dialect) means managing individual threads, warps,
shared memory and synchronization by hand. **Triton** (OpenAI, 2021, now used inside PyTorch's
compiler) lets you write in Python at the level of *programs that operate on small blocks of
data*; its compiler decides how threads, registers and shared memory carry them out.

The vocabulary, all of which appears in our kernel:

- `@triton.jit`: marks a Python function as a kernel. It is compiled, not run by Python.
- `tl.program_id(axis)`: which instance of the grid am I? (e.g. which sequence, which KV head)
- `tl.arange(0, N)`: the vector `[0, 1, …, N−1]`. **N must be a power of two** (the compiler maps
  it onto hardware lanes), which is why D-036 requires power-of-two `block_size` and
  `head_dim` and pads the GQA group.
- `tl.load(pointer + offsets, mask=…, other=0)`: read a whole block of values at once; positions
  where `mask` is false are not read and get `other` instead. Masks are how you handle edges (the
  half-filled last block, the padded group rows).
- `tl.store(pointer + offsets, values, mask=…)`: write a block back.
- `tl.constexpr`: a value fixed at compile time (block size, head dim). The compiler builds one
  specialized kernel per distinct value.
- Pointers and **strides**: a tensor is a flat run of memory; the stride of a dimension says how
  many elements to skip to move one step along it. Element `[b, s, h, d]` of a cache lives at
  `base + b·stride0 + s·stride1 + h·stride2 + d·stride3`. The kernel does this arithmetic itself,
  which is exactly how it can read block `table[i]` *in place*.

**The interpreter.** Setting `TRITON_INTERPRET=1` makes Triton run the kernel body as ordinary
Python with NumPy arrays, one program at a time, on CPU tensors. Same source, same semantics
(indexing, masking, arithmetic), no compilation, no speed. That is what lets a laptop and the
GitHub CI machine prove the kernel correct (D-034). What it can't show: speed, and
GPU-specific bugs such as races between threads (our kernel has none: programs never write the
same memory) or register pressure.

---

## 9.4 The online softmax (the idea that makes the kernel possible)

Attention for one query is

```
scores_j = (q · k_j) × scale            for every history token j
p_j      = exp(scores_j − max) / Σ exp(scores − max)       (softmax, Chapter 1)
output   = Σ_j p_j × v_j
```

The textbook softmax needs **two passes over all the scores**: one to find the maximum (subtracted
for numerical safety, Chapter 1), one to sum the exponentials. With the history spread over many
blocks, that means either keeping every score around or reading every block twice. The **online
softmax** (Milakov & Gimelshein 2018, made famous by FlashAttention) does it in **one pass, a
block at a time**, keeping only three running quantities:

- `m`: the largest score seen so far,
- `l`: the sum of `exp(score − m)` so far,
- `acc`: the sum of `exp(score − m) × v` so far (a vector).

When a new block arrives with a larger maximum `m_new`, everything accumulated so far was scaled
relative to the *old* maximum. Since `exp(s − m_new) = exp(s − m_old) × exp(m_old − m_new)`, the
old sums are fixed by multiplying them by one number, `alpha = exp(m_old − m_new)`:

```
m_new = max(m, max(block scores))
p     = exp(block scores − m_new)
alpha = exp(m − m_new)
l     = l × alpha + Σ p
acc   = acc × alpha + Σ p × v
m     = m_new
... after the last block: output = acc / l
```

**Worked example.** Four history tokens in two blocks of two. Scores `[1, 3 | 2, 5]`, values (one
number each, to keep it small) `[10, 20 | 30, 40]`.

*Two-pass softmax:* max = 5. Exponentials `exp(s − 5)` = `[0.0183, 0.1353, 0.0498, 1.0]`, sum
1.2034. Output = (0.0183·10 + 0.1353·20 + 0.0498·30 + 1·40) / 1.2034 = **36.8806**.

*Online, block 1* (`m` starts at −∞, `l` at 0, `acc` at 0): `m_new = 3`;
`p = [exp(1−3), exp(3−3)] = [0.1353, 1.0]`; alpha = exp(−∞) = 0; `l = 1.1353`;
`acc = 0.1353·10 + 1·20 = 21.3534`; `m = 3`.

*Online, block 2:* `m_new = max(3, 5) = 5`; `p = [exp(2−5), exp(5−5)] = [0.0498, 1.0]`;
alpha = exp(3 − 5) = 0.1353; `l = 1.1353 × 0.1353 + 1.0498 = 1.2034`;
`acc = 21.3534 × 0.1353 + 0.0498·30 + 1·40 = 44.3835`.

*Finish:* 44.3835 / 1.2034 = **36.8806**. Identical, having looked at each block once and never
stored more than three running values.

Two things to be able to say in an interview:

- **It is exact**, not an approximation: the rescaling is algebra, so the answer differs from the
  two-pass version only by floating-point rounding (our tests allow 1e-5).
- **If you forget the rescale, you get wrong answers silently** (no crash): the blocks are summed
  with inconsistent reference points. D-038's mutation test deletes the rescale on purpose and
  checks that the tests catch it.

The same trick, applied to *prefill* (many queries) and tiled for GPU shared memory, is
FlashAttention. Applied across blocks of a paged cache for one decode query, it is the
PagedAttention kernel.

---

## 9.5 The kernel, line by line (`kernels/paged_attention.py`, D-036)

**The job of one call.** For one layer: `N` sequences each have one new query token,
`q [N, H, d]` (H = 14 query heads, d = 64 for Qwen). Their histories live in the pool,
`key_cache` and `value_cache` `[num_blocks, block_size, Hkv, d]` (Hkv = 2). `block_tables
[N, max_blocks]` says which physical blocks each sequence owns, in order (shorter tables padded
with 0); `context_lens [N]` says how many history tokens each has, *including* the new token (its
key and value were written into the pool just before). Output: `[N, H, d]`.

**The grid: one program per (sequence, KV head).** Qwen has 2 KV heads, so 16 decoding requests
launch 32 programs. Why per *KV* head and not per query head? With GQA (Chapter 2), 7 query heads
share each KV head. If each query head had its own program, the same keys and values would be
read from memory 7 times. One program per KV head loads each key/value block **once** and uses it
for all 7 query heads: 7× less memory traffic for a memory-bound kernel.

**Inside one program**, in the order the code runs:

```python
seq = tl.program_id(0)                 # which sequence am I?
kvh = tl.program_id(1)                 # which KV head?
ctx = tl.load(lens_ptr + seq * ls0)    # how many history tokens it has
g = tl.arange(0, group_pad)            # query heads in my group (7, padded to 8)
d = tl.arange(0, head_dim)             # 0..63
s = tl.arange(0, block_size)           # positions inside one block, 0..15
heads = kvh * group + g                # the actual query-head numbers, e.g. 7..13 for kvh=1
q = tl.load(q_ptr + seq*qs0 + heads[:, None]*qs1 + d[None, :]*qs2,
            mask=g[:, None] < group, other=0).to(tl.float32)     # [8, 64]; row 8 is padding
```

`heads[:, None]` and `d[None, :]` are the same broadcasting trick as in NumPy: an `[8, 1]`
column plus a `[1, 64]` row makes an `[8, 64]` grid of addresses, one per number to load. The
padded 8th row is masked off (`g < group`) and reads zeros.

```python
m     = full(-inf)   [8]        # running max per query head
total = zeros        [8]        # running softmax denominator
acc   = zeros        [8, 64]    # running weighted sum of values
for b in range(0, (ctx + block_size - 1) // block_size):         # each of my blocks, in order
    block = tl.load(table_ptr + seq*ts0 + b*ts1)                  # physical block id: table[b]
    valid = b*block_size + s < ctx                                # which slots hold real tokens
    k = tl.load(k_ptr + block*ks0 + s[:, None]*ks1 + kvh*ks2 + d[None, :]*ks3,
                mask=valid[:, None], other=0)                     # [16, 64] straight from the pool
    v = ... same for values ...
    scores = sum(q[:, None, :] * k[None, :, :], axis=2) * scale  # [8, 16]: every head × every slot
    scores = where(valid, scores, -inf)                           # empty slots get zero weight
    m_new = maximum(m, max(scores, axis=1))
    p     = exp(scores - m_new[:, None])
    alpha = exp(m - m_new)
    total = total * alpha + sum(p, axis=1)
    acc   = acc * alpha[:, None] + sum(p[:, :, None] * v[None, :, :], axis=1)
    m     = m_new
tl.store(out_ptr + ..., acc / total[:, None], mask=g[:, None] < group)
```

The loop body is the online softmax of 9.4, one block at a time, for all 8 rows at once. Points
an interviewer may probe:

- **"In place".** `block*ks0` jumps directly to physical block `table[b]` in the pool. Nothing is
  copied; each key and value byte is read once per (sequence, KV head). This is the line the
  second deliberate bug replaces with `block = b`, ignoring the table (9.8).
- **The last block is partial.** A 40-token history with 16-token blocks has 3 blocks; in the
  third only 8 slots are valid. `valid` masks the loads (no reading garbage) and the scores
  (`−inf` → `exp(−inf) = 0` weight).
- **No `NaN` from `−inf`.** `ctx ≥ 1`, so block 0 always has a valid score and `m` becomes finite
  after the first block; `alpha = exp(−inf − finite) = 0` on that first step, which correctly
  zeroes the (empty) starting sums. The padded 8th query row has `q = 0`, so its scores are 0, not
  `NaN`, and it is masked on store anyway.
- **Elementwise multiply-and-sum, not `tl.dot`.** `tl.dot` maps onto tensor cores, but needs every
  dimension ≥ 16, and a decode step has one query row per head. For a memory-bound kernel the
  arithmetic method barely matters; reading bytes once does (D-036). (The code uses `tl.reduce`
  with a small `_add` combine function, which is the same thing as `tl.sum`.)
- **What is `constexpr` and what is not.** `group`, `group_pad`, `head_dim` and `block_size` are
  `tl.constexpr`: they set the shapes of `tl.arange`, so they must be known when compiling. The
  strides and `scale` are ordinary runtime arguments. The first version had the strides as
  `constexpr` too; the reviewer caught that `block_tables`' row stride equals the padded table
  width, which grows by one every 16 tokens during serving, so on a GPU every growth would have
  **recompiled the kernel** (hundreds of milliseconds each). The interpreter can't show this kind
  of bug; only reading the code (or a GPU profile) can.

**The launcher** `paged_attention_decode(...)` is ordinary Python: it checks shapes, dtypes,
devices and the power-of-two rule (ValueError), and, unless told `validate=False`, that no
context length exceeds the (padded) table width and every block id is inside the pool. That last check matters on a
GPU: a bad index there doesn't raise an error, it silently reads someone else's memory. The
check costs a device-to-host sync, so `forward_paged` (which already validated the tables in
Python) passes `validate=False`. Then it allocates the output and launches the grid
`(N, Hkv)`.

**Where it runs here.** At import, if `torch.cuda.is_available()` is false, the module does
`os.environ.setdefault("TRITON_INTERPRET", "1")` *before* importing Triton, so the interpreter
is on, unless the user set the variable themselves. The module is imported **lazily**, only when
`attention="triton"` is used, so the package (and the default backend) never needs Triton. A test
starts a fresh Python process, serves requests on the default backend, and checks that `triton`
was never imported.

---

## 9.6 The batched PyTorch path (`decode_attention.py`, D-037)

The kernel needs a GPU to be fast. On this CPU, the best we can do with ordinary PyTorch is to
replace *N small operations* with *one big one* each, which kills the per-request overhead even
though it still copies.

Two steps:

**Once per forward pass: `make_decode_batch(tables, context_lens, block_size, device)`** builds
four tensors reused by all 24 layers:

- `block_tables [N, max_blocks]` int32 and `context_lens [N]` int32 (what the kernel needs);
- `slots [N, L_max]`: for every sequence and every position `p` up to the longest history,
  the flat slot `table[p // B] × B + p % B` (Chapter 8's formula, done for all positions at once
  with tensor indexing); positions past a sequence's length point at slot 0;
- `mask [N, L_max]`: true where `p < context_len`.

Worked example (block size 4): sequence A has table `(3, 1)` and 6 tokens; sequence B has table
`(0,)` and 2 tokens. `L_max = 6`.

| | p=0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| A slots | 12 | 13 | 14 | 15 | 4 | 5 |
| A mask | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| B slots | 0 | 1 | 0 | 0 | 0 | 0 |
| B mask | ✓ | ✓ | ✗ | ✗ | ✗ | ✗ |

(Block 3 covers slots 12–15, block 1 covers 4–7.) This exact example is a unit test.

**Per layer: `batched_decode_attention(q, key_cache, value_cache, batch, scale)`**:

```python
k  = key_cache.reshape(-1, Hkv, d).index_select(0, slots.reshape(-1)).view(N, L_max, Hkv, d)
v  = ... same ...                                  # ONE gather for all sequences
qg = q.reshape(N, Hkv, group, d)                   # copy-free GQA (Chapter 2)
scores = einsum("nhgd,nlhd->nhgl", qg, k) * scale  # [N, Hkv, group, L_max]
scores = scores.masked_fill(~mask, -inf)           # padding gets zero weight
probabilities = softmax over l (max subtracted)
out = einsum("nhgl,nlhd->nhgd", probabilities, v).reshape(N, H, d)
```

`einsum` ("Einstein summation") names each axis with a letter; letters that appear in the inputs
but not the output are summed over. `"nhgd,nlhd->nhgl"` reads: for each sequence `n`, KV head
`h`, group member `g` and history slot `l`, sum over `d` (the dot product). One call replaces 16
attention calls.

The trade-off (say it before you're asked): **padding**. Every sequence is padded to the longest
history, so a batch with one 2,000-token and fifteen 50-token histories computes (and copies)
16 × 2,000 slots, most of them masked. The kernel has no such waste: each program loops over its
own blocks only. The benchmark's histories are all the same length (256), so it doesn't show this
cost; real mixes would.

---

## 9.7 Choosing a backend (`paged_model.py`, `engine.py`, `server.py`, D-035)

`forward_paged(..., attention="loop" | "batched" | "triton")`:

- `"loop"`: exactly Phase 4: every chunk gathers its history and calls `gqa_attention`. Still the
  default of `forward_paged` itself, so Phase 4's benchmark means what it meant.
- `"batched"` / `"triton"`: **decode rows** (chunks with exactly one new token) go through the new
  path, all together; **prompt chunks** (several tokens) still use the loop. A typical step has
  many decode rows and zero to two prompt chunks.

How a step is assembled, per layer:

1. compute `q, k, v` for all new tokens, apply RoPE, write the new keys/values into the pool
   (one call, as in Phase 4);
2. `out = empty [tokens, H, d]`;
3. decode rows: `out[rows] = backend(q[rows], pool for this layer, ...)`, where `rows` (the
   positions of the decode tokens in the flat batch) and the `DecodeBatch` were built **once per
   forward pass** by `_decode_plan`, before the layer loop;
4. prompt chunks: `out[offset : offset+n] = gqa_attention(...)` on their gathered history;
5. output projection as before.

The engine takes `attention=` (default `"batched"`, the fastest correct choice on a CPU) and the
server takes `--attention`. Choosing `"triton"` with a block size or head size that isn't a power
of two is rejected **when the engine is created** (and by `forward_paged` before any cache write),
not halfway through a step; another reviewer catch.

---

## 9.8 Proving it correct (D-038)

The reference is Phase 4's per-request path (gather + Phase 1 `gqa_attention`), which earlier
phases proved equal to Hugging Face. Everything new is compared against it:

1. **Unit level.** Random queries, pools and shuffled block tables; both new implementations vs
   the reference, over GQA group sizes 1, 2 and 7 (Qwen's), block sizes 1, 4 and 16, and context
   lengths 1, exactly one block, one block + 1, and five blocks + 3, mixed in one batch; also
   Qwen's exact head shape (14 query heads, 2 KV heads, head dim 64). Tolerance 1e-5. The kernel
   runs in the interpreter, on this laptop and in CI on every push.
2. **Validation.** Non-power-of-two sizes, wrong dtypes, mismatched shapes, out-of-range lengths
   and block ids each raise a ValueError (the out-of-range tests also check the message, so a
   different check can't satisfy them by accident).
3. **Model level.** `forward_paged` with each backend equals `"loop"` on mixed batches (prompt
   chunks + decode rows, block sizes 1, 4, 16), including the cache contents afterwards. The
   engine with each backend produces **token-for-token the same output as Phase 2's `generate`**,
   including the configuration that forces preemptions.
4. **Real model** (`model` mark): the five standard prompts through the engine with `batched`
   equal Phase 2's greedy tokens. For `triton`, one decode step through all 24 real layers for
   two real prompts gives the same logits as `loop` (within 1e-3) and the same next tokens. Why
   not full generation? One interpreted kernel call at Qwen's size takes about **21 seconds**
   (the interpreter runs every program of the grid in Python with NumPy). The engine batches all
   five prompts into one call per layer, so 24 tokens × 24 layers = 576 calls ≈ 3.4 hours. Full generation through `triton` is still
   checked token for token on the tiny model, including with preemption. This is the price of
   proving a GPU kernel on a CPU: correctness at real shapes, never speed.
5. **Deliberate bugs (mutation testing, run by hand and recorded).** Two edits to the kernel, each
   a realistic mistake, run against the kernel tests:

| Mutation | What it breaks | Result |
|---|---|---|
| none (baseline) | – | 17 passed |
| delete the online-softmax rescale (`total * alpha`, `acc * alpha`) | blocks summed with different reference maxima | **10 failed**, 7 passed |
| read block `b` instead of `table[b]` | ignores paging entirely | **10 failed**, 7 passed |

The 7 tests that survive both mutations (5 validation tests and 2 tests that check Triton isn't imported unless asked for) never reach the kernel's arithmetic. Every test that compares numbers failed. (Single-block cases would survive
the first mutation, since there's nothing to rescale, so the test grid deliberately includes
multi-block histories; and identity-ordered tables would survive the second, so the tables are
shuffled.)

---

## 9.9 Measurements (D-039; laptop CPU, fp32, 8 threads)

All numbers: [benchmarks/results/phase5.md](../../benchmarks/results/phase5.md). The Triton
backend is **not** timed on the CPU (interpreter timings mean nothing, D-034).

### Experiment 1: one decode step

Each of `B` requests has 256 tokens of history (block size 16, shuffled tables) and decodes one
token: one full 24-layer forward pass. Both backends are timed round-robin (order rotated every
repeat, 15 repeats, median), and their logits agree exactly (`max_abs_diff = 0`).

| Requests `B` | loop | batched | speedup (median of paired ratios) |
|---|---|---|---|
| 1 | 204 ms | 185 ms | 1.0× |
| 4 | 179 ms | 146 ms | 1.2× |
| 8 | 293 ms | 212 ms | 1.5× |
| 16 | 416 ms | 247 ms | **1.9×** |

How to read it:

- **At B = 1 there's nothing to batch**: one gather and one attention call either way, so the
  paths tie. The win grows with `B` because the loop's cost grows by one gather + one attention
  call per request per layer, and the batched path's doesn't.
- **The absolute times wobble** (B = 1 slower than B = 4 is noise on this laptop: Chapter 8.10
  showed the same machine varying 2× between runs). The *ratios* are measured within each repeat,
  so they are what to quote.
- **What's left at B = 16** is mostly the weight matrix multiplies (next experiment): exactly
  what Chapter 4 predicts once per-request overhead is gone. Decode becomes "read the weights once
  for everybody", plus a smaller attention cost.

### Experiment 2: the whole chat workload

Phase 4's 24 chat questions, up to 256 new tokens, same pool (2,048 slots, 16-token blocks), run
with each backend in the same session:

| Backend | Wall time | Tokens/s | Steps | Outputs |
|---|---|---|---|---|
| loop | 111 s | 33.3 | 446 | – |
| batched | 78.6 s | **47.1 (1.41×)** | 446 | identical |

Same number of steps (the scheduler doesn't care how attention is computed), same 3,700 tokens,
1.41× faster end to end. Less than the 1.9× of a batch-16 step because many steps run fewer than
16 requests and prefill steps don't use the new path.

### Experiment 3: the profile ("where does the time go")

`torch.profiler` recorded one batch-16 decode step with each backend. It counts every PyTorch
operator call (an "op": one `index_select`, one matrix multiply…) and the time spent inside each.

| | loop | batched |
|---|---|---|
| Operator calls in one step | **50,264** | **8,392** (6× fewer) |
| `index_select` (the gathers) | 768 calls | 48 calls |
| `bmm` (attention products) | 768 calls | 48 calls |
| Largest single operator | `mm` (weight multiplies), 72.8 ms, among 50,000 small ops | `mm` (weight multiplies), 86.8 ms |

768 = 24 layers × 16 requests × 2 (two gathers per attention call, keys and values; and two
products, scores and output); 48 = 24 layers × 2. The loop's step is a
swarm of tiny operations; the batched step is dominated by the weight multiplies, which no
attention change can remove.

**A profiler trap (say this if asked about the numbers).** The profiler's *total* for the loop
step was 2,843 ms, against 416 ms when timed normally. Recording each operation costs the
profiler tens of microseconds, so a step made of 50,000 small operations is inflated far more
than one made of 8,000 larger ones. Use a profiler for **what runs and how often**; use plain
timing (paired) for **how long**.

### What the GPU run will add (pending)

On a GPU, `run_phase5.py --device cuda` times all three backends. Expectations to check, with
reasons: kernel launches (~5–10 µs each) are a bigger share of a GPU step than on a CPU, so
`batched` should beat `loop` by more than 1.9×; and `triton` should beat `batched` when histories
are long or uneven, because it neither copies nor pads. See [docs/gpu.md](../gpu.md).

---

## 9.10 Costs and limitations (say these before you're asked)

- **Prompt chunks still gather and loop.** Only decode rows use the new paths. A paged *prefill*
  kernel (FlashAttention-style tiles over pages) would remove the rest.
- **The batched path pads and copies.** One long history makes everyone pay for its length
  (9.6).
- **The kernel parallelizes poorly for few, long requests.** The grid is (sequences × KV heads):
  one request on Qwen launches **2 programs**, on a GPU with 108 SMs. Production kernels also
  split each history across several programs and merge their partial softmaxes ("split-K" or
  *flash-decoding*; vLLM's "PagedAttention V2"). The online softmax makes that merge possible:
  partial `(m, l, acc)` triples combine with the same rescaling rule.
- **fp32 and no tensor cores.** Real servers run bf16/fp16 and use `tl.dot`/tensor cores for
  prefill; for decode, memory traffic matters more.
- **Unmeasured speed.** The kernel's whole point is GPU speed, and that number is pending.
- **The interpreter can't see GPU performance bugs.** The strides-as-`constexpr` recompile bug
  (9.5) passed every test; a reviewer reading the code found it.

---

## 9.11 How this compares with vLLM

| | minivllm Phase 5 | vLLM |
|---|---|---|
| Decode attention | Triton kernel, one program per (sequence, KV head), online softmax over blocks | CUDA PagedAttention kernels (V1 per sequence and head; V2 splits long contexts), and now FlashAttention / FlashInfer backends that read paged caches |
| CPU fallback | batched PyTorch gather | separate CPU backend |
| Prefill | gathered history + PyTorch attention | paged FlashAttention-style kernels |
| Launch overhead | Python per operation | CUDA graphs replay a whole decode step with one launch |
| Precision | fp32 | bf16/fp16, and quantized (int8/fp8) KV caches |

The idea (walk the block table, online softmax, GQA grouping) is the same one; production adds
parallelism across long histories, lower precision, and removing launch overhead.

---

## Check yourself

1. Why is decode attention memory-bound, and what rule does that give a kernel designer?
2. What is one Triton "program" in our kernel responsible for, and why per KV head rather than
   per query head?
3. Do the online softmax by hand for scores `[2 | 4, 0]` (blocks of 1 and 2) and values
   `[1 | 3, 5]`. Check against the two-pass answer.
4. Why must `block_size` and `head_dim` be powers of two here, and how is the GQA group of 7
   handled?
5. The batched path also gathers. What does it remove, and what does only the kernel remove?
6. How was a GPU kernel proven correct on a laptop? What can that proof *not* show? Give the
   example from this phase.
7. Why did the real-model Triton test become one decode step instead of full generation?
8. The profile shows 50,264 vs 8,392 operator calls but 2,843 ms vs 216 ms. Which ratio do you
   quote for speed, and why?
9. One request, 4,000 tokens of history, on an A100: why would our kernel use the GPU badly,
   and what's the fix?

### Answers

1. It does ~3.5 operations per byte it reads (a multiply and an add per key number for each of
   the 7 query heads sharing it, ÷ 4 bytes), far below the ~10 operations per byte a GPU needs to
   be compute-bound. So speed = bytes moved: read each byte once, copy
   nothing.
2. One sequence and one KV head: it loads that head's key/value blocks once and serves all
   `H/Hkv` (7) query heads that share them, so each block is read once instead of 7 times.
3. Two-pass: max 4; `exp(2−4) = 0.1353`, `exp(0) = 1`, `exp(0−4) = 0.0183`; sum 1.1536; output
   (0.1353·1 + 1·3 + 0.0183·5)/1.1536 = 3.2269/1.1536 = **2.797**. Online: block 1: m = 2,
   l = 1, acc = 1. Block 2: m_new = 4, alpha = exp(−2) = 0.1353, p = [1, 0.0183];
   l = 0.1353 + 1.0183 = 1.1536; acc = 0.1353 + 3 + 0.0916 = 3.2269; output **2.797**.
4. `tl.arange(0, N)` needs a power-of-two `N`. The group (7) is padded to 8 and the 8th row is
   masked on load (zeros) and on store.
5. It removes the per-request loop (N gathers and N attention calls become one each). It still
   copies the histories (and pads them). Only the kernel reads blocks in place.
6. Triton's interpreter runs the same kernel source on CPU tensors; tests compare it to the
   Phase 4 reference over many shapes, plus two deliberate bugs that the tests must catch. It
   can't show speed or GPU-only problems: e.g. strides declared `constexpr` would recompile the
   kernel whenever the table width grows: invisible to the interpreter, caught in code review.
7. One interpreted call at Qwen's size takes ~21 s; 24 tokens × 24 layers (all five prompts
   batched in each call) = 576 calls ≈ 3.4 h.
   One 24-layer step at real shapes (~minutes) plus full generation on the tiny model gives the
   same confidence.
8. Neither total for speed: the profiler adds overhead per operation, inflating the loop. Quote
   the paired timing (1.9× at batch 16) for speed and the operator counts (6× fewer) for
   *why*.
9. The grid is sequences × KV heads = 2 programs, so 2 of 108 SMs work while one program walks
   250 blocks alone. Split the history across many programs and merge their partial
   `(m, l, acc)` with the online-softmax rescale (flash-decoding / PagedAttention V2).
