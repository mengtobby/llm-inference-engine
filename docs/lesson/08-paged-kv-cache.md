# Chapter 8: The paged KV cache (Phase 4)

Phase 3 made one weight read serve many users. Phase 4 lets **more users fit at once** by fixing
how cache memory is handed out. The idea comes from operating systems (virtual memory pages), was
brought to LLM serving by vLLM's 2023 paper ("PagedAttention"), and is now standard in every
serious inference server. After this chapter you can explain the problem with numbers, the data
structures, the arithmetic that finds a token's slot, the preemption rule and why it can never
deadlock, the code, how it was proven correct, and what it measured.

Decisions: D-026 to D-033 in [DECISIONS.md](../../DECISIONS.md). Phase 4 was delegated, like
Phase 3: they are marked "decided (delegated), pending review".

---

## 8.1 The problem: memory reserved is not memory used

Recall (Chapter 5) that every token of every request stores a key and a value vector in every
layer: **24,576 bytes per token** for Qwen 0.5B in fp32. Phase 3's scheduler gives each admitted
request its own cache sized for its **worst case**: `prompt + max_new_tokens − 1` slots, held from
admission until the request finishes.

A realistic chat request: a 40-token prompt, the client asks for up to `max_tokens = 256`, the
answer actually stops after 60 tokens.

| | Slots | Memory |
|---|---|---|
| Reserved by Phase 3 | 40 + 256 − 1 = 295 | 7.25 MB |
| Ever written | 40 + 60 − 1 = 99 | 2.43 MB |
| Wasted for the request's whole life | 196 (66%) | 4.82 MB |

And even the 99 written slots aren't all there at the start: at admission only the 40 prompt
slots are used. Phase 3 measured this directly: with no early stops at all, **~20% of reserved
memory was empty at any moment** (Chapter 6.7).

Why it matters: the cache pool has a fixed size (on a GPU, whatever memory is left after the
weights). Admission is limited by *reserved* memory. If each request reserves 3× what it uses, a
third as many requests run at once, and Phase 3 showed that requests-per-pass is where throughput
comes from.

The vLLM paper names three kinds of waste in contiguous per-request caches:

1. **Reserved for the future**: slots for tokens not generated yet.
2. **Over-reservation**: slots for tokens that will never exist (the answer stopped early). The
   paper calls this *internal fragmentation*; with paging, internal fragmentation shrinks to the
   unused end of each request's last block (8.3).
3. **External fragmentation**: when each request needs one *contiguous* region carved out of a
   fixed pool, free space ends up split into gaps between live regions, none big enough for the
   next request, even though the total free space would be enough. (Like a parking lot where
   cars park randomly: plenty of free space, but no gap long enough for a bus.)

Phase 3 dodged (3) only because each request got a separately allocated tensor and the "pool" was
just a counter. A real server pre-allocates one big region, and then (3) is real.

---

## 8.2 The idea: pages, from operating systems

Your laptop has the same problem for programs. Each program believes it has one big contiguous
memory space, but physical RAM is shared by many programs that start and stop. The operating
system's answer is **paging**:

- physical memory is cut into fixed-size **pages** (frames), e.g. 4 KB;
- each program gets a **page table**: "your page 0 is in frame 812, your page 1 is in frame 3, …";
- a program gets a new frame only when it touches a new page (**on demand**);
- any free frame can serve any program, so free space never fragments into useless gaps.

The **paged KV cache** maps this one-to-one:

| Operating system | Paged KV cache (this project) |
|---|---|
| physical RAM | one big **pool** of cache memory, allocated once |
| frame / page (4 KB) | **block**: room for `block_size` = 16 tokens |
| a program's virtual address | a token's **position** in its request (0, 1, 2, …) |
| page table | the request's **block table**: a list of block ids |
| page fault → allocate a frame | request crosses into a new block → allocate one |
| swapping a process to disk | **preemption** (8.6) |

Analogy without computers: a notebook shared by many writers. Instead of each writer reserving
a run of 300 consecutive pages before starting (most of which they never use), each writer takes
one blank page at a time from anywhere in the notebook and keeps an index card: "my story's page 0
is notebook page 812, page 1 is notebook page 3, …". To read their story in order, they follow the
card.

---

## 8.3 The data structures and the one formula

**Block**: storage for `block_size` consecutive token positions of one request, for every layer,
keys and values. One block = 16 tokens × 24,576 B = **393 KB** in fp32.

**Pool** (`PagedKVCache`): two tensors, keys and values, each

```
[num_layers, num_blocks, block_size, num_kv_heads, head_dim]
[    24    ,    1024   ,     16    ,      2      ,    64   ]   (defaults: 16,384 slots ≈ 403 MB)
```

allocated once when the engine starts. Same total memory as Phase 3's default, so comparisons
are fair.

**Block table**: a tuple of block ids per request. Entry `i` says which physical block holds the
request's positions `16i … 16i+15`. One table covers all 24 layers (a block holds the same
positions in every layer), so the table is tiny.

**Slot**: one token's place in the pool, numbered `0 … num_blocks × block_size − 1` if you flatten
the block and offset dimensions together. **The formula everything rests on**:

```
slot(p) = table[p // block_size] * block_size + p % block_size
          └── which block ──┘                  └ offset inside it ┘
```

Worked example (the one in `tests/test_paged_cache.py`): `block_size = 4`, table `(5, 2, 7)`.

| Position p | p // 4 | block = table[p // 4] | p % 4 | slot = block·4 + offset |
|---|---|---|---|---|
| 0 | 0 | 5 | 0 | 20 |
| 3 | 0 | 5 | 3 | 23 |
| 4 | 1 | 2 | 0 | 8 |
| 6 | 1 | 2 | 2 | 10 |
| 9 | 2 | 7 | 1 | 29 |

So positions 0–9 live in slots `[20, 21, 22, 23, 8, 9, 10, 11, 28, 29]`: scattered across the
pool, in order only through the table. The table has room for 12 positions; 2 slots of block 7
are empty. **That is the only waste paging leaves: at most `block_size − 1` slots per request**,
in its last block (called **internal fragmentation**).

### Why one formula buys so much

- **No over-reservation**: a request owns `ceil(tokens written / 16)` blocks, never more.
- **No external fragmentation**: any free block can serve any request, because the table, not
  physical adjacency, defines order. A pool with 10 free blocks can always serve a request that
  needs 10 blocks, wherever those blocks are.
- **Growth is free**: adding token 16 to a request means appending one block id to its table. No
  copying of the history (contrast option C in D-026: grow-and-copy).

The price: reading a request's history now means *following the table*, i.e. reading scattered
slots instead of one contiguous range. 8.5 shows what that costs on a CPU.

---

## 8.4 The allocator: a free list (D-028), `block_manager.py`

The allocator only hands out block *numbers*. It is pure Python (no torch), so the scheduler that
uses it stays pure Python and unit-testable without a model.

```python
class BlockAllocator:
    def __init__(self, num_blocks):
        self._free = deque(range(num_blocks))     # every block starts free: 0, 1, 2, ...
        self._allocated = set()

    def allocate(self, count):
        if count > len(self._free):
            return None                           # ALL-OR-NOTHING: nothing changes
        result = tuple(self._free.popleft() for _ in range(count))
        self._allocated.update(result)
        return result

    def free(self, block_ids):
        ids = tuple(block_ids)
        # validate every id first: an int, currently allocated, not repeated in this call
        ...
        self._allocated.difference_update(ids)
        self._free.extend(ids)                    # freed blocks go to the back of the line
```

Design points you should be able to defend:

- **Why a free list is enough.** Classic memory allocators (malloc) work hard to find a
  *contiguous* run of the right size. Paging removes the need for contiguity, so "any free block"
  is always the right answer: O(1) allocate, O(1) free.
- **All-or-nothing.** If a request needs 3 blocks and only 2 are free, it gets none. A half
  allocation would leave the request unable to run *and* hold memory others could use.
- **Validate before mutating.** `free` checks the whole list before changing anything, so a bad
  call (double free, unknown id) cannot leave the allocator half-updated. A double free is the
  classic allocator bug: the same block would later be handed to two requests, which would then
  overwrite each other's keys and values (silent wrong answers, the worst kind of bug).
- **`blocks_needed(tokens, block_size)`** = ceiling division `(tokens + block_size − 1) // block_size`.
- **No reference counts yet.** Phase 6 (prefix caching) lets two requests share a block holding a
  common prompt prefix; then a block may be freed only when its *last* user is done, which needs a
  count per block.

---

## 8.5 Writing and reading the pool: `paged_cache.py` and `paged_model.py` (D-027, D-030)

### The pool's three operations

```python
cache.slots(block_table, start, end)   # positions start..end-1 → flat slot numbers (the formula)
cache.write(layer, slots, k, v)        # put new keys/values at those slots, in place
cache.gather(layer, slots)             # read keys/values at those slots → a contiguous copy
```

`slots` is the formula from 8.3, done for all positions at once with tensor arithmetic (no Python
loop over positions):

```python
table = torch.tensor(block_table)
positions = torch.arange(start, end)
return table[positions // block_size] * block_size + positions % block_size
```

`write` and `gather` treat one layer's pool as a flat list of slots: `keys[layer]` has shape
`[num_blocks, block_size, kv_heads, head_dim]`, and `.view(-1, kv_heads, head_dim)` reinterprets
it as `[num_blocks × block_size, kv_heads, head_dim]` **without copying** (a view is a different
way of indexing the same memory). Then:

- `index_copy_(0, slots, k)` writes row `i` of `k` into slot `slots[i]` (the trailing `_` means
  in place: the one deliberate mutation, as in Phase 2's cache, D-013);
- `index_select(0, slots)` reads the rows at those slots into a **new contiguous tensor** (a copy).

### The paged forward pass

`forward_paged(weights, config, cache, chunks)` is Phase 3's `forward_batch` with the storage
swapped. A `PagedChunk` is `(token_ids, start, block_table, needs_logits)`, where `start` is how
many of the request's tokens are already in the pool (so the new tokens sit at positions
`start, start+1, …`).

Before any layer runs, once per call:

```python
positions = cat(arange(c.start, c.start + n) for c in chunks)        # RoPE positions, flattened
new_slots = cat(cache.slots(c.block_table, c.start, c.start + n))    # where new K/V go
histories = [(cache.slots(c.block_table, 0, c.start + n),            # where each request's
              arange(c.start + n)) for c in chunks]                  #  whole history lives
```

Then in each of the 24 layers:

```python
q, k, v = projections of all rows; RoPE on q and k                   # shared, row-wise
cache.write_unchecked(layer, new_slots, k, v)                        # ONE write for the batch
for each chunk:                                                      # per request
    keys, values = cache.gather_unchecked(layer, its history slots)  # a contiguous copy
    out_i = gqa_attention(q_i, keys, values, its positions, its key positions)
output projection of all rows                                        # shared
```

Three things to notice:

1. **Writes before reads is safe** because no two chunks share a block (checked up front), so
   writing request B's new tokens can't change what request A gathers. A request *does* see its
   own new tokens in the gather, which is what causal attention needs (a token attends to itself).
2. **Attention itself is unchanged.** After the gather, `gqa_attention` (Phase 1) gets exactly
   the contiguous keys and values it always got. That is why correctness carried over cleanly.
3. **Validate once, then trust.** `_validate` checks everything before any write (token ids,
   position limit, table long enough, block ids valid and unique, no block in two chunks, pool
   shape/dtype/device). The hot loop then calls `write_unchecked` / `gather_unchecked`. The first
   version re-validated inside every write and gather, including a sort (`torch.unique`) to find
   duplicate slots: 24 layers × every request × every step. It was correct but would have
   inflated exactly the cost being measured, so it was changed. The public `write`/`gather` still
   check every call, for any other caller.

### The cost: the gather is a copy

On every step, for every layer, every request's *whole history* is copied out of the pool before
attention reads it. Per token of history that's 2 × 2 heads × 64 × 4 B = 1 KB per layer, so
24,576 B per token across layers. Phase 3's attention read each request's contiguous cache once.
Phase 4 reads the scattered history once to copy it, writes the copy, then attention reads the
copy: **up to three passes over the history instead of one** (CPU caches soften this for small
histories).

A real PagedAttention kernel (Phase 5, GPU) avoids the copy: it follows the block table inside the
kernel and reads each block where it lives. On a CPU in plain PyTorch, reading block by block in
a Python loop would be far slower than one big gather, so the gather is the standard CPU fallback.
8.10 measures the cost.

---

## 8.6 The scheduler: memory on demand, preemption by recomputation (D-029)

### What changed from Phase 3

Phase 3's scheduler admitted a request only if its **worst case** fit, then never thought about
memory again. Phase 4's scheduler owns the `BlockAllocator` and every request's block table, and
asks for blocks **just in time**: before giving a request `n` tokens to compute this step, it
extends the request's table to cover `computed + n` tokens.

```python
def _grow(request, count):
    needed = blocks_needed(request.computed + count, block_size) - len(request.block_table)
    blocks = allocator.allocate(needed)          # usually 0 (still room in the last block) or 1
    if blocks is None: return False
    request.block_table += blocks
    return True
```

A decoding request needs a new block only once every 16 tokens.

### When the pool runs out

Taking memory on demand means the pool can run out **in the middle of someone's answer**: every
running request keeps growing. There are three classic answers (D-029):

| Option | What happens | Cost |
|---|---|---|
| A. Reserve the worst case (Phase 3) | Never runs out | Wastes memory, fewer requests fit |
| B. Swap | Copy a victim's blocks to slower memory, copy back later | Transfer time; needs a second memory tier (GPU → CPU RAM). Pointless here: we're already in CPU RAM |
| C. **Recompute** | Throw away the victim's cache; later redo it as one prefill | Wasted compute (the recomputed tokens) |

We chose **C**, the default in vLLM's current (V1) engine. Reasons: no new machinery (below), and
prefill is the cheap, compute-efficient kind of work (Chapter 4: many tokens per pass), so
recomputing a history costs far less than generating it did.

### Preemption needs almost no new code

Recall Phase 3's one rule (Chapter 6): each request has **known** tokens (prompt + generated so far)
and **computed** tokens (already in its cache); each step it gets `min(known − computed, budget)`.

To preempt a request:

```python
def _preempt(request_id):
    allocator.free(request.block_table)     # memory back to the pool
    recomputed_tokens += request.computed   # count the wasted work
    request.computed = 0                    # "nothing of mine is cached any more"
    request.block_table = ()
    del running[request_id]
    waiting.appendleft(request_id)          # FRONT of the line: it was admitted before them
    num_preemptions += 1
```

Its **known** tokens (its prompt *and* everything it has generated) are kept. When it is admitted
again, the normal rule gives it `known − 0` tokens: a prefill over prompt + generated text, chunked
if needed. The last chunk reaches `computed == known`, so it samples, and generation continues as
if nothing happened. Its random generator was never touched, so even with sampling it draws the
same next token. (The recomputed keys and values come from a batched prefill rather than
token-by-token decode, so they can differ in the last digits, the same floating-point caveat as
Phase 3; the tests verify the *tokens* are identical.)

### The rules, in order (`schedule()`)

1. **Serve running requests oldest first.** For each: try to grow its table. If there aren't
   enough free blocks, **preempt the youngest running request** (the most recently admitted) and retry; repeat
   until the allocation succeeds, or until the youngest *is* this request (it preempts itself and
   the walk ends: everyone after it is already gone).
2. **If anything was preempted this step, admit nobody this step.** Otherwise the victim (now at
   the front of the queue) could be re-admitted immediately into memory that is about to be needed
   again, and preempted again: churn with no progress.
3. **Admit waiting requests FCFS** while seats, budget and memory allow. Memory check:
   - `on_demand`: blocks for the head's *first chunk* are free (allocate them);
   - `reserve`: the head's *worst case* fits next to everyone's worst case (Phase 3's rule,
     counted in blocks). Kept as a switch so the benchmark can compare the two policies on
     identical storage.
4. A request whose worst case exceeds the **whole pool** is rejected at `add` (it could never
   finish even alone).

### Why the youngest? Why can't it deadlock?

- **Youngest usually loses the least.** The most recently admitted request usually has the least
  computed work (not always: a young request with a long prompt can have more), so preempting it
  tends to waste the least recomputation. More importantly, it keeps first-come-first-served fairness: the
  oldest requests are never disturbed by newer ones.
- **Liveness (no deadlock, no livelock).** The oldest running request is served first and only ever
  preempts *younger* requests. In the worst case it preempts all of them and runs alone, and rule 4
  guarantees it fits alone. So the oldest request always finishes; then the next oldest becomes the
  oldest, and so on. Every request eventually completes. You can say this in an interview as: "a
  strict age order plus 'any single request fits the pool' gives progress".
- **Thrashing** (repeatedly preempting and recomputing) is still possible when the pool is far too
  small: the work completes, but slowly. The benchmark counts `recomputed_tokens` to show it.

---

## 8.7 A traced example (work it through)

This trace was produced by running the real `Scheduler` (script-driven, each request generating
exactly its maximum), so every number is what the code does. Limits: `max_num_seqs = 3`, budget
8 tokens per step, **block size 4, pool of 5 blocks (20 slots)**.

| Request | Prompt | Max new | Worst case (prompt + max − 1) | Worst-case blocks |
|---|---|---|---|---|
| A | 6 | 6 | 11 | 3 |
| B | 5 | 6 | 10 | 3 |
| C | 3 | 2 | 4 | 1 |

Notation: `B[2:5]` = B computes its tokens 2, 3, 4; `*` = that chunk samples a new token.

### On demand (Phase 4)

| Step | Chunks | Block tables after scheduling | Free (after scheduling → after finishes) | Event |
|---|---|---|---|---|
| 1 | A[0:6]\*, B[0:2] | A (0, 1), B (2) | 2 | A's 6-token prompt needs 2 blocks; B gets the last 2 tokens of budget (chunked prefill) |
| 2 | A[6:7]\*, B[2:5]\*, C[0:3]\* | A (0, 1), B (2, 3), C (4) | 0 | B finishes its prompt and crosses into a 2nd block; C admitted; pool full |
| 3 | A[7:8]\*, B[5:6]\*, C[3:4]\* | same | 0 → 1 | C reaches its 2 tokens: **done**, block 4 freed |
| 4 | A[8:9]\*, B[6:7]\* | A (0, 1, 4), B (2, 3) | 0 | A writes position 8: needs a 3rd block, takes the freed block 4 |
| 5 | A[9:10]\*, B[7:8]\* | same | 0 | |
| 6 | A[10:11]\* | A (0, 1, 4) | 2 → 5 | B must write position 8 → needs a 3rd block, none free → **B is the youngest, so B preempts itself**: blocks 2, 3 freed, 8 computed tokens thrown away, B to the front of the queue. Nobody admitted this step. A reaches 6 tokens: **done**, all blocks free |
| 7 | B[0:8] | B (2, 3) | 3 | B re-admitted. It now *knows* 9 tokens (5 prompt + 4 generated); budget 8 → it recomputes 8 (chunked), no sample yet |
| 8 | B[8:9]\* | B (2, 3, 0) | 2 | B's last known token computed → samples its 5th token |
| 9 | B[9:10]\* | B (2, 3, 0) | 2 → 5 | B's 6th token: **done** |

9 steps, 1 preemption, 8 recomputed tokens.

### Reserve the worst case (Phase 3's rule, same pool)

A reserves 3 blocks. B would need 3 more: 3 + 3 = 6 > 5, so B waits, and C waits behind B
(head-of-line, no skipping). A runs **alone** for steps 1–6. Then B and C run together (steps
7–8), then B alone. **12 steps, no preemption.**

What to take from it:

- On demand ran all three requests at once in a pool that, by the worst-case rule, holds at most
  two of them (A + C or B + C), and that first-come-first-served actually ran as A alone, because B
  was next in line and didn't fit beside A. That is the whole benefit: more requests per step →
  fewer steps.
- The price was one preemption and 8 recomputed tokens, done as part of a single cheap prefill
  step (step 7).
- Every request produced exactly the tokens it would have produced alone (the tests check this
  on real models, 8.9).
- B's table after re-admission is `(2, 3, 0)`: scattered, in an order unrelated to physical
  position. Only the table knows the order.

---

## 8.8 The engine (D-031)

The engine changes surprisingly little, because the scheduler and `forward_paged` did the work:

- `__init__` allocates **one pool** (`allocate_paged_cache(config, num_blocks, block_size, …)`)
  and keeps it as `engine.cache`. No per-request cache objects any more.
- `step()`:

```python
chunks = scheduler.schedule()                          # also grows tables / preempts
paged = [PagedChunk(tokens[c.start : c.start + c.num_tokens],   # tokens = prompt + generated
                    c.start,
                    scheduler.block_table(c.request_id),
                    c.samples) for c in chunks]
logits = forward_paged(weights, config, self.cache, paged)
... sample exactly as in Phase 3 ...
```

- A preempted request needs **nothing** from the engine: its prompt, generated tokens, sampling
  settings and seeded generator stay in the engine's `_Request`; the scheduler simply schedules it
  again from `start = 0`.
- `validate` rejects a request whose worst case, rounded up to whole blocks, exceeds the pool.
- `stats()` keeps every Phase 3 field and adds `allocated_cache_tokens`, `num_preemptions`,
  `recomputed_tokens`. `reserved_cache_tokens` now means "slots unavailable to new requests":
  allocated blocks in `on_demand` mode, worst-case promises in `reserve` mode.
- The server gains `--block-size` and `--allocation` flags; its HTTP API is unchanged.

---

## 8.9 Proving it correct (D-032)

The chain of trust extends by one link: **Phase 4 is checked against Phase 3 and Phase 2**, which
are checked against Phase 1, which is checked against Hugging Face.

| Test file | What it proves |
|---|---|
| `test_block_manager.py` | ceiling division; all-or-nothing allocation; FIFO reuse; double free, unknown and repeated ids rejected without changing state; `used + free = total` after a random sequence |
| `test_paged_cache.py` | the hand-worked slot example from 8.3; write-then-gather returns exactly what was written; untouched slots stay zero; other layers untouched; a rejected write leaves the pool unchanged |
| `test_paged_model.py` | a multi-step mixed batch (chunked prompt, decode tokens, a request joining later, one not needing logits) gives the same logits as Phase 3's `forward_batch` within 1e-5, with **shuffled** block tables; stored K/V equal the contiguous caches; two different tables for the same request give the same logits; every invalid input rejected before any write |
| `test_scheduler.py` | Phase 3's own tests still pass with `block_size=1, allocation="reserve"` (which *is* Phase 3); growth one block at a time; self-preemption; reserve admits fewer; "requeue first" and "no admission after a preemption" (with another request already waiting); random simulations over block sizes, policies and allocations, checking block accounting at every step and that every request finishes |
| `test_engine.py` | for 7 scheduler settings (greedy), including one pool small enough to force preemption (asserting `num_preemptions > 0`), every request's tokens equal Phase 2 `generate` exactly; a separate test in that pool shows seeded sampling survives preemption |
| `test_qwen_engine_parity.py` (real model) | the five standard prompts, batched, equal Phase 2 greedy; **and again in a tight pool that forces preemption** |

Two testing lessons from this phase, both worth telling in an interview:

1. **Shuffle the block tables.** If every test gave request 0 blocks 0, 1, 2 and request 1 blocks
   3, 4, 5, the pool would look exactly like contiguous caches laid end to end, and a bug that
   ignored the table (e.g. computed `slot = position`) could pass. Shuffled, non-adjacent tables
   make such bugs fail.
2. **A test must be able to fail.** The independent reviewer deleted the "no admission in a step
   that preempted" check, and separately changed "put the victim at the front" to "at the back".
   All tests still passed, because in every test the victim was the only request waiting. The fix
   was a test with another request already waiting. This is the same lesson as Phase 2's sampling
   dial-order test (Chapter 5): check that each rule you claim is actually pinned by a test.

---

## 8.10 Measurements (D-033; laptop CPU, fp32)

### The workload

24 fixed chat questions (`benchmarks/run_phase4.py`), half with short answers ("What is the
capital of France?") and half with long ones ("Explain how a hash table works."), each sent with
`max_tokens = 256`, greedy, **stopping naturally** at the end-of-answer token, all submitted at
once. Prompts are 34–40 tokens (chat format with the default system prompt). The real answer
lengths:

```
8 11 11 12 12 13 46 49 60 64 129 215 254 256 256 256 256 256 256 256 256 256 256 256
```

13 answers stopped on their own (6 of them within 13 tokens); 11 hit the 256 cap. 3,700 output
tokens in total. This spread is the realistic part: the client says "up to 256", and the server
cannot know which answers will be short.

### Experiment 1: the same memory, reserved vs on demand

Pool of **2,048 slots** (128 blocks of 16, ≈ 50 MB), at most 16 running, 512-token budget. Every
request's worst case is 37 + 255 = 292 slots = 19 blocks, so the reserve rule fits at most
6 at once (6 × 19 = 114 ≤ 128 blocks).

These numbers are **deterministic** (identical in every run that measured them):

| | Reserve (Phase 3 rule) | On demand, 2,048 slots | On demand, **1,024 slots** |
|---|---|---|---|
| Steps to finish everything | 776 | **446** (−43%) | 680 |
| Requests running per step (mean) | 4.7 | **8.2** (1.74×) | 5.4 |
| Slots held / actually used (mean) | 1,440 / 724 | 1,323 / 1,261 | 867 / 827 |
| Held memory that is used (mean used ÷ mean held) | **50%** | **95%** | 95% |
| Preemptions | 0 | 8 | 27 |
| Recomputed tokens | 0 | 1,441 | 2,527 |
| Answers identical to the first config | – | yes | yes |

(The raw results also have a `mean_cache_use` column: the average of each step's used ÷ held
ratio, 0.55 for reserve. It weighs every step equally, including the late steps when few requests
remain, so it differs from mean used ÷ mean held. The documents quote the latter.)

And the timings, from three separate runs (they are **not** deterministic, see below):

| Run | Reserve tok/s | On demand 2,048 tok/s | On demand 1,024 tok/s | On demand 2,048 ÷ reserve |
|---|---|---|---|---|
| 1 | 18.6 | 24.6 | 21.5 | 1.32× |
| 2 (repeat) | 16.1 | 23.5 | – | 1.46× |
| 3 (published) | 11.5 | 14.8 | 13.5 | 1.29× |

Mean request latency was lower on demand in every run (by 3–27%), p90 by 15–30%.

How to read it:

1. **Reserving wastes half of held memory** on this workload: on average 716 of 1,440 held slots
   were empty, because most reservations were for tokens never written (short answers) or not
   written yet. On demand, 95% of held memory holds real tokens; the rest is the partly filled
   last block of each request.
2. **Freed memory turns into more requests per step** (4.7 → 8.2), so the same 3,700 tokens need
   43% fewer steps. That is Phase 3's lesson again (one weight read, more tokens) applied to
   memory.
3. **Throughput rose 1.3–1.5×, less than the 1.74× step reduction**, because a step with more
   requests costs more on a CPU (Chapter 6: batch 4 ≈ 108 ms, batch 8 ≈ 158 ms per step), and
   8 preemptions added 1,441 recomputed tokens (about a third more tokens processed, all as cheap
   prefill). On a GPU, where a step costs nearly the same at 4 or 8 requests, the gain should
   approach the step ratio (a prediction, not yet measured).
4. **Half the memory on demand beat the full memory reserved**: 1,024 slots on demand needed 680
   steps vs 776 and was 1.16–1.17× faster, despite 27 preemptions. That is the headline: paging
   roughly doubles effective cache capacity on this workload.
5. **Correctness held under stress**: every configuration, including 27 preemptions, produced
   token-for-token the same 24 answers.

### Why the timings move so much

The same configuration (on demand, 2,048 slots, block size 16) took 150 s, 157 s and 250 s as
part of experiment 1 in the three runs, and 123 s and 124 s when experiment 2 repeated it later in
runs 1 and 3: an identical 446 steps every time, and a 2× spread in time (250 s vs 124 s within
the same run 3). The laptop's speed drifts with temperature, power state and background activity.
So: **conclusions rest on the deterministic counts** (steps, requests per step, waste,
preemptions), **ratios are taken within one run**, and absolute tokens/s are not compared across
runs. Quote "1.3–1.5×", not "1.46×".

### Experiment 2: block size (on demand, 2,048 slots; deterministic columns)

| Block size | Steps | Running per step | Wasted slots (mean) | Held memory used | Preemptions |
|---|---|---|---|---|---|
| 1 | 437 | 8.42 | 0 | 100% | 7 |
| 8 | 442 | 8.32 | 29 | 98% | 8 |
| **16** | 446 | 8.25 | 62 | 95% | 8 |
| 64 | 469 | 7.84 | 245 | 83% | 9 |
| 256 | 600 | 6.13 | 812 | **54%** | 7 |

- Waste grows with block size, as predicted: each running request leaves on average about half a
  block empty (62 slots across ~8 requests at size 16 ≈ 7.5 each).
- **Block size 256 is about as wasteful as reserving the worst case (54% vs 50%)**: a request with 40 tokens
  still holds a whole 256-slot block. Paging only helps if blocks are small compared to requests.
- Between 1 and 16 the difference is small (437 vs 446 steps). Smaller blocks cost more
  bookkeeping (longer tables, more scattered reads), so 16 is a good middle. (The tokens/s column
  in `benchmarks/results/phase4.md` is too noisy to rank block sizes; use the steps.)

### Experiment 3: what the gather copy costs

One decode step, every request with 256 tokens of history, Phase 3's contiguous
`forward_batch` vs `forward_paged` (shuffled tables). The two are **timed alternately, 15 pairs**,
and the overhead is the median of the per-pair differences, so drift during the run cancels out
(the first attempt timed all of one then all of the other, and the same contiguous step measured
anywhere from 258 to 683 ms).

| Requests | Block size | Contiguous | Paged | Paired overhead |
|---|---|---|---|---|
| 1 | 16 | 75 ms | 79 ms | ≈ 0 (−1.5%, noise) |
| 16 | 16 | 319 ms | 324 ms | **+6%** |
| 16 | 1 | 306 ms | 327 ms | +9% |
| 16 | 256 | 315 ms | 311 ms | +1% |

At 16 requests × 256 tokens, each step gathers 16 × 256 × 24,576 B ≈ 100 MB. At ~46 GB/s one pass
over that is ~2 ms, three passes ~7 ms, about 2% of the step; the measured ~6% (~20 ms) suggests
the rest is per-call overhead of 24 layers × 16 requests = 384 gathers, each two `index_select`
calls (keys, values), 768 in all
(an inference, not separately timed). Block size 1, where every row is a separate scattered read,
costs the most, as memory locality predicts. **On this CPU the copy is a modest tax**; it grows
with history length and batch size, and on a GPU it would be pure waste next to an in-place
kernel. That is Phase 5's target, now with a number to beat.

---

## 8.11 Costs and limitations (say these before you're asked)

- **The gather copy.** Every step copies every request's history out of the pool, per layer. On
  this CPU it is a modest cost (8.10); on a GPU it would be wasteful. Phase 5's kernel removes it.
- **Recomputation is wasted work.** In the tight pool, recomputed tokens were 68% as many as the
  answers' tokens. It is cheap per token (prefill), but it is not free, and a far-too-small pool
  thrashes.
- **The per-request Python loop remains.** Phase 3's main bottleneck (24 layers × requests small
  attention calls per step) is untouched; paging changes where K/V live, not how attention is
  launched. One kernel over all requests is Phase 5.
- **Preemption policy is simple.** Youngest-first by admission order; no priorities, no swap, no
  partial preemption (freeing only some of a victim's blocks), no "watermark" of spare blocks kept
  free to reduce churn (vLLM's older engine kept 1%).
- **No sharing yet.** Two requests with the same system prompt store it twice. Block tables make
  sharing possible (two tables pointing at one block); Phase 6 adds it, with reference counts.
- **CPU timings are noisy.** This laptop's speed drifts within a run (the same configuration ran
  123 s and 150 s). Conclusions rest on the deterministic numbers (steps, requests per step, waste,
  preemptions); throughput ratios are quoted as ranges across runs.

---

## 8.12 How this compares with vLLM

| Topic | vLLM | This project |
|---|---|---|
| Block size | 16 by default | 16 by default |
| Allocation | on demand, from a free block queue | same |
| Block sharing | reference counts; prefix caching by hashing full blocks | not yet (Phase 6) |
| Out of memory | V1 engine: preempt by recompute, newest request first (older engine: swap or recompute) | recompute, most recently admitted first |
| Attention over blocks | custom GPU kernels read blocks in place via the block table (PagedAttention, FlashAttention/FlashInfer backends) | gather into a contiguous copy, then plain attention (Phase 5: Triton kernel) |
| Pool size | measured at start-up: a utilization fraction of total GPU memory, minus weights and peak activations | a fixed `max_cache_tokens` |

---

## Check yourself

1. Name the three kinds of waste in contiguous per-request caches. Which ones does paging remove,
   and what waste is left?
2. Map these OS terms onto the paged KV cache: frame, page table, page fault, swapping.
3. Block size 4, table `(9, 1, 6)`: which slots hold positions 0, 5 and 10?
4. Why is a free list enough for this allocator, when `malloc` needs much more?
5. Why must `allocate` be all-or-nothing, and `free` validate before changing anything?
6. In `forward_paged`, why is it safe to write all new K/V before any request gathers?
7. What does the gather cost, and what replaces it on a GPU?
8. What are the three options when the pool runs out? Why recompute here?
9. Show that preemption needs almost no new code, using `known` and `computed`.
10. Why preempt the youngest request? Prove that no request can be stuck forever.
11. Why admit nobody in a step that preempted?
12. Redo the 8.7 trace with a pool of 6 blocks. Is anyone preempted?
13. Why must tests use shuffled block tables?
14. In the benchmark, what made on-demand faster, in numbers? Why did it need fewer steps?
15. Why did block size 256 behave like worst-case reservation?
16. Why are steps and requests-per-step better evidence here than tokens per second?

### Answers

1. Reserved-for-the-future, over-reservation (early stops; the paper's "internal fragmentation"),
   external fragmentation. Paging removes nearly all of it; what's left is internal fragmentation
   confined to each request's last block: at most `block_size − 1` empty slots.
2. Frame → block; page table → block table; page fault → crossing into a new block triggers an
   allocation; swapping → preemption (we recompute instead of swapping).
3. Position 0 → block 9, offset 0 → slot 36. Position 5 → block 1, offset 1 → slot 5. Position 10 →
   block 6, offset 2 → slot 26.
4. Blocks are all the same size and the table makes physical position irrelevant, so any free block
   is the right one: no searching for contiguous runs, no fragmentation of free space.
5. A partial allocation would hold memory while the request still can't run. Validating first
   means a bad call (a double free) can't leave the allocator half-updated; a double free would
   later give one block to two requests, which would silently corrupt each other's K/V.
6. Chunks never share a block (checked up front), so writing one request's slots can't change
   another's history. A request does see its own new tokens, which causal attention requires.
7. A copy of every request's history per layer per step (up to three passes over the history
   instead of one). A paged-attention GPU kernel follows the table and reads blocks in place.
8. Reserve the worst case (never runs out, wastes memory); swap blocks to slower memory (needs a
   second memory tier, pointless when the cache is in CPU RAM); recompute (wastes compute, needs no
   new machinery). Recompute: simple, and prefill is the cheap, compute-efficient kind of work.
9. Preemption frees the blocks and sets `computed = 0`, keeping `known` (prompt + generated). The
   unchanged rule then gives it `known − computed` tokens: a prefill over everything, after which
   its last chunk samples and generation continues.
10. It usually has done the least work, so the least is recomputed, and older requests are never disturbed
    (FCFS). The oldest running request only ever preempts younger ones; at worst it runs alone,
    and any single request fits the pool (checked at `add`), so it finishes. Then the next oldest is
    oldest. By induction every request finishes.
11. The victim would sit at the front of the queue with its blocks just freed, so it would be
    re-admitted immediately into memory the running requests are about to need, then preempted
    again: churn without progress.
12. With 6 blocks: in step 6, B needs a third block; A holds 3 and B 2, so 1 is free and B takes it.
    No preemption, and everything finishes in 7 steps instead of 9. One extra block removed the
    preemption and its recomputation.
13. With adjacent tables, the pool looks like contiguous caches end to end, so a bug that ignores
    the table (e.g. slot = position) can pass. Shuffled tables make it fail.
14. On demand ran ~8.2 requests per step instead of ~4.7, so the same 3,700 tokens took 446 steps
    instead of 776 (−43%); held memory was 95% used instead of 50%. Throughput rose 1.3–1.5× (steps
    with more requests cost more, so time falls less than step count).
15. Each request takes at least one 256-slot block, even when it has written 40 tokens, so most of
    every block is empty: memory use fell to 54%, about the same as reserving the worst case (50%).
16. They are deterministic (identical in every run); wall-clock time on this laptop varied by over
    20% for identical work.
