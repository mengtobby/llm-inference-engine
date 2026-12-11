# Chapter 10: Prefix caching (Phase 6)

Phase 4 made memory a pool of interchangeable blocks. Phase 6 notices that many of those blocks
hold **the same thing**: every request that starts with the same system prompt computes the same
keys and values for it, again and again. Prefix caching keeps finished blocks around, recognizes
them by a fingerprint of their contents, and lets a new request **reuse** them instead of
recomputing them. After this chapter you can explain why reuse is mathematically safe, the
fingerprint, the reference-counted cache and its eviction order, the one subtle timing rule in
the scheduler, how it was proven, and what it measured.

Decisions: D-040 to D-046 in [DECISIONS.md](../../DECISIONS.md), delegated like Phases 3–5.

---

## 10.1 The problem: the same prefix, computed over and over

Real traffic repeats itself at the start:

- **System prompts.** A product sends the same few hundred tokens of instructions ("You are a
  support assistant. Be concise. Never ask for passwords…") in front of every user's message.
- **Few-shot examples.** A fixed block of worked examples before each question.
- **Multi-turn chat.** Turn 5 of a conversation re-sends turns 1–4; only the newest message is
  new.
- **Agents.** A tool-using loop re-sends its growing transcript on every step.

Phase 6's benchmark puts a fixed support-assistant system prompt in front of the 24 chat
questions. Without caching, all 24 requests compute that prefix. With it, the first request computes it,
and the others start from its blocks. Prefill is compute-bound (Chapter 5), so every skipped
prompt token is real work saved, and it shows up exactly where users notice: **time to first
token**.

---

## 10.2 Why reuse is correct: causality

The key and value stored for position `p` in layer `l` are computed from the hidden state at
`p`, which (because attention is **causal**, Chapter 2) depends only on tokens `0..p`. Nothing
after position `p` can change it. So if two requests have exactly the same tokens in positions
`0..p`, their keys and values at every position up to `p`, in every layer, are **identical**,
and computing them once is enough.

Three conditions hide in "exactly the same", and an interviewer may check you know them:

1. **The same tokens, from the very start.** The same sentence at a different position, or
   after different earlier text, has different K/V (different context, and RoPE rotates by
   position). That's why the fingerprint must cover the whole prefix (10.4).
2. **The same model and weights.** One engine serves one model here. Engines that serve several
   adapters (LoRA) or image inputs must put those into the fingerprint too; vLLM does.
3. **The same numbers, up to rounding.** A prefix computed as part of a different batch may
   differ in the last bits of floating point (Chapter 3), so outputs with caching on can, in
   rare near-ties, differ from caching off. In fp32 on this machine every test and both
   benchmarks produced identical tokens; the benchmark checks it every run.

---

## 10.3 Design options (D-040)

| Option | How a hit is found | Granularity | Used by |
|---|---|---|---|
| **A. Hash each block** (chosen) | fingerprint of "this block's tokens + everything before"; a dictionary maps fingerprint → block | whole blocks | vLLM ("automatic prefix caching") |
| B. Radix tree | walk a tree of all cached token sequences | single tokens | SGLang ("RadixAttention") |
| C. Explicit API | the client names a prefix to keep | whatever the client says | some hosted APIs' "context caching" |

A fits the Phase 4 machinery exactly: a hit is just "put an existing block id into the new
request's block table", and the data structure is a dictionary plus a counter per block. Its
cost is granularity: only **full** blocks are shared, so up to `block_size − 1` tokens of a
shared prefix are recomputed (with 16-token blocks, at most 15), or one full block (16) when
the shared part is the whole prompt and ends exactly on a block boundary, because the last token
must always be run (10.6). B matches to the token and
represents branching conversations naturally, but needs a tree with node splitting and its own
eviction walk. C needs every client to cooperate.

---

## 10.4 The fingerprint: a chained hash (D-041)

A **hash function** turns any amount of data into a short fixed-size value (a *digest*) such that
equal inputs always give equal digests, and different inputs almost never collide. **SHA-256**
gives 32-byte digests and is *cryptographic*: nobody knows how to find two inputs with the same
digest, even on purpose.

Block `i`'s digest covers its own tokens *and* everything before it, by feeding in the previous
block's digest:

```
digest_0 = sha256(GENESIS  ‖ tokens 0..15)       GENESIS = 32 zero bytes
digest_1 = sha256(digest_0 ‖ tokens 16..31)
digest_2 = sha256(digest_1 ‖ tokens 32..47)       ‖ means "followed by"
```

(Tokens are packed as 8-byte integers.) Because `digest_1` includes `digest_0`, which includes
tokens 0..15, `digest_1` identifies all of tokens 0..31, at the cost of hashing only 16 tokens.
That's the **chain**: identity of the whole prefix for O(block) work per block.

Two blocks with the same 16 tokens after different histories get different digests: exactly
what 10.2 requires. Partial blocks get **no** digest: their contents aren't final.

**Why SHA-256 and not Python's built-in `hash()`?** A collision would hand one request another
request's keys and values: wrong answers, and on a shared server, *one user's prompt influencing
another user's output*. Python's `hash()` is 64 bits, not designed to resist deliberate
collisions, and randomized per process. vLLM offers SHA-256 for its prefix-cache hashes for this
reason. Cost: a few microseconds per block, invisible next to a forward pass.

---

## 10.5 The cache: reference counts and lazy eviction (D-042, `prefix_cache.py`)

Phase 4's allocator only knew "free" or "in use". Sharing needs three new ideas.

**Reference count.** Each block counts how many running requests have it in their table. A
shared system-prompt block used by 10 requests has count 10. Freeing a request decrements its
blocks' counts; a block is really free only at 0.

**Cached-but-free.** When a block's count reaches 0, its contents are still valid. So it goes
on the free queue **keeping its digest**. If a new request wants that digest, it is *revived*
(taken off the free queue, count back to 1). If instead memory is needed, `allocate` takes it from
the queue and **only then** forgets the digest (*eviction*). Nothing is thrown away until the
space is actually needed, and cached blocks count as free memory, so caching never reduces how
many requests fit.

**Eviction order.** The free queue is first-in-first-out, so the block released longest ago is
evicted first (least recently used, roughly). One refinement: when a request finishes, its blocks
are queued **in reverse table order**, so its last blocks (its own answer, rarely shared) are
evicted before its first blocks (the system prompt, the most likely to be wanted again).

The state, exactly as in the code:

```
_refcount[block]       how many requests hold it
_free                  OrderedDict of blocks with count 0, in eviction order (front first)
_cached[digest]        → block      (only complete, written blocks)
_digest[block]         → digest     (the inverse map)
```

and the operations the scheduler uses:

| Call | What it does |
|---|---|
| `lookup(digests)` | longest run of cached digests **from the start**, stopping at the first miss (later blocks depend on the missed one) |
| `revive_cost(blocks)` | how many of them are currently free (taking them uses free memory) |
| `acquire(blocks)` | count +1 each; revive from the free queue if at 0 |
| `allocate(n)` | take `n` from the front of the free queue, evicting digests; all-or-nothing |
| `free(blocks)` | count −1 each; blocks reaching 0 go to the back, in reverse order |
| `register(block, digest)` | remember a completed block; **first writer wins** if two blocks have the same digest |

`OrderedDict` is used for the queue because a revive pulls a block out of the *middle*, which a
plain `deque` can't do in constant time.

---

## 10.6 The scheduler (D-043)

Two moments matter: when a request is admitted (look up) and when its blocks become complete
(register).

**Lookup at admission.** A request being admitted has no blocks yet (new, or re-admitted after
preemption). With `known` tokens (prompt, plus any generated before a preemption):

```
n       = (known − 1) // block_size          full blocks strictly before the last token
digests = block_hashes(tokens[: n * block_size])
hits    = allocator.lookup(digests)
computed = len(hits) × block_size            these tokens are skipped
```

Why `known − 1`? The model must run on at least the **last** token to produce the logits for
the next one. Capping there also guarantees that every position the request *writes* lies in a
block allocated for it alone, never in a shared one. Then the usual memory check (new blocks
needed + blocks revived from the free queue ≤ free blocks), `acquire(hits)`, `allocate(new)`,
table = hits + new, and the first chunk starts at `computed`.

**Registration waits one step.** The scheduler marks tokens "computed" when it *hands out* a
chunk, before the engine runs the forward pass that writes their keys and values. So a block's
digest is registered at the **start of the next `schedule()`** (and in `finish` and preemption,
before blocks are released), when the write has certainly happened. The rule keeps one simple
invariant: *every shared block a chunk reads was completed in an earlier step, and no block is
written by one chunk while appearing in another's table.* (Within one forward pass our engine
writes all new keys before reading any, per layer, so a same-step hit would happen to read correct
data; relying on that would tie the scheduler to the forward pass's internal ordering. The
one-step delay costs a hit only when two identical prompts arrive in the very same step.)

**Preemption gets cheaper for free.** A preempted request registers its completed blocks before
releasing them. When it comes back, its own blocks are often still cached, so "recompute" becomes
mostly "look up".

**Liveness is unchanged.** The oldest request only preempts younger ones; once it's alone it holds
every block it references, and its table never repeats a block (a repeated digest would need the
same whole prefix at two positions), so Phase 4's argument (any single request fits the pool) still
proves it finishes.

**Accounting.** `allocated_tokens` counts each physical block once, however many requests share
it; `used_tokens` stays the *logical* sum of computed tokens over requests, so with sharing it can
exceed what's physically allocated. New counters: `prefix_hit_tokens` and `prefix_query_tokens`
(their ratio is the hit rate).

Caching requires `allocation="on_demand"`: with sharing, "slots promised to each request" is no
longer a sum you can check.

---

## 10.7 A traced example

Block size 4. Two prompts that share 8 tokens (`S1..S8`, a tiny "system prompt"):

```
A = S1 S2 S3 S4 | S5 S6 S7 S8 | Q1 Q2 Q3                 11 tokens
B = S1 S2 S3 S4 | S5 S6 S7 S8 | R1 R2 R3 R4 | R5         13 tokens
```

| Step | Event | Allocator after |
|---|---|---|
| 1 | A admitted. Nothing cached. Gets blocks 0, 1, 2; computes all 11 tokens. | counts: 0→1, 1→1, 2→1 |
| 2 (start) | Register A: `11 // 4 = 2` full blocks. Block 0 ← `d0 = sha(GENESIS‖S1..S4)`, block 1 ← `d1 = sha(d0‖S5..S8)`. Block 2 is partial: not registered. | cached: d0→0, d1→1 |
| 2 | B admitted. `n = (13−1)//4 = 3` digests: d0, d1, d2' (for R1..R4). Lookup → hits [0, 1], miss at d2'. `computed = 8`. Needs `blocks_needed(13) − 2 = 2` new blocks: 3, 4. Table [0, 1, 3, 4]; first chunk = positions 8..12 (5 tokens instead of 13). | counts: 0→2, 1→2, 2→1, 3→1, 4→1 |
| … | A finishes (say after 2 new tokens: its first answer token filled block 2, so `finish` registers block 2 first). Then `free([0, 1, 2])`: block 2 reaches 0 and goes to the free queue, still cached; blocks 0 and 1 drop to 1 (B still uses them). | |
| … | B finishes: blocks 4, 3, 1, 0 reach 0, queued **in that order**: tail first, so blocks 0 and 1 (the shared prefix) are the last to be evicted. | 0 and 1 free but still cached |
| later | C arrives with the same 8-token prefix: revives blocks 0 and 1 from the free queue: a hit with no running request holding them. | |

---

## 10.8 The forward pass, engine and server (D-044)

**Forward pass.** Phase 4's `_validate` rejected any block appearing in two chunks' tables.
Now a block may be shared **if no chunk writes it this step**. The blocks a chunk writes are
those covering its new positions, `table[start // B] … table[(end − 1) // B]`; each must appear in
no other chunk's table. The attention backends (loop, batched, Triton) needed no change: they
already read through block tables, so two tables pointing at the same physical block simply read
the same memory.

**Engine.** It passes token ids to the scheduler (it needs them for hashing), and reports
`RequestOutput.num_cached_tokens` (prompt tokens reused when the request was first admitted) and
`EngineStats.prefix_hit_tokens`, `prefix_query_tokens` and `computed_tokens` (every token run
through the model).

**Server.** `--enable-prefix-caching`; each response's `usage` carries
`prompt_tokens_details.cached_tokens`, the same field OpenAI's API uses to report cached prompt
tokens (hosted APIs bill those at a discount precisely because they cost less to serve).

Off by default here, so Phases 3–5 numbers stay reproducible; vLLM's current engine turns it on
by default because the bookkeeping is nearly free.

---

## 10.9 Proving it correct (D-045)

- **Hashes:** deterministic; same block tokens after a different prefix → different digest;
  partial blocks ignored.
- **Allocator:** reference counts, revival, eviction forgetting digests, reverse-order release,
  first-writer-wins, and a seeded random sequence of operations checking after every operation
  that free + used = total, count 0 exactly for queued blocks, and the two maps are inverses.
- **Scheduler:** a second identical prompt hits after the first is computed; two identical
  prompts in the *same* step don't; the hit stops at `known − 1`; a preempted request re-admits
  at its hit length reusing its old blocks; random simulations with shared prefixes check at every
  step that every block a chunk writes has count exactly 1, that accounting is exact, that
  preemptions really happen, and that every request finishes.
- **Forward pass:** shared read-only blocks give the same logits as private copies; a shared
  written block is rejected.
- **Engine:** with caching on, every request's tokens equal Phase 2 `generate` (greedy and seeded
  sampling), including in a pool small enough to force preemptions, with hits > 0.
- **Server:** the second identical 13-token request reports `cached_tokens = 12` (3 blocks of 4).
- **Real model:** the five standard prompts behind a shared system prompt, caching on, equal Phase
  2 greedy.

**What review caught.** The first build's code was right, but its tests never actually combined
caching with preemption: the engine test's pool was large enough that nothing was preempted, and
the random simulation preempted once in six configurations. The blind reviewer measured that,
blocked the merge, and the fix round added a deterministic preempt-and-re-hit test and a pool
that forces preemptions. The second reviewer then ran its own 3,200 random simulations (about
12,000 preemptions and 128,000 hit tokens), checking that every position a chunk reads holds K/V
written earlier for exactly that token and prefix: no violations.

---

## 10.10 Measurements (D-046; laptop CPU, fp32)

All numbers: [benchmarks/results/phase6.md](../../benchmarks/results/phase6.md). The workload:
a 320-token customer-support system prompt in front of each of the 24 chat questions (8,184
prompt tokens in all, ~341 per request), up to 64 new tokens, 16-token blocks, a pool big enough
that nothing is preempted. Each setting runs caching off, on, on, off; the times are the mean of
the two runs (drift control); the counts are deterministic (identical in both runs, checked).

### Scenario 1: everyone arrives at once

| | Caching off | Caching on |
|---|---|---|
| Tokens run through the model | 9,171 | **2,131** (−77%) |
| … of which prompt tokens | 8,184 | 1,144 (−86%) |
| Reused tokens (hit rate) | 0 | 7,040 (86%) |
| Mean time to first token | 18.4 s | **4.5 s** (4.1× faster) |
| p90 time to first token | 33.3 s | 6.7 s |
| Wall time / tokens per second | 47 s / 21.5 | 17.5 s / 57.7 (2.7×) |
| Outputs | – | identical |

Why time to first token improves so much: the step budget is 512 tokens, and without caching
each prompt costs ~341 of them, so only about 1.5 prompts are prefilled per step and the 24th
request waits through ~16 prefill steps. With caching, a new prompt costs ~21 tokens (its last
partial block plus the question), so the seats fill almost at once.

7,040 = 22 × 320: **22 of the 24 requests** reused the first 20 full blocks (320 tokens) of the
shared prefix (the chat template's opening tokens plus the system prompt, 328 tokens in all; the
last 8 shared tokens sit in a partial block and are recomputed). The first two were admitted in the
same step (the budget fit request 0's 340 tokens and the first 172 of request 1's), so request 1 couldn't hit request 0's blocks: the one-step registration rule of
10.6, visible in the data.

### Scenario 2: one new request every 2 steps

| | Caching off | Caching on |
|---|---|---|
| Tokens run through the model | 9,171 | 1,811 |
| Reused tokens | 0 | 7,360 = 23 × 320 (every request after the first) |
| Mean / p90 time to first token | 1.63 s / 1.75 s | **0.31 s / 0.31 s** (5.3×) |
| Steps | 110 | 110 |

Arrivals are spread out, so nobody queues long either way; caching still cuts each request's own
prefill from ~341 tokens to ~21, and that is the whole time to first token.

### Control: no shared system prompt

The same 24 questions with Qwen's default chat template, whose own short system line ("You are
Qwen, created by Alibaba Cloud…") is still a shared prefix: one full block.

| | Caching off | Caching on |
|---|---|---|
| Prompt tokens | 888 | 888 |
| Tokens run through the model | 2,046 | 1,886 |
| Reused tokens | 0 | 160 = 10 × 16 |
| Mean time to first token | 3.8 s | 3.6 s |
| Wall time | 21.5 s | 21.0 s |

Only 10 requests hit: the first 14 were all admitted in the first step (13 short prompts fit the
512-token budget whole, and the 14th started with a partial chunk), so none of them could reuse another's block. When there's little to share,
caching costs nothing measurable (the hashing is microseconds) and helps a little.

### What these numbers say

- Prefix caching turns repeated prefill into a dictionary lookup: a direct cut in compute and in
  time to first token, proportional to how much of each prompt is shared.
- Outputs were identical with caching on and off in every scenario (fp32, greedy).
- Burst arrivals lose a few hits to the same-step rule (2 of 24 here; 14 of 24 in the control).
  A scheduler that admitted one request with a given prefix per step, or registered blocks the
  moment they were written, would recover them.

---

## 10.11 Costs and limitations

- **Block granularity**: up to `block_size` shared tokens are recomputed per request (15 from
  the partial block, or a full block when the whole prompt is shared).
- **Same-step misses** in bursts (above).
- **No cache-aware scheduling.** The queue is first-come-first-served. SGLang reorders waiting
  requests to maximize hits (longest shared prefix first).
- **Simple eviction.** Least recently released first, with tails before heads. No notion of
  "hot" prefixes, no second tier: production systems can move evicted KV blocks to CPU memory or
  disk (e.g. vLLM with LMCache) and bring them back later.
- **The cache dies with the process.**
- **A timing side channel.** A hit makes time to first token visibly shorter, so on a server
  shared by several customers, one could probe whether a given prefix (say, someone's document)
  was recently sent. vLLM lets a request add a per-tenant "cache salt" to its hash so caches can't
  be shared across tenants; here, one engine is one trust domain.

---

## 10.12 How this compares with vLLM and SGLang

| | minivllm Phase 6 | vLLM | SGLang |
|---|---|---|---|
| Matching | chained SHA-256 per full block | chained hash per full block (SHA-256 available); includes LoRA/multimodal/salt | radix tree over tokens |
| Eviction | LRU-like free queue, tails first | same idea (free queue, reverse order) | LRU over tree leaves |
| Default | off | on (current engine) | on |
| Extra | `cached_tokens` in `usage` | same field; KV offload connectors | cache-aware scheduling |

---

## Check yourself

1. Why is it correct to reuse another request's keys and values for a shared prefix? Name the
   three conditions.
2. Why must block `i`'s fingerprint include every earlier block? How does chaining do that
   cheaply?
3. Why SHA-256 and not Python's `hash()`?
4. A block's reference count drops to 0. What happens to its contents and digest, and when are
   they finally lost?
5. Why are a finished request's blocks queued in reverse order?
6. A 37-token prompt is fully cached (block size 16). How many tokens does it compute, and why
   not zero?
7. Why does registration wait until the next `schedule()`? What does that rule cost, and where
   did it show up in the measurements?
8. In scenario 1, why did time to first token improve 4× while wall time improved 2.7×?
9. What security issue does a shared prefix cache create, and how do production systems handle it?

### Answers

1. K/V at position p depend only on tokens 0..p (causal attention). Conditions: identical tokens
   from the very start (positions included), the same model/adapters, and accepting rare last-bit
   floating-point differences (none observed here).
2. The same 16 tokens after different earlier text have different K/V. Each digest hashes the
   previous digest plus 16 tokens, so it covers the whole prefix with O(block) work.
3. A collision would serve wrong K/V, possibly another user's; SHA-256 is collision-resistant,
   Python's 64-bit `hash()` isn't (and is randomized per process). Cost is negligible.
4. It goes to the back of the free queue, still holding its data and digest (cached but free).
   A matching request can revive it. It's lost only when `allocate` takes it from the front of
   the queue for new data (eviction).
5. A request's last blocks (its own answer) are rarely shared; its first (system prompt) often
   are. Reverse order puts the tail nearer the front of the queue, so it's evicted first.
6. Lookup covers full blocks before `known − 1 = 36`: `36 // 16 = 2` blocks = 32 tokens reused,
   5 computed. Not zero because the model must run the last token to produce the next token's
   logits, and stopping one block short keeps every written block private.
7. "Computed" is set when the chunk is handed out, before the forward pass writes the K/V.
   Waiting a step keeps the rule "no block is written by one chunk while in another's table" and
   avoids depending on the forward pass's internal ordering. Cost: two identical prefixes
   admitted in the same step can't share. Seen as 22/24 hits in scenario 1 and 10/24 in the
   control.
8. Time to first token was dominated by queueing for prefill (only ~1.5 long prompts per 512-token
   step); caching shrank each prefill to ~21 tokens, emptying that queue. Wall time also includes
   the decode steps (64 tokens per request), which caching doesn't change.
9. Hit timing leaks whether a prefix was recently sent by someone else. Mitigation: scope the
   cache per tenant (vLLM's cache salt mixed into the hash), or don't share across trust domains.
