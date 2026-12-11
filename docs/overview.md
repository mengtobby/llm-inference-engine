# How the whole engine fits together (Phases 1–7)

This is the map. Each phase has its own detailed explainer ([Phase 1](phase1.md),
[Phase 2](phase2.md), [Phase 3](phase3.md), [Phase 4](phase4.md), [Phase 5](phase5.md),
[Phase 6](phase6.md), [Phase 7](phase7.md)); the whole project as one report is
[report.md](report.md). This page shows how the pieces connect, by following
one request from the moment someone sends it to the moment the last word comes back. For the full
course (theory, code walkthroughs, exercises, interview preparation), see
[docs/lesson/](lesson/README.md).

Read it top to bottom once. Every term is defined the first time it appears.

---

## 1. What the project is, in one paragraph

A **large language model (LLM)** is a giant function: give it some text, and it gives back, for
every possible next word-piece, a score for how likely that piece is to come next. To write an
answer you call it over and over: pick a piece, add it to the text, ask again. An **inference
engine** is the program that does this calling efficiently, for many people at once. vLLM is the
famous one. This project builds a small version from scratch ("minivllm") around the model
Qwen2.5-0.5B (0.5 billion learned numbers, called **weights** or **parameters**).

Three words used everywhere:

- **Token**: a word-piece. "Hello world!" is 3 tokens. The model only ever sees token numbers
  (IDs), never letters. The **tokenizer** converts text ↔ token IDs.
- **Logits**: the scores the model outputs, one per possible token (151,936 of them).
- **Forward pass**: one run of the model over some tokens. It produces logits.

---

## 2. The seven phases, as layers of one building

| Phase | Question it answers | Analogy | Main files |
|---|---|---|---|
| 1. Forward pass | "Given text, what are the next-token scores?" | The **kitchen**: the cook who can make a dish | `layers.py`, `model.py`, `weights.py`, `config.py` |
| 2. KV cache + sampling | "How do I write a whole answer for one person without redoing work?" | The cook's **notepad** (remember what's already done) and **dice** (choose a dish) | `kv_cache.py`, `sampling.py`, `generation.py`, `generate.py` |
| 3. Continuous batching + server | "How do I serve many people at once?" | The **restaurant**: a front desk, a host deciding who sits where, and a cook who makes many plates per trip | `batch_model.py`, `scheduler.py`, `engine.py`, `server.py`, `loadgen.py` |
| 4. Paged KV cache | "How do I fit more people into the same memory?" | **One shared notebook**: each diner takes a page at a time from anywhere in it and keeps an index card of their pages, instead of reserving a whole stack of pages up front | `block_manager.py`, `paged_cache.py`, `paged_model.py`, changes in `scheduler.py` and `engine.py` |
| 5. Faster attention | "How do I stop doing attention one person at a time?" | **One trip to the shelf**: instead of fetching each diner's pages separately, fetch everyone's at once (CPU), or read them where they lie without photocopying (GPU kernel) | `decode_attention.py`, `kernels/paged_attention.py`, `decode_bench.py`, changes in `paged_model.py` |
| 6. Prefix caching | "Why redo work another person already did?" | **A shared recipe card**: if your order starts exactly like an earlier one, reuse the pages already written for that part | `prefix_cache.py`, changes in `scheduler.py`, `paged_model.py`, `engine.py`, `server.py` |
| 7. Comparison | "Is it right, and how does it stack up?" | **A blind taste test** against the standard kitchen (Hugging Face) | `compare_bench.py`, `benchmarks/hf_baseline.py`, `benchmarks/make_plots.py` |

Each layer uses the one below it without changing it. Phase 3 never edits the Phase 1 math or
the Phase 2 cache; it calls them. Phase 4 swaps *where* the cache lives (one shared pool instead
of one buffer per request) but calls the same Phase 1 attention. Phase 5 changes *how* attention
reads the pool, Phase 6 lets requests *share* blocks, and Phase 7 only measures. And each layer is
tested against the one below: Phase 1 is checked against Hugging Face (the reference
implementation), Phase 2 against Phase 1, Phase 3 against Phase 2, Phase 4 against Phases 3 and 2,
Phase 5 against Phase 4, Phase 6 against caching off, and Phase 7 checks the whole engine against
Hugging Face directly.

---

## 3. Follow one request through the whole system

Someone sends: *"Tell me a joke"*, max 50 tokens, over the network. Here is everything that
happens, in order. File names point to where it lives.

### Step 1: The front desk receives it (`server.py`, Phase 3)

The **server** is a program that listens for requests over HTTP (the protocol web browsers use).
It speaks the same format as OpenAI's API (`POST /v1/completions`), so any tool built for OpenAI
or vLLM can talk to it.

- It checks the request is sensible (temperature not negative, prompt not empty, not too long).
  Bad requests get an error immediately (HTTP 400) and never reach the model.
- The **tokenizer** turns the text into token IDs: `"Tell me a joke"` → `[40451, 752, 264, 21646]`.
- It hands the request to the **AsyncEngine** and promises to send tokens back as they arrive
  (**streaming**, using a format called Server-Sent Events: each new token is sent as a small
  `data: {...}` message, so the person sees words appear one by one).

**Why a separate "AsyncEngine"?** The model computation takes ~100 ms per step and blocks
whatever runs it. If the server ran it directly, it could not even accept new connections during
that time. So the AsyncEngine runs the model in a separate worker thread (a second line of
execution inside the same program) and the server stays responsive. New requests and
cancellations are queued and handed to the engine *between* steps, so only one thing ever
touches the engine at a time (no chance of two threads corrupting its bookkeeping).

### Step 2: The request joins the waiting line (`engine.py`, `scheduler.py`, Phase 3)

The **engine** gives the request an ID, its own random-number generator (seeded, so the same
seed gives the same answer), and puts it in the **scheduler**'s waiting line.

### Step 3: The host decides who runs this round (`scheduler.py`, Phase 3)

The engine works in **steps**. Each step = one forward pass over a batch of tokens from many
requests. Before each step, the scheduler decides what goes in:

1. **Everyone already running gets their next token computed first.** A request that is writing
   its answer needs exactly 1 token per step.
2. **Then newcomers are admitted, first come first served**, as long as three limits hold:
   at most 16 requests running, at most 512 tokens in this step's pass, and enough cache memory.
3. **Memory rule (Phase 4)**: cache memory is one shared pool cut into **blocks** of 16 token
   slots. A request takes blocks only as it actually writes tokens (its prompt first, then one more
   block every 16 generated tokens), recorded in its **block table** (the list of its blocks). A
   newcomer is admitted if the blocks for its first chunk are free. If a running request needs a
   block and none is free, the most recently admitted request is **preempted**: its blocks are
   freed, it goes back to the front of the line keeping the text it has written, and later its
   cache is recomputed in one pass. (Phase 3 instead reserved every request's worst case, prompt +
   max tokens − 1 slots, up front; that rule is still available as a switch for comparison.)
4. **Shared prompt starts are reused (Phase 6, `prefix_cache.py`, if enabled)**: before a
   newcomer's prompt is computed, the scheduler fingerprints each full 16-token block of it (a
   chained SHA-256 hash: each block's fingerprint covers all the text before it too) and looks the
   fingerprints up. Blocks another request already computed (a shared system prompt, say) go
   straight into the newcomer's block table, counted as shared, and only the rest of the prompt is
   computed. Blocks keep their contents after their last user finishes, until the memory is needed.
5. **Long prompts are split ("chunked prefill")**: if a newcomer's prompt is longer than the
   token budget left, only part of it goes this step, the rest next step. This stops one huge
   prompt from freezing everyone else's answers.

This re-deciding every step is **continuous batching**. The old way (**static batching**) formed
a group and ran it until *everyone* in it finished; a person wanting 5 tokens waited for the
person wanting 500, and newcomers waited for the whole group. With continuous batching, finished
requests leave immediately and waiting ones take their seats on the very next step.

### Step 4: The cook makes many plates in one trip (`paged_model.py`, Phases 3–4, using Phase 1)

Our request is admitted. Its 4 prompt tokens go into this step's batch together with, say, 1
token each from 10 other requests that are mid-answer: 14 tokens in total.

**The key idea of batching.** Running the model means reading all ~2 GB of weights from memory.
For a single token, the computer spends almost all its time *reading* weights, not doing math
(Phase 1 measured this: 1 token takes 62 ms, 16 tokens take only 108 ms). So process 14 tokens
from 11 different requests in one pass, and they all share that one expensive read.

How, when the requests have nothing to do with each other? Nearly every part of the model treats
each token on its own, as one row of numbers:

| Model part (Phase 1) | Looks at other tokens? | In a batch |
|---|---|---|
| Embedding (token ID → 896 numbers) | No | All 14 rows at once |
| RMSNorm (rescale the row) | No | All 14 rows at once |
| Q/K/V/O projections (matrix multiplies) | No | All 14 rows at once |
| RoPE (rotate by position) | No, uses each row's own position | All 14 rows at once |
| **Attention** | **Yes**: a token reads the earlier tokens *of its own request* | **Per request** |
| MLP (SwiGLU) | No | All 14 rows at once |
| Final norm + lm_head (→ logits) | No | Only the rows that need a new token |

So the batch is just all the tokens glued into one list (a **flattened** or "ragged" batch, no
padding). Everything runs once over the whole list, except attention. Up to Phase 4, attention
looped over the requests. For each request, it:

1. Writes that request's new **keys** and **values** into the shared pool, at the slots its block
   table points to (all requests' writes happen together in one operation).
2. Collects ("gathers") that request's whole history from its blocks into one contiguous copy, and
   lets its new tokens look at it.

The Phase 1 attention function is then called exactly as before. A block may be shared between
requests only if nobody writes it in this step (Phase 6), so one request's writes never touch
another's history.

**Phase 5 changed the decode part of this.** Requests that are mid-answer contribute exactly one
token each ("decode rows"). Instead of one gather and one attention call per request per layer,
all decode rows now go through **one** batched path: either one gather of every history plus
batched `einsum`s (`decode_attention.py`, the default on every device), or, when chosen with
`--attention triton` (meant for GPUs), one Triton **kernel** that walks each request's block
table and reads its keys and values directly from the pool, with no copy
(`kernels/paged_attention.py`). Prompt chunks (several new tokens) still use the per-request loop.

(In Phase 3, `batch_model.py`, each request
had its own private Phase 2 `KVCache` instead of a block table; that version is kept as the
reference the paged version is tested against.)

Logits are computed only for the last token of each request that is ready to pick its next
token: our request's 4th prompt token, and each mid-answer request's 1 token.

### Step 5: Roll the dice (`sampling.py`, Phase 2)

For each of those requests, its logits become a token using *its own* settings:
temperature, top-k, top-p, and its own seeded random generator. Greedy (temperature 0) just takes
the highest score. Because each request has its own generator, being batched with strangers never
changes anyone's answer.

### Step 6: Bookkeeping (`engine.py`, Phase 3)

For each new token:

- Is it the model's "end of answer" token, or has the request hit its max tokens? Then it's
  **finished**: the scheduler returns its blocks to the pool, freeing room for someone waiting.
- Otherwise the token is appended to the request's text and becomes its 1 input token next step.

The engine returns the new tokens, and the next step begins.

### Step 7: Back to the person (`server.py`, Phase 3, using Phase 2's `new_text`)

The AsyncEngine drops each new token into the request's own queue. The server turns tokens back
into text and sends it out immediately. One subtlety from Phase 2: some characters (emoji,
Chinese) span several tokens, and half a character can't be shown, so text is held back until the
character is complete.

If the person closes the connection mid-answer, the server notices and **aborts** the request,
so it stops using a seat and memory (its blocks go back to the pool).

---

## 4. The same story as one picture

```
person ──HTTP──▶ server.py ──▶ AsyncEngine ──(between steps)──▶ LLMEngine
                   ▲               │                               │
                   │          per-request                     every step:
                   │           queues                          1. scheduler.schedule()  ── who, how many tokens, which blocks
                   │               ▲                           2. forward_paged()        ── one pass, all requests
                   └── text ◀── new_text ◀── tokens ◀──────     3. sample_next() each    ── own dice per request
                                                               4. finish or continue
forward_paged, per layer (×24):
  [all tokens] norm → Q,K,V → write all new K/V into the pool ─┬─ A: gather A's blocks, attend ─┬─ O → MLP
                                                               ├─ B: gather B's blocks, attend ─┤
                                                               └─ C: ...                        ┘
the pool:  block 0 | block 1 | block 2 | block 3 | block 4 | ...     A's table (0, 3)   B's table (4, 1)
```

The picture shows Phase 4's per-request attention, which prompt chunks still use. Since Phase 5,
all decode rows (one new token per request) skip the per-request branches: one batched path (the
default) or one Triton kernel launch (if chosen) covers them all. With prefix caching (Phase 6), two tables may point at
the same block, e.g. a shared system prompt.

---

## 5. What each phase measured, and why the next phase exists

Every phase ends by measuring, and each measurement exposes the problem the next phase fixes.

| Phase | Key measurement (this laptop, fp32 CPU) | What it exposed |
|---|---|---|
| 1 | Logits match Hugging Face (max difference 1.5e-4; same greedy text). 1 token = 62 ms, 16 tokens = 108 ms. | Generating means rerunning everything for every token (wasteful), and single tokens waste the weight read (memory-bound). |
| 2 | With a KV cache, each new token costs a flat ~62 ms; up to 14.9× faster whole requests at 512-token prompts. | One person at a time: the machine reads 2 GB of weights to make *one* token. |
| 3 | Batching 16 requests: 3.7× the output tokens/s of one-at-a-time (16.6 → 61.9); through the server with 16 users 3.5×, but each user's words arrive 3.8× slower. Continuous beats static by 1.2× on mixed lengths. Answers identical to Phase 2. | Worst-case cache reservations leave ~20% of reserved memory empty, limiting how many people fit; and half of each batch-16 step is a per-request attention loop. |
| 4 | Paged KV cache, same 24 chat questions and same memory: requests running per step 4.7 → 8.2, steps needed 776 → 446, memory actually used 50% → 95% of what is held, 1.3–1.5× tokens/s. Half the memory on demand still beat the full memory reserved. Answers identical to Phase 2, including after preemption. | The per-request attention loop is still there, and now each request's history is copied out of the pool every step: exactly what one GPU kernel that reads the blocks directly removes. |
| 5 | Batched decode attention: a batch-16 decode step 1.9× faster (median of paired ratios; median times 416 → 247 ms), the whole chat workload 1.41× faster, operator calls per step 50,264 → 8,392. The Triton kernel matches the reference at Qwen's real shapes in Triton's interpreter (GPU speed pending). | What's left of a decode step is the weight multiplies. But every request still recomputes prompt text others already sent (system prompts). |
| 6 | Prefix caching, 320-token shared system prompt: prompt compute −86%, mean time to first token 18.4 → 4.5 s (all at once) and 1.6 → 0.3 s (staggered). Identical answers. | Everything so far is compared with itself. How does it compare with the standard library? |
| 7 | Against Hugging Face, 24 chat requests: identical 3,700 tokens in all four systems; one at a time a tie (1.02×); engine 4.56× HF one at a time; mean finish 31 s vs 56 s for HF's static batch. | What remains needs a GPU: kernel timing and vLLM ([gpu.md](gpu.md)). |

---

## 6. File map

```
src/minivllm/
  config.py        Phase 1  model shape (layers, heads, sizes) read from config.json
  weights.py       Phase 1  load + check the 494M numbers from model.safetensors
  layers.py        Phase 1  the math: linear, RMSNorm, RoPE, softmax, attention, SwiGLU
  model.py         Phase 1+2 forward (no cache), forward_with_cache (one request)
  tokenizer.py     Phase 1  text <-> token IDs, chat format
  hub.py           Phase 1  find/download the model files (pinned version)
  kv_cache.py      Phase 2  one request's key/value memory
  sampling.py      Phase 2  temperature, top-k, top-p, seeded dice
  generation.py    Phase 2  generate one answer for one request
  generate.py      Phase 2  command-line demo (`python -m minivllm.generate "..."`)
  benchmark.py     Phase 2  timing helpers
  batch_model.py   Phase 3  forward_batch: many requests in one pass (now the test reference)
  scheduler.py     Phase 3,4,6 who runs each step, which blocks, preemption, prefix lookup
  engine.py        Phase 3-6 the step loop: scheduler + forward_paged + sampling
  server.py        Phase 3-6 HTTP server + AsyncEngine (`python -m minivllm.server`)
  loadgen.py       Phase 3  fake users that measure the server (`python -m minivllm.loadgen`)
  serving_bench.py Phase 3  engine-only batching benchmarks
  block_manager.py Phase 4  hands out block numbers (free list)
  paged_cache.py   Phase 4  the shared key/value pool: slot arithmetic, write, gather
  paged_model.py   Phase 4-6 forward_paged: many requests in one pass over the pool
  paging_bench.py  Phase 4  reserve vs on-demand, block sizes, gather cost
  decode_attention.py Phase 5 batched decode attention for all requests at once (CPU default)
  kernels/paged_attention.py Phase 5 the Triton kernel (reads blocks in place; interpreter on CPU)
  decode_bench.py  Phase 5  decode-step timing, end to end per backend, profile
  prefix_cache.py  Phase 6  chained block hashes + reference-counted, evictable block cache
  prefix_bench.py  Phase 6  caching off vs on
  compare_bench.py Phase 7  minivllm side of the HF comparison; agreement and summary
benchmarks/hf_baseline.py Phase 7  Hugging Face one at a time and static batch
benchmarks/make_plots.py  Phase 7  charts from saved results
tests/             one test file per module; *_parity files compare against a reference
benchmarks/        scripts that produce benchmarks/results/phase*.{json,md}
DECISIONS.md       every design choice with alternatives and reasons (D-001 ...)
```

---

## 7. How correctness is chained

Nothing in this project is trusted because it "looks right". Each layer is compared to something
already trusted:

1. **Phase 1 vs Hugging Face**: our forward pass vs the official implementation, layer by layer,
   on random tiny models (fast, run on every change) and the real model.
2. **Phase 2 vs Phase 1**: cached generation must give exactly the same tokens as re-running
   everything without a cache.
3. **Phase 3 vs Phase 2**: every request served by the batching engine (any batch size, any
   budget, chunked or not, static or continuous) must give exactly the same tokens as Phase 2
   generating it alone. Batching is allowed to change *speed*, never *answers*.

4. **Phase 4 vs Phases 3 and 2**: the paged forward pass gives the same logits as Phase 3's
   (with deliberately scattered block tables), and the engine on the paged pool, even when
   requests are preempted and recomputed, gives exactly the same tokens as Phase 2.
5. **Phase 5 vs Phase 4**: the batched path and the Triton kernel give the same attention as the
   per-request loop (within 1e-5), and the engine with either gives the same tokens as Phase 2.
   Deliberately broken kernels (no rescale; ignoring the block table) are caught by the tests.
6. **Phase 6 vs caching off**: with shared blocks, every request's tokens equal Phase 2's, also
   when requests are preempted and come back.
7. **Phase 7 vs Hugging Face, end to end**: the whole engine and HF's own `generate()` produce the
   same 3,700 tokens on 24 real chat requests.

Because of the chain, every answer is transitively Hugging Face's answer, and Phase 7 checks it
directly.

One honest caveat, true for real engines too: when tokens are batched, the computer adds up the
same numbers in a slightly different order, and computer arithmetic gives last-digit differences
for different orders (Phase 1 explained why). So logits are compared with a small tolerance, and
the chosen tokens must be identical.
