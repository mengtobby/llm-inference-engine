# How the whole engine fits together (Phases 1–3)

This is the map. Each phase has its own detailed explainer ([Phase 1](phase1.md),
[Phase 2](phase2.md), [Phase 3](phase3.md)); this page shows how the pieces connect, by following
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

## 2. The three phases, as three layers of one building

| Phase | Question it answers | Analogy | Main files |
|---|---|---|---|
| 1. Forward pass | "Given text, what are the next-token scores?" | The **kitchen**: the cook who can make a dish | `layers.py`, `model.py`, `weights.py`, `config.py` |
| 2. KV cache + sampling | "How do I write a whole answer for one person without redoing work?" | The cook's **notepad** (remember what's already done) and **dice** (choose a dish) | `kv_cache.py`, `sampling.py`, `generation.py`, `generate.py` |
| 3. Continuous batching + server | "How do I serve many people at once?" | The **restaurant**: a front desk, a host deciding who sits where, and a cook who makes many plates per trip | `batch_model.py`, `scheduler.py`, `engine.py`, `server.py`, `loadgen.py` |

Each layer uses the one below it without changing it. Phase 3 never edits the Phase 1 math or
the Phase 2 cache; it calls them. And each layer is tested against the one below: Phase 1 is
checked against Hugging Face (the reference implementation), Phase 2 against Phase 1, Phase 3
against Phase 2.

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
3. **Memory rule**: a newcomer reserves cache space for its worst case up front
   (prompt + max tokens − 1 slots). If that doesn't fit, it waits; nobody behind it jumps the
   line.
4. **Long prompts are split ("chunked prefill")**: if a newcomer's prompt is longer than the
   token budget left, only part of it goes this step, the rest next step. This stops one huge
   prompt from freezing everyone else's answers.

This re-deciding every step is **continuous batching**. The old way (**static batching**) formed
a group and ran it until *everyone* in it finished; a person wanting 5 tokens waited for the
person wanting 500, and newcomers waited for the whole group. With continuous batching, finished
requests leave immediately and waiting ones take their seats on the very next step.

### Step 4: The cook makes many plates in one trip (`batch_model.py`, Phase 3, using Phase 1 + 2)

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
padding). Everything runs once over the whole list, except attention, which loops over the
requests. For each request, attention:

1. Writes that request's new **keys** and **values** into *its own* KV cache (Phase 2).
2. Lets its new tokens look at everything in its cache (its prompt and answer so far).

That is where Phase 2 plugs in: each request still has its own private Phase 2 `KVCache`, and
the Phase 1 attention function is called for it exactly as before. The other requests' caches
are never touched.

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
  **finished**: the scheduler releases its memory reservation and its cache is thrown away,
  freeing room for someone waiting.
- Otherwise the token is appended to the request's text and becomes its 1 input token next step.

The engine returns the new tokens, and the next step begins.

### Step 7: Back to the person (`server.py`, Phase 3, using Phase 2's `new_text`)

The AsyncEngine drops each new token into the request's own queue. The server turns tokens back
into text and sends it out immediately. One subtlety from Phase 2: some characters (emoji,
Chinese) span several tokens, and half a character can't be shown, so text is held back until the
character is complete.

If the person closes the connection mid-answer, the server notices and **aborts** the request,
so it stops using a seat and memory.

---

## 4. The same story as one picture

```
person ──HTTP──▶ server.py ──▶ AsyncEngine ──(between steps)──▶ LLMEngine
                   ▲               │                               │
                   │          per-request                     every step:
                   │           queues                          1. scheduler.schedule()  ── who, how many tokens
                   │               ▲                           2. forward_batch()        ── one pass, all requests
                   └── text ◀── new_text ◀── tokens ◀──────     3. sample_next() each    ── own dice per request
                                                               4. finish or continue
forward_batch, per layer (×24):
  [all tokens] norm → Q,K,V ─┬─ request A: write cache A, attend over cache A ─┬─ O → MLP [all tokens]
                             ├─ request B: write cache B, attend over cache B ─┤
                             └─ request C: ...                                 ┘
```

---

## 5. What each phase measured, and why the next phase exists

Every phase ends by measuring, and each measurement exposes the problem the next phase fixes.

| Phase | Key measurement (this laptop, fp32 CPU) | What it exposed |
|---|---|---|
| 1 | Logits match Hugging Face (max difference 1.5e-4; same greedy text). 1 token = 62 ms, 16 tokens = 108 ms. | Generating means rerunning everything for every token (wasteful), and single tokens waste the weight read (memory-bound). |
| 2 | With a KV cache, each new token costs a flat ~62 ms; up to 14.9× faster whole requests at 512-token prompts. | One person at a time: the machine reads 2 GB of weights to make *one* token. |
| 3 | Batching 16 requests: 3.7× the output tokens/s of one-at-a-time (16.6 → 61.9); through the server with 16 users 3.5×, but each user's words arrive 3.8× slower. Continuous beats static by 1.2× on mixed lengths. Answers identical to Phase 2. | Worst-case cache reservations leave ~20% of reserved memory empty, limiting how many people fit; and half of each batch-16 step is a per-request attention loop. |
| 4 (next) | Paged KV cache: memory handed out in small blocks as needed, not reserved up front. | |
| 5 (later) | One GPU attention kernel for all requests at once, replacing the per-request loop. | |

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
  batch_model.py   Phase 3  forward_batch: many requests in one pass
  scheduler.py     Phase 3  who runs each step (pure bookkeeping, no math)
  engine.py        Phase 3  the step loop: scheduler + forward_batch + sampling
  server.py        Phase 3  HTTP server + AsyncEngine (`python -m minivllm.server`)
  loadgen.py       Phase 3  fake users that measure the server (`python -m minivllm.loadgen`)
  serving_bench.py Phase 3  engine-only batching benchmarks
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

Because of the chain, a Phase 3 answer matching Phase 2 means it also matches Hugging Face.

One honest caveat, true for real engines too: when tokens are batched, the computer adds up the
same numbers in a slightly different order, and computer arithmetic gives last-digit differences
for different orders (Phase 1 explained why). So logits are compared with a small tolerance, and
the chosen tokens must be identical.
