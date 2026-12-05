# Phase 3: continuous batching and a streaming server, explained

What Phase 3 built, why, how we know it is correct, what it bought us (measured), and what it
cannot do yet. Part 1 is plain language; later parts add detail. The last part is a list of
likely interview questions with short answers. For how Phase 3 connects to Phases 1 and 2, read
[overview.md](overview.md) first.

---

## Part 1: The short version

**The problem.** After Phase 2, the engine serves one person at a time. Each new token costs
~62 ms, and almost all of that is spent *reading the model's 2 GB of weights from memory*, not
doing math. Making one token per weight read wastes most of the machine.

**The fix: batching.** Make tokens for many people in the same pass. The weights are read once
and every request's token uses them. Phase 1 already measured why this works: a pass over 1
token takes 62 ms, a pass over 16 tokens only 108 ms.

**Continuous batching.** Re-decide who is in the batch *every step*. When someone's answer
finishes, their seat is given to the next person in line on the very next step, instead of
waiting for the whole group to finish (that older way is *static batching*).

**A server.** A web server (`python -m minivllm.server`) that speaks the same request format as
OpenAI and vLLM, and streams each word back as soon as it exists. Plus a *load generator* that
pretends to be many users and measures how fast and how responsive the server is.

**Results on this laptop** (real Qwen2.5-0.5B, fp32, CPU, 8 threads):

| What | One at a time (Phase 2 behaviour) | Batched (Phase 3) |
|---|---|---|
| 16 requests, 32 tokens each: total output speed | 16.6 tokens/s | **61.9 tokens/s (3.7×)** at batch size 16 |
| Same work through the HTTP server | 14.7 tokens/s (1 user at a time) | **51.4 tokens/s (3.5×)** with 16 users at once |
| Mixed answer lengths: continuous vs static | static: 34.1 tokens/s, mean wait 7.6 s | **continuous: 41.3 tokens/s, mean wait 6.3 s** |

And the answers do not change: every request served in a batch gives exactly the same tokens as
Phase 2 serving it alone (tested on tiny models and on the real model).

The price: each *individual* user's words arrive more slowly when many share the machine
(63 ms → 239 ms between words at 16 users). Batching trades a little per-user speed for a lot of
total capacity. Part 3 explains every number.

---

## Part 2: The ideas, from zero

### 2.1 Why one-at-a-time wastes the machine

A computer has two speeds that matter here:

- how fast it can **do arithmetic** (~299 billion operations per second measured in Phase 1),
- how fast it can **fetch numbers from memory** (~46 GB/s measured in Phase 1).

To make one token, the model must fetch all 494 million weights (2 GB in fp32) and do about one
multiply-add per weight. Fetching 2 GB at 46 GB/s takes ~43 ms. The arithmetic for one token takes
only a few ms. So the processor spends most of its time *waiting for memory*: decoding is
**memory-bound**.

Analogy: a chef who must walk to the warehouse for ingredients for every single plate. The walk
takes 40 minutes; cooking takes 3. Carrying ingredients for 16 plates in one trip costs barely more
than for one.

**Batching is that shared trip.** With 16 tokens in a pass, each weight is fetched once and used
16 times. The extra cost is just the extra arithmetic, until arithmetic becomes the bottleneck
(Phase 1 estimated that happens around 13 tokens per pass on this CPU; beyond that, more tokens
cost proportionally more).

### 2.2 How can unrelated requests share one pass? (the "flattened" batch, D-020)

The requests have different lengths and are at different stages: one might be reading a 64-token
prompt, another writing its 30th word. How do they share a calculation?

Look at what each part of the model does (Phase 1):

- Embedding, RMSNorm, the Q/K/V/O projections, RoPE, the MLP and the final lm_head all work on
  **each token separately**: one row of 896 numbers in, one row out. They don't care which
  request a row came from.
- **Attention is the only step where a token looks at other tokens**, and it must only see
  tokens of *its own request*.

So the engine glues every request's new tokens into one list (one long "sentence" of T rows, no
padding), runs everything except attention once over all T rows, and runs attention separately
for each request, against that request's own Phase 2 KV cache. That is `forward_batch` in
`batch_model.py`.

The alternative, padding every request to the same length, would waste work: a 1-token decode
sitting next to a 64-token prompt would be padded to 64 tokens of junk.

### 2.3 Prefill and decode in the same pass

Recall from Phase 2: reading a prompt (**prefill**) is many tokens in one pass; writing an answer
(**decode**) is one token per pass. In the flattened batch these mix freely: a step might contain
8 requests' single decode tokens plus 40 tokens of a newcomer's prompt. To the model it is just a
list of 48 rows.

### 2.4 The scheduler (D-021)

Before every step, `scheduler.py` decides what goes in. It is pure bookkeeping (no math, no
PyTorch), so it is tested on its own. The rules:

1. **Running requests first.** Each request has some tokens it has *seen* (prompt plus words
   written so far) and some already *computed* (stored in its cache). It gets
   `seen − computed` more tokens, as many as fit. A writing request always needs exactly 1.
2. **Then newcomers, first come first served**, while three limits hold:
   - at most `max_num_seqs` = 16 requests running,
   - at most `max_num_batched_tokens` = 512 tokens in this pass,
   - enough cache memory (next point).
3. **Memory: reserve the worst case.** A newcomer asking for up to N new tokens reserves
   `prompt + N − 1` cache slots on admission (the same number Phase 2 allocated). If the total
   would exceed `max_cache_tokens` = 16,384 slots (≈ 403 MB in fp32), it waits. Nobody behind it
   jumps the queue (otherwise a big request could wait forever: *starvation*).
4. **Chunked prefill.** If a newcomer's prompt is longer than the token budget left, only part of
   it goes in this step and the rest in later steps. The request only gets a new word once its
   whole prompt is done.
5. **Static mode** (for comparison only): admit a new group only when the running group is empty.

Why reserve the worst case? Because then a running request can never run out of memory halfway
through its answer, so the engine never has to pause someone to make room (*preemption*). The
cost is waste: memory is held for words that are not written yet, or never written at all if the
answer ends early. Part 3 measures it. Fixing it is Phase 4.

### 2.5 The engine (D-022)

`engine.py` runs the loop. One `step()`:

1. ask the scheduler for this step's chunks,
2. give each newly admitted request its own KV cache (Phase 2's `allocate_kv_cache`),
3. one `forward_batch` call for everyone,
4. for each request that reached the end of its known tokens, pick its next token with *its own*
   sampling settings and *its own* seeded random generator (Phase 2's `sample_next`),
5. finish requests that produced the stop token or hit their length limit (free their cache and
   reservation); the rest get their new token queued for next step.

The engine is deliberately synchronous (it just does steps when asked), which makes it easy to
test: a test can call `step()` in a loop and compare the results with Phase 2.

### 2.6 The server (D-023)

`server.py` puts the engine on the network.

- **Format**: `POST /v1/completions` in the OpenAI shape (`prompt`, `max_tokens`,
  `temperature`, `top_p`, `stream`), plus vLLM's extras `top_k`, `seed`, `ignore_eos`. Any client
  written for OpenAI or vLLM works, and the Phase 7 comparison can point the same load generator
  at real vLLM.
- **Streaming**: with `stream: true` the reply is a stream of *Server-Sent Events*: a line
  `data: {...}` per new token, then `data: [DONE]`. That's how chat apps show words appearing.
- **The AsyncEngine bridge.** A web server has to keep juggling many connections. A model step
  blocks for ~60–250 ms. So one background task runs each step in a worker thread
  (`asyncio.to_thread`) while the web server keeps accepting requests. New requests and
  cancellations are queued and applied *between* steps, so the engine is only ever touched by one
  thread at a time, and no locks are needed inside the engine.
- **Disconnects**: if a user closes the connection, their request is aborted so it stops using a
  seat and memory.
- **Safety defaults**: binds to `127.0.0.1` (this machine only); invalid requests get a clear
  400 error before reaching the engine.

### 2.7 Measuring a server: TTFT, TPOT, ITL and percentiles (D-024)

- **TTFT, time to first token**: from sending the request to receiving the first word. What a
  user feels as "is it thinking?"
- **TPOT, time per output token**: average time between words after the first. What a user
  feels as reading speed.
- **ITL, inter-token latency**: each individual gap between words. Its worst cases reveal
  stalls.
- **Throughput**: total output tokens per second across everyone. What the operator pays for.
- **Percentiles**: p50 is the median (half of requests were faster); p99 means 99% were faster.
  Averages hide the bad cases that users remember; servers are judged on p99.

The load generator (`loadgen.py`) has two modes:

- **Closed loop, fixed concurrency**: always exactly C requests in flight; when one finishes the
  next starts. Good for "what happens with C users".
- **Open loop, a request rate**: requests arrive at random times (a Poisson process, how
  independent users actually arrive) regardless of whether the server keeps up. This one
  reveals queueing: if the server is slower than the arrival rate, waits grow without limit.
  Closed-loop tests can hide this, because a slow server automatically slows the test down.

---

## Part 3: The measurements

Machine: Intel Core Ultra 7 256V, 8 threads, PyTorch 2.15 CPU, fp32 (D-019: GPU later). Method
(D-016): a warm-up run discarded first; greedy decoding with `ignore_eos` so every request
writes exactly its requested number of tokens; random prompts from ordinary vocabulary tokens.
Raw data: [benchmarks/results/phase3.json](../benchmarks/results/phase3.json). Re-run with
`python benchmarks/run_phase3.py`. Single runs; laptop numbers vary by roughly ±15%.

### 3.1 Batch size: the core win

16 requests, 64-token prompts, 32 new tokens each, all submitted at once. Only the batch size
limit changes. Batch size 1 is exactly Phase 2 behaviour (one request at a time).

| Max batch size | Total time | Output tokens/s | Avg time per step | Speedup |
|---|---|---|---|---|
| 1 | 30.9 s | 16.6 | 60 ms | 1.0× |
| 2 | 22.4 s | 22.9 | 87 ms | 1.4× |
| 4 | 13.8 s | 37.0 | 108 ms | 2.2× |
| 8 | 10.1 s | 50.6 | 158 ms | 3.1× |
| 16 | 8.3 s | 61.9 | 243 ms | **3.7×** |

**What the numbers say.** Total capacity grows with batch size, but less than in proportion: a
step with 16 requests takes 4× as long as a step with one, while doing 16× the tokens. Why not
the 108 ms that Phase 1 measured for a 16-token pass? Section 3.4 takes a step apart.

### 3.2 Continuous vs static batching

16 requests with mixed answer lengths (8, 16, 32 and 64 tokens, repeating), at most 8 running at
once. Latency = time from submission until that request's last token.

| Policy | Total time | Output tokens/s | Mean latency | p90 latency | Avg cache in use | Avg reserved / used slots |
|---|---|---|---|---|---|---|
| continuous | 11.6 s | 41.3 | 6.3 s | 10.2 s | 81% | 526 / 415 |
| static | 14.1 s | 34.1 | 7.6 s | 12.8 s | 80% | 395 / 312 |

**What the numbers say.**

1. **Continuous is 1.2× the throughput and cuts mean latency 17%** (p90 by 20%). In static mode
   each group of 8 contains a 64-token answer, so the group runs 64 steps even though half its
   seats emptied after 8 or 16 steps. Continuous mode fills those seats immediately.
2. **Why only 1.2×?** On this CPU a step with fewer requests is cheaper (section 3.4), so static
   mode's half-empty steps are partly "refunded". On a GPU, where a step costs almost the same
   whether it carries 2 requests or 8, empty seats are pure waste and the gap should be wider.
   That's a prediction to check on the GPU, not a result yet.
3. **About 20% of reserved cache memory is empty at any moment**, even here, where no answer
   stops early (every request writes all its tokens). The empty part is space reserved for words
   not written *yet*. With real answers that stop early, the waste is larger. This is Phase 4's
   "before" number.

### 3.3 Through the server, under load

The real server in its own process, the load generator in another. 16 requests per run, 64-token
prompts, 32 new tokens, closed loop at concurrency 1, 4 and 16.

| Users at once | Output tokens/s | TTFT p50 / p99 | TPOT p50 / p99 | ITL p99 | Whole request p50 |
|---|---|---|---|---|---|
| 1 | 14.7 | 232 / 298 ms | 63 / 66 ms | 69 ms | 2.2 s |
| 4 | 31.0 | 707 / 729 ms | 111 / 125 ms | 179 ms | 4.2 s |
| 16 | 51.4 | 2,460 / 2,855 ms | 239 / 278 ms | 1,380 ms | 9.9 s |

**What the numbers say.**

1. **Capacity 3.5× higher with 16 users**, close to the engine-only 3.7×. HTTP, JSON and the load
   generator sharing the same CPU cost a little.
2. **Each user's words come 3.8× slower** (TPOT 63 → 239 ms). That is the throughput/latency
   trade-off: everyone shares the same steps, and steps with more requests take longer.
3. **TTFT at 16 users: median 2.5 s.** The 16 prompts (1,024 tokens) don't fit one 512-token
   step, and requests already running spend part of each step's budget on their decode tokens,
   so prefill takes two to three large steps. TTFT is skewed (mean 1.9 s, median 2.46 s, p90
   2.66 s): a few early arrivals got their first word quickly, and most waited through several
   large prefill steps. (Inferred from the scheduler rules and this distribution, not timed per
   step.)
4. **ITL p99 of 1.4 s at 16 users is a stall.** Users whose first word came early then had to
   wait through the later large prefill steps before their next word. This is *prefill–decode interference*. Chunked prefill with a *smaller* budget
   shortens such stalls (at the cost of slower prompt processing). Production servers tune
   exactly this knob.
5. With 1 user, TTFT is 232 ms (prefill of 64 tokens plus HTTP), and TPOT is the familiar Phase 2
   63 ms: the batching machinery adds almost nothing when there is no one to batch with.

### 3.4 Where a step's time goes

`benchmarks/step_breakdown.py` times one decode step with B requests (each with 80 tokens of
history) against one plain pass over B tokens, which does the same shared work (weights read
once) but no per-request attention.
Data: [phase3_step_breakdown.json](../benchmarks/results/phase3_step_breakdown.json).

| Requests in step | Shared work | Whole step | Per-request attention part | Tokens/s |
|---|---|---|---|---|
| 1 | 57 ms | 62 ms | 5 ms | 16 |
| 4 | 84 ms | 111 ms | 28 ms | 36 |
| 8 | 103 ms | 183 ms | 80 ms | 44 |
| 16 | 129 ms | 253 ms | **124 ms (49%)** | 63 |

**At 16 requests, half of every step is the per-request attention loop**: 24 layers × 16
requests = 384 separate small attention calls, each with Python overhead and input checks. If
attention cost as little as the shared work, 16 requests would run at ~120 tokens/s instead of 63.

This is the honest bottleneck of Phase 3, and it points directly at the roadmap: Phase 4 stores
every request's cache in one shared pool of blocks, and Phase 5 writes a single GPU kernel that
does attention for *all* requests in one call. That turns 384 calls per step into 24.

---

## Part 4: The design choices, in one line each

Full reasoning in [DECISIONS.md](../DECISIONS.md) (D-019 to D-025). These were made by Claude
under your delegation and are marked "decided (delegated), pending review": you can overturn
any of them.

- **CPU now, GPU later** (D-019). Renting a GPU needs your account. Everything takes a `--device`
  flag; the GPU rerun is one command (Part 6).
- **Flattened batch, per-request attention** (D-020). No padding; shared weight reads; the
  per-request loop is the part Phases 4–5 replace.
- **One rule for prompts and answers, chunked prefill, FCFS, worst-case reservation, no
  preemption** (D-021). Simple and safe; wastes memory (measured; Phase 4 fixes it).
- **Synchronous engine + async bridge** (D-022, D-023). The core is deterministic and testable;
  concurrency lives in a thin layer that only touches the engine between steps.
- **OpenAI-compatible API** (D-023). Same load generator for vLLM in Phase 7.
- **Closed- and open-loop load generator with p50/p90/p99** (D-024).
- **Batching must never change answers** (D-025). Tested against Phase 2, token for token.

Two exceptions to the project's "never modify data in place" rule now exist, both deliberate:
the KV cache buffers (D-013) and the engine's request bookkeeping (D-022, owned by one thread).
Everything the engine hands out is immutable.

---

## Part 5: How we know it is correct

1. **`forward_batch` vs one-at-a-time.** Batches mixing prompt chunks and single decode tokens
   give the same scores as running each request alone through Phase 2's `forward_with_cache`
   (within 1e-5 on tiny models), and leave identical caches.
2. **Engine vs Phase 2, token for token.** Many requests with different prompt and answer
   lengths, greedy and seeded random sampling, under every scheduler setting: batch 1, a tiny
   token budget that forces chunked prefill, memory so tight that requests must wait for others to finish, static mode,
   and requests arriving mid-run. Every request's tokens equal Phase 2's `generate`.
3. **Real model.** The five standard prompts (short, chat, long 494-token, Unicode...) submitted
   together produce exactly Phase 2's greedy tokens. Since Phase 2 matches Hugging Face, Phase 3
   does too.
4. **Scheduler alone.** Budgets, first-come-first-served order, memory admission without skipping,
   chunking, abort, static mode, and a simulation that checks the limits hold at every step.
5. **Server.** Streaming and non-streaming formats; the joined streamed tokens equal the
   non-streamed ones and the offline engine; concurrent requests each get their own correct
   answer; bad input gives 400; a failing step gives an error body or error event; a
   disconnected client's request is aborted and its memory freed; the stop token's text
   (`<|im_end|>`) is not returned.
6. **Load generator.** Percentile maths on hand-computed numbers; an end-to-end run against the
   in-process server; error records from a failing server, including an error event sent
   mid-stream (added in the polish pass after Phase 3: such events used to count as successes).

Totals: 201 tests (173 fast, run in CI on every push; 28 need the real model). Coverage 95%.

An independent reviewer (a fresh AI session that saw only the code and the decisions) approved
the work with no blocking issues; its six non-blocking findings were all fixed (seed range
checking, non-streaming disconnects, error bodies, benchmark warm-up and budget, readable tables).

---

## Part 6: Running it

```bash
# Start the server (it loads the model first)
python -m minivllm.server --threads 8

# In another terminal: stream a completion
curl -N http://127.0.0.1:8000/v1/completions -H "Content-Type: application/json" \
  -d '{"prompt": "The capital of France is", "max_tokens": 20, "temperature": 0, "stream": true}'

# Chat-style: wrap the message in the model's chat format yourself
curl http://127.0.0.1:8000/v1/completions -H "Content-Type: application/json" \
  -d '{"prompt": "<|im_start|>user\nWrite a haiku about memory.<|im_end|>\n<|im_start|>assistant\n", "max_tokens": 40, "temperature": 0}'

# Pretend to be 8 users at once and measure
python -m minivllm.loadgen --url http://127.0.0.1:8000 --num-requests 32 --prompt-len 64 \
  --max-tokens 32 --concurrency 8

# The whole Phase 3 benchmark (starts its own server)
python benchmarks/run_phase3.py
```

Real output from the second command on this laptop:
`Memory's tapestry weaves,\nEchoes of past events,\nTime's gentle hand.`

### Running on a rented GPU (when you're ready)

Everything is written to run on a GPU, but **it has not been run on one yet**. On a Linux box
with an NVIDIA GPU (D-001: an L4 for about $0.40–0.80/hour; shut it down when done):

```bash
git clone https://github.com/mengtobby/llm-inference-engine && cd llm-inference-engine
uv sync                                         # on Linux this installs CUDA PyTorch (D-005)
uv run python benchmarks/run_phase3.py --device cuda
```

Expect much faster absolute numbers, and a different shape: per-step cost should stay almost
flat as the batch grows, so batching should gain far more than 3.7×.

---

## Part 7: Limitations (what Phase 3 does not do)

- **Memory is reserved for the worst case**, so fewer users fit than memory could hold. Phase 4.
- **Attention runs as a Python loop over requests**: half of each step at batch 16. Phases 4–5.
- **No preemption or priorities**: strict first-come-first-served; a request that cannot fit
  waits.
- **Identical prompt beginnings are recomputed** for every request (e.g. a shared system
  prompt). Phase 6.
- **CPU fp32 only so far.** No GPU numbers, no bf16.
- **No chat endpoint**: send chat-formatted text to `/v1/completions` (or use the Phase 2 CLI).
- **No authentication or rate limiting**: the server is for local use and binds to 127.0.0.1.
  Exposing it publicly would need both.
- **Benchmarks are single runs on a laptop** (±15% noise), with the load generator on the same
  CPU as the server.

---

## Part 8: Likely interview questions

**Q: What is continuous batching, and why is it better than static batching?**
Re-deciding the batch every step (iteration-level scheduling, from the Orca paper). Finished
requests leave and waiting requests join immediately, so seats aren't held empty by short
answers waiting for long ones, and newcomers don't wait for a whole batch to end. Measured here:
1.2× throughput and 17% lower mean latency on mixed lengths, on a CPU where the effect is
understated.

**Q: Why does batching speed up decoding at all?**
Decode is memory-bound: each step reads every weight once to make one token. With B tokens in the
step, each weight read is shared by B tokens. Arithmetic intensity grows with B until compute
becomes the limit.

**Q: How do you batch requests of different lengths without padding?**
Concatenate all new tokens into one [T, hidden] matrix. Everything except attention is per-token,
so it runs once over T rows. Attention runs per request against that request's KV cache. (vLLM
does the same; its attention kernel handles all requests in one launch using a table of where
each request's cache lives.)

**Q: What is chunked prefill and what does it trade?**
Splitting a long prompt across several steps under a per-step token budget. A smaller budget
means decode steps are never blocked for long (better inter-token latency for everyone else) but
the long prompt takes more steps (worse time to first token for it). My ITL p99 of 1.4 s at 16
users shows the cost of a large budget.

**Q: Why reserve worst-case memory? What does it cost?**
It guarantees a running request never runs out of cache, so no preemption logic is needed. The
cost is waste: about 20% of reserved memory sat empty even with no early stops, which limits
how many users fit. Paged KV cache (vLLM's PagedAttention, my Phase 4) allocates small blocks on
demand instead, and then needs preemption for when memory does run out.

**Q: How do you know batching doesn't change the answers?**
Every request in the batched engine is compared token for token with the single-request Phase 2
path, under many scheduler settings, with greedy and seeded sampling, and on the real model. Each
request has its own random generator, so batch neighbours can't change its dice rolls. Logits can
differ in the last bits because matrix multiplies sum in a different order for different batch
sizes (floating-point addition isn't associative), so logit comparisons use a tolerance and token
comparisons are exact.

**Q: What are TTFT, TPOT and ITL, and why report p99?**
Time to first token (responsiveness), time per output token (streaming speed), and each gap
between tokens (stalls). Averages hide the worst cases; p99 is what the slowest 1% experience, and
at scale that is many users.

**Q: Closed-loop vs open-loop load testing?**
Closed loop keeps C requests in flight; if the server slows down, the test sends less, which hides
queueing (*coordinated omission*). Open loop sends at a fixed random arrival rate regardless, which
shows what happens when demand exceeds capacity: queues and TTFT grow without bound.

**Q: Why run the model step in a thread? Doesn't Python's GIL prevent that from helping?**
The GIL (Python's lock that lets only one thread run Python code at a time) is released inside
PyTorch's heavy operations, so the event loop can accept connections and stream tokens while a
step computes. The engine itself is only touched by one thread at a time by design.

**Q: Your batch-16 step takes 253 ms but a 16-token forward takes 129 ms. Why?**
The other half is 384 separate small attention calls per step (24 layers × 16 requests) with
Python and launch overhead. The fix is one attention kernel over all requests (Phase 5), with
caches in a shared paged pool (Phase 4). On GPU one would also capture the decode step in a CUDA
graph to remove launch overhead.

**Q: Throughput went up 3.5× but each user got slower. Is that good?**
It is a trade-off the operator chooses. More users per step means more total tokens per second
(cheaper per token) but each step is longer, so each user's stream is slower. Servers set
`max_num_seqs` and the token budget to hit a latency target (for example p99 TPOT under 100 ms)
at the highest throughput that allows.

**Q: Why the OpenAI API format?**
Clients and tools already speak it, and it lets the same load generator benchmark vLLM in Phase
7 for an apples-to-apples comparison.
