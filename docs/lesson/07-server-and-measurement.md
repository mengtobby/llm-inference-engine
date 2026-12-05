# Chapter 7: The server and measuring it (Phase 3)

The engine from Chapter 6 runs steps when asked. Real users arrive over the network, at random
times, and want words streamed back as they're made. This chapter covers the web server, the
bridge that lets a slow, blocking model step coexist with a responsive server, the streaming
protocol, and how to measure a server honestly.

Files: [server.py](../../src/minivllm/server.py), [loadgen.py](../../src/minivllm/loadgen.py),
[serving_bench.py](../../src/minivllm/serving_bench.py),
[benchmarks/run_phase3.py](../../benchmarks/run_phase3.py). Decisions: D-023, D-024.

---

## 7.1 Background: HTTP, async and threads, from zero

**HTTP** is the request/response protocol of the web. A client sends `POST /v1/completions` with a
JSON body. The server replies with a status code (200 OK, 400 bad request, 500 server error) and a
body.

**FastAPI** is a Python web framework. You write a function per endpoint, and it parses and
validates JSON into typed objects (via **pydantic** models), and serialises results. **uvicorn** is
the server program that runs it.

**asyncio** is Python's way to juggle many connections in **one thread**. Functions marked
`async def` (**coroutines**) can pause at `await` points (waiting for the network, a queue, a
timer) and let other coroutines run meanwhile. The **event loop** is the scheduler that switches
between them. It's cooperative: a coroutine that computes for 200 ms without awaiting **blocks
everyone**.

That's the problem. A model step computes for 60–250 ms without pausing. Run it directly in the
event loop and the server can't accept connections or send tokens during every step.

**The fix: a worker thread.** `asyncio.to_thread(fn)` runs `fn` in a separate thread and lets the
event loop `await` its result while continuing to serve others.

**What about the GIL?** CPython's Global Interpreter Lock lets only one thread run *Python code*
at a time. But PyTorch **releases the GIL** inside its heavy C++ operations (matrix multiplies), so
while the worker thread is inside a matmul the event loop runs freely.

---

## 7.2 The AsyncEngine bridge (D-023)

```
           event loop thread (asyncio)                          worker thread
 ┌──────────────────────────────────────────────────┐      ┌──────────────────┐
 │ HTTP handlers ── generate() ──▶ _pending list     │      │                  │
 │      ▲                         _aborts  list      │      │                  │
 │      │ per-request asyncio.Queue                  │      │                  │
 │      │                                            │      │                  │
 │  _loop task:  apply pending/aborts → engine        │      │                  │
 │               await to_thread(engine.step) ───────┼─────▶│  engine.step()   │
 │               route outputs to each queue ◀───────┼──────│                  │
 └──────────────────────────────────────────────────┘      └──────────────────┘
```

The rule that makes it safe: **the engine is touched by only one thing at a time.**

- HTTP handlers never call the engine's mutating methods. `generate()` appends the request to
  `_pending` (a list of frozen `_PendingRequest` records) and sets an `asyncio.Event` to wake the
  loop.
- The background `_loop` task is the only caller of `add_request`, `abort_request` and `step`,
  and it applies pending adds and aborts **between** steps, never during one.
- `_pending`, `_aborts` and the queues are only touched from the event-loop thread, so they need
  no locks. The worker thread runs nothing but `engine.step()`.
- Validation (`engine.validate`) only reads the immutable config, so handlers can call it any time
  to reject bad requests immediately.

### The loop (`AsyncEngine._loop`)

```python
while True:
    self._event.clear()
    self._apply_pending()                 # add new requests, apply aborts
    self.stats = self.engine.stats()      # snapshot for /health (never read mid-step)
    if not self.engine.has_unfinished():
        await self._event.wait()          # idle: sleep until a request arrives
        continue
    step = create_task(to_thread(self.engine.step))
    outputs = await shield(step)          # (see "shutdown" below)
    for output in outputs:
        queue = self._queues.get(output.request_id)
        if queue is not None: queue.put_nowait(output)
```

A subtle ordering detail: the event is **cleared before** pending requests are applied, so a
request arriving after `_apply_pending` sets the event again and the `wait()` returns immediately.
No request can get stuck.

### One request's life (`AsyncEngine.generate`)

```python
validate(...)                                  # raises → HTTP 400
request_id = uuid4().hex; queue = asyncio.Queue(); self._queues[request_id] = queue
self._pending.append(_PendingRequest(...)); self._event.set()
try:
    while True:
        output = await queue.get()             # suspend until the loop routes a token here
        if isinstance(output, Exception): raise output
        yield output
        if output.finished: break
finally:
    self._queues.pop(request_id, None)
    if not finished:                           # client left early, or an error
        self._aborts.append(request_id); self._event.set()
```

The `finally` block is the **cancellation** path. If the consumer stops iterating (the client
disconnected), the request is queued for abort, which frees its seat and its cache reservation on
the next loop iteration.

### Failure handling

- **`add_request` fails** (should be rare after validation): the error goes into that request's
  queue as a `RuntimeError`.
- **A step raises**: log it, abort **every** in-flight request, push the error to every queue,
  clear pending. The server stays up, and later requests work (a test checks recovery).
- **Shutdown** (`stop()`, run by FastAPI's lifespan on exit): cancel the loop task. The step runs
  under `asyncio.shield`, so on cancellation the loop **waits for the worker thread to finish the
  step** before raising. Otherwise `stop()` could abort requests while the worker thread is still
  mutating the engine. Then every remaining request gets "engine stopped".

---

## 7.3 The HTTP API (D-023)

Two endpoints, created by `create_app(engine, tokenizer, model_name)`:

- `GET /health` → `{"status": "ok", "running": n, "waiting": m}` (from the stats snapshot).
- `POST /v1/completions`: the **OpenAI completions format** (the subset that matters):

| Field | Default | Notes |
|---|---|---|
| `prompt` | required | text (tokenized by the server) or a list of token IDs |
| `max_tokens` | 16 | |
| `temperature`, `top_p` | 1.0, 1.0 | OpenAI's defaults |
| `top_k`, `seed`, `ignore_eos` | 0, none, false | vLLM extensions |
| `stream` | false | Server-Sent Events if true |

**Why the OpenAI format?** Every client and tool already speaks it, and Phase 7 can point the same
load generator at real vLLM for an apples-to-apples comparison.

**Validation.** `CompletionRequest` is a pydantic model with `StrictInt`/`StrictBool` (so `"5"` or
`5.0` isn't silently accepted as 5). Pydantic errors give 422. Semantic errors (empty prompt, too
long, bad sampling values, seed out of `torch.Generator`'s accepted range [−2⁶³, 2⁶⁴−1]) raise
`ValueError` → **400** with an OpenAI-style body `{"error": {"message": ..., "type":
"invalid_request_error"}}`. Bad requests never reach the engine.

### Streaming: Server-Sent Events (SSE)

With `stream: true`, the response is `text/event-stream`: a sequence of lines `data: <json>` each
followed by a blank line, one per generated token, then `data: [DONE]`:

```
data: {"id": "cmpl-…", "object": "text_completion", "created": 1733…, "model": "minivllm",
       "choices": [{"index": 0, "text": " Paris", "token_ids": [12095], "finish_reason": null}]}

data: {... "choices": [{"text": ".", "token_ids": [13], "finish_reason": "length"}],
       "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}}

data: [DONE]
```

This is how chat apps show words appearing. The final chunk carries `finish_reason` and `usage`.

**Text** reuses Phase 2's `new_text`, which holds back half-finished characters. At the finish it
decodes the whole answer and sends whatever is left.

**The stop token's text is hidden.** If the answer ends with `<|im_end|>`, the token ID stays in
`token_ids` (so clients can see why it stopped) but its text is not shown (`shown = ids[:-1]`),
like OpenAI and vLLM. (Found by running the real server: answers ended with a literal
`<|im_end|>`.)

**Errors mid-stream.** Once streaming has started, the 200 status has already been sent, so a
failing step can't become a 500. It's reported as a final event `data: {"error": {...}}` followed
by `[DONE]`. The load generator counts that event as an error. (That was a bug, fixed during the
polish pass: the event used to be silently counted as a successful request.)

**Non-streaming** collects all chunks and returns one JSON body; an engine failure gives a **500**
error body.

### Disconnects free resources

- **Streaming**: when the client disconnects, the server stops iterating the response generator,
  which closes `AsyncEngine.generate` → its `finally` queues the abort.
- **Non-streaming**: a normal endpoint is *not* cancelled when its client leaves, so
  `collect_until_disconnect` runs the collection as a task and polls `request.is_disconnected()`
  every 100 ms. On disconnect it cancels the task (→ abort) and returns 499 (nobody reads it).
  Tests assert the cache reservation drops back to zero.

### Running it

```bash
python -m minivllm.server --threads 8      # 127.0.0.1:8000; also --device, --max-num-seqs,
                                           # --max-num-batched-tokens, --max-cache-tokens, --policy
curl -N http://127.0.0.1:8000/v1/completions -H "Content-Type: application/json" \
  -d '{"prompt": "The capital of France is", "max_tokens": 20, "temperature": 0, "stream": true}'
```

It **binds to 127.0.0.1** by default (only this machine can connect). There's no authentication or
rate limiting, so exposing it publicly would need both.

---

## 7.4 What to measure in a server

| Metric | Definition | What a person feels |
|---|---|---|
| **TTFT** | request sent → first token received | "Is it thinking?" |
| **TPOT** | (stream end − first token time) ÷ (tokens − 1) | reading speed |
| **ITL** (inter-token latency) | each individual gap between consecutive chunks | stutters and stalls |
| **E2E latency** | request sent → last token | total wait |
| **Throughput** | output tokens per second, all users combined | what the operator pays for |

**Percentiles, not averages.** p50 is the median (half of requests were faster). p99 means 99%
were faster. Averages hide the bad cases that users remember, and at scale 1% is many people.
Servers are judged on p99 targets (e.g. "p99 TTFT under 1 s").

`percentile(values, q)` uses **linear interpolation** between sorted values (the same default as
NumPy): rank = (n − 1)·q, then interpolate between the neighbours. For example `[0, 10, 20, 30]`
at q = 0.9: rank 2.7 → 20 + 0.7 × 10 = 27.

### Closed loop vs open loop (`loadgen.py`)

- **Closed loop (fixed concurrency C)**: always exactly C requests in flight; a new one starts when
  one finishes (an `asyncio.Semaphore(C)`). Answers "what happens with C users who each wait for
  their answer?"
- **Open loop (request rate λ)**: requests arrive at random times regardless of whether the server
  keeps up, with gaps drawn from an **exponential distribution** (`rng.expovariate(rate)`). That
  makes arrivals a **Poisson process**, the standard model for independent users.

**Why both: coordinated omission.** In a closed loop, a slow server automatically slows the test
down (fewer requests get sent while it's struggling), which hides queueing. An open loop keeps
sending, so if arrivals exceed capacity, queues and TTFT grow without bound, which is what real
users would experience.

**How the load generator works.** It uses **httpx** (an async HTTP client). Prompts are random
token IDs from a seeded `random.Random` (reproducible, without touching global random state),
drawn only from ordinary vocabulary IDs (below 151,643). Requests are greedy with `ignore_eos`, so
each produces exactly `max_tokens`. For each request it records the start time, the arrival time
of every data chunk, the end time, the token count (from `usage`), and any error (HTTP errors,
malformed events, or an error event). `summarize` computes throughput and mean/p50/p90/p99 of
TTFT, TPOT, ITL and E2E, over successful requests only.

```bash
python -m minivllm.loadgen --url http://127.0.0.1:8000 --num-requests 32 --prompt-len 64 \
  --max-tokens 32 --concurrency 8        # or --rate 2.0 for Poisson arrivals
```

### A useful sanity law: Little's law

**L = λ × W**: average requests in the system = arrival rate × average time each spends there.
In a closed loop, L = C. So throughput (requests/s) ≈ C ÷ E2E latency. Check it against the
measurements below: at C = 16, E2E p50 = 9.9 s → ~1.6 requests/s × 32 tokens ≈ 52 tokens/s.
Measured: 51.4. The numbers are self-consistent.

---

## 7.5 The server under load (measured)

`benchmarks/run_phase3.py` starts the real server in a subprocess (port 8765), polls `/health`
until ready, runs the load generator at each concurrency, then shuts the server down. 16 requests
per run, 64-token prompts, 32 new tokens, closed loop.

| Users at once | Tokens/s | TTFT p50 / p99 | TPOT p50 / p99 | ITL p99 | E2E p50 |
|---|---|---|---|---|---|
| 1 | 14.7 | 232 / 298 ms | 63 / 66 ms | 69 ms | 2.2 s |
| 4 | 31.0 | 707 / 729 ms | 111 / 125 ms | 179 ms | 4.2 s |
| 16 | 51.4 | 2,460 / 2,855 ms | 239 / 278 ms | 1,380 ms | 9.9 s |

How to read it:

1. **3.5× the capacity with 16 users** (14.7 → 51.4), close to the engine-only 3.7×. HTTP, JSON
   and the load generator sharing the same CPU cost a little.
2. **Each user's words arrive 3.8× slower** (TPOT 63 → 239 ms). The **throughput/latency
   trade-off**: everyone shares the same steps, and bigger steps take longer. Operators choose
   `max_num_seqs` and the token budget to hit a latency target at the best throughput.
3. **With 1 user, TPOT is Phase 2's 63 ms**: the batching machinery adds almost nothing when
   there's no one to batch with.
4. **TTFT at 16 users: median ~2.5 s.** 16 prompts × 64 = 1,024 prompt tokens can't fit one
   512-token step, so prefill takes at least two large steps. In practice it takes three, because
   users already admitted also spend budget on their decode tokens (step 2 has 8 decode tokens,
   leaving 504 for prompts, so the last prompt spills into step 3). The distribution is skewed:
   mean 1.9 s, but median 2.46 s and p90 2.66 s. A few early arrivals got their first token
   quickly, and most waited through two or more large prefill steps. (The step-by-step story is
   inferred from the scheduler rules and this distribution, not timed step by step.)
5. **ITL p99 of 1.4 s at 16 users is a stall.** Users whose first token came early then waited
   through the later large prefill steps before their next token.
   That's **prefill–decode interference**. A *smaller* token budget would shorten such stalls
   (more, smaller prefill chunks) at the cost of slower prompt processing. Production servers tune
   exactly this knob.

---

## 7.6 The engine-only benchmarks (`serving_bench.py`)

- `bench_batch_sizes`: the same 16 requests at each `max_num_seqs`, timed with `drain` (Chapter 6
  table).
- `bench_policies`: continuous vs static with mixed output lengths. Records per-request completion
  latency and, every step, reserved vs used cache slots.
- `_warmup` runs a tiny workload first so one-time costs don't land in the first measurement.
  (Without it, an earlier version inflated the batch-1 time and thus the speedup. A review caught
  it.)
- The token budget equals the server default (512), so engine and server numbers are comparable.

---

## Check yourself

1. Why can't the model step run directly in the event loop? Why does a thread help despite the GIL?
2. State the rule that makes AsyncEngine safe without locks. Who calls `engine.step()`?
3. Why is the event cleared *before* applying pending requests?
4. Trace what happens when a streaming client disconnects mid-answer. And a non-streaming one?
5. Why `asyncio.shield` around the step?
6. What does a streamed SSE response look like? Where are `finish_reason` and `usage`?
7. Why can't a mid-stream failure be a 500, and how is it reported?
8. Define TTFT, TPOT, ITL. Why report p99?
9. Compute p90 of `[0, 10, 20, 30]` with linear interpolation.
10. Closed vs open loop: what is coordinated omission?
11. Use Little's law to check the C = 4 row.
12. Explain TTFT 2.5 s and ITL p99 1.4 s at 16 users. What knob trades them?

### Answers

1. It blocks for 60–250 ms without awaiting, freezing all connections. PyTorch releases the GIL
   inside heavy ops, so the event loop runs while the worker computes.
2. Only the background loop task mutates the engine, and only between steps; handlers only queue
   work. The worker thread (via `to_thread`) runs `step()`, started by the loop.
3. So a request added after `_apply_pending` re-sets the event and the idle `wait()` returns
   immediately; nothing gets stranded.
4. Streaming: the server stops iterating the generator → `generate`'s `finally` queues an abort →
   applied before the next step → seat and reservation freed. Non-streaming: the poll sees the
   disconnect within 100 ms, cancels the collector (same `finally`), returns 499.
5. If the loop is cancelled (shutdown) mid-step, it waits for the worker thread to finish before
   cleanup, so nothing aborts requests while the engine is being mutated.
6. `data: {json}` lines per token, then `data: [DONE]`. The final JSON chunk has `finish_reason`
   and `usage`.
7. The 200 header is already sent. It's sent as `data: {"error": ...}` then `[DONE]`.
8. First-token wait; average gap after the first; each individual gap. p99 shows the worst
   experiences that averages hide.
9. rank = 3 × 0.9 = 2.7 → 20 + 0.7 × 10 = 27.
10. Closed loop keeps C in flight; a slow server slows the test, hiding queueing. Open loop sends
    at a fixed random rate regardless, revealing queue growth.
11. 4 ÷ 4.2 s ≈ 0.95 requests/s × 32 tokens ≈ 30.5 tokens/s vs 31.0 measured.
12. 1,024 prompt tokens with a 512-token budget (minus the decode tokens sharing it) need two to
    three big prefill steps. Most users wait through several of them for their first token, and
    early users' next token waits behind the later prefill steps. The per-step token budget
    (chunk size) trades prompt speed against decode stalls.
