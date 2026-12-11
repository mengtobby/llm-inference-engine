# Start here

This repo has a lot of documents. You don't need most of them. This page tells you **what to
read, in what order, and what to skip**, and it starts with the whole project told simply.

---

## The whole project in one page

**What is a language model?** A big function. You give it some text and it scores every possible
next word-piece (a *token*). To write an answer, you ask it again and again: pick the best
piece, add it to the text, ask again.

**What did we build?** The program that does that asking *efficiently, for many people at once*.
The famous one is called vLLM, so ours is called **minivllm**. It runs a real model (Qwen2.5,
0.5 billion numbers) and was built in 7 steps, like floors of a building:

| Floor | In one sentence | Restaurant version |
|---|---|---|
| 1. Forward pass | Run the model by hand, and prove it gives the same answers as the official library. | A cook who can make the dish exactly like the original recipe. |
| 2. KV cache | Remember the work already done, so each new word costs the same small amount. | The cook keeps notes instead of restarting the dish for every bite. |
| 3. Batching + server | Serve many people in one pass of the model, through a real web server. | One trip to the fridge feeds the whole table, and a host seats newcomers every round. |
| 4. Paged memory | Hand out memory in small pages as needed, instead of reserving the worst case. | Diners take notebook pages as they need them, not a whole stack each up front. |
| 5. Faster attention | Do one part of the work for everyone together instead of one person at a time. | Fetch everyone's pages in one trip instead of sixteen. |
| 6. Prefix caching | If many requests start with the same text, compute it once and share it. | Everyone ordering the set menu shares the same prepared starter. |
| 7. Comparison | Check the whole thing against the standard library on real questions. | A blind taste test against the famous restaurant. |

**What did it prove?**

- **Same answers.** On 24 real questions, our engine and the standard library wrote exactly the
  same 3,700 tokens.
- **Same speed for one person** (1.02×): both are limited by reading the model's 2 GB of numbers
  for every token.
- **Much faster for many people**: 4.56× more tokens per second than serving one at a time, and
  the average person waits 31 s instead of 56 s compared with the library's own batching.
- Each floor has its own measured win: memory use 50% → 95%, attention 1.9× faster, wait for the
  first word 18.4 s → 4.5 s with a shared prompt.

**What's not done?** Everything ran on a laptop with no graphics card (GPU). A GPU version of the
attention code is written and proven *correct*, but its *speed* needs a rented GPU, and so does a
comparison with vLLM itself. The steps are written down in [docs/gpu.md](docs/gpu.md).

**How was it built?** All code was written by AI. Every design choice was written up with its
options and trade-offs ([DECISIONS.md](DECISIONS.md)). Choices 1–18 were approved one by one;
19–49 were delegated and are waiting for your review.

---

## Pick how deep you want to go

| You have | Read | You'll be able to |
|---|---|---|
| **15 minutes** | this page, then [docs/report.md](docs/report.md) | describe the project and its results to anyone |
| **2 hours** | the 15-minute path, then [docs/overview.md](docs/overview.md), then the pitches and cheat sheet in [Chapter 13](docs/lesson/13-interview-prep.md) (sections 13.1–13.3) | hold a solid conversation about it in an interview |
| **The full course (~15 hours, 4 sittings)** | the reading path below, chapters 1 → 13 | explain any part, from first principles, in any interview |

---

## The reading path (everything you need, in order)

Read the **chapter**. Open the **code** next to it if you want to see the real thing (optional,
but it makes it stick). Do the "Check yourself" questions at the end of each chapter before
moving on.

### Sitting 1: how a model works (about 4 hours)

| # | Read | Time | Open alongside (optional) |
|---|---|---|---|
| 1 | [Chapter 1: Foundations](docs/lesson/01-foundations.md) | 45 min | – |
| 2 | [Chapter 2: The forward pass](docs/lesson/02-forward-pass.md) | 90 min | [layers.py](src/minivllm/layers.py) (the math), [model.py](src/minivllm/model.py) (the 24 layers), [config.py](src/minivllm/config.py), [weights.py](src/minivllm/weights.py), [tokenizer.py](src/minivllm/tokenizer.py) |
| 3 | [Chapter 3: Proving it is correct](docs/lesson/03-proving-correctness.md) | 45 min | [tests/hf_oracle.py](tests/hf_oracle.py), [tests/test_qwen_parity.py](tests/test_qwen_parity.py), [tests/tiny_model.py](tests/tiny_model.py) |
| 4 | [Chapter 4: Speed: memory vs compute](docs/lesson/04-speed-and-hardware.md) | 45 min | – (this one is a whiteboard chapter) |

### Sitting 2: one person, then many (about 4 hours)

| # | Read | Time | Open alongside (optional) |
|---|---|---|---|
| 5 | [Chapter 5: KV cache and sampling](docs/lesson/05-kv-cache-and-sampling.md) | 75 min | [kv_cache.py](src/minivllm/kv_cache.py), [sampling.py](src/minivllm/sampling.py), [generation.py](src/minivllm/generation.py) |
| 6 | [Chapter 6: Batching, scheduler, engine](docs/lesson/06-batching-scheduler-engine.md) | 90 min | [batch_model.py](src/minivllm/batch_model.py), [scheduler.py](src/minivllm/scheduler.py), [engine.py](src/minivllm/engine.py) |
| 7 | [Chapter 7: The server and measuring it](docs/lesson/07-server-and-measurement.md) | 75 min | [server.py](src/minivllm/server.py), [loadgen.py](src/minivllm/loadgen.py) |

### Sitting 3: memory and speed tricks (about 4 hours)

| # | Read | Time | Open alongside (optional) |
|---|---|---|---|
| 8 | [Chapter 8: The paged KV cache](docs/lesson/08-paged-kv-cache.md) | 90 min | [block_manager.py](src/minivllm/block_manager.py), [paged_cache.py](src/minivllm/paged_cache.py), [paged_model.py](src/minivllm/paged_model.py) |
| 9 | [Chapter 9: A paged-attention kernel](docs/lesson/09-paged-attention-kernel.md) | 90 min | [decode_attention.py](src/minivllm/decode_attention.py), [kernels/paged_attention.py](src/minivllm/kernels/paged_attention.py) |
| 10 | [Chapter 10: Prefix caching](docs/lesson/10-prefix-caching.md) | 75 min | [prefix_cache.py](src/minivllm/prefix_cache.py) |

### Sitting 4: results and interviews (about 3 hours)

| # | Read | Time | Open alongside (optional) |
|---|---|---|---|
| 11 | [Chapter 11: Against the standard library](docs/lesson/11-comparison-and-results.md) | 45 min | [compare_bench.py](src/minivllm/compare_bench.py), [benchmarks/hf_baseline.py](benchmarks/hf_baseline.py) |
| 12 | [Chapter 12: Rebuild it yourself](docs/lesson/12-rebuild-it-yourself.md) | 40 min | – |
| 13 | [Chapter 13: Interview preparation](docs/lesson/13-interview-prep.md) | 90 min | – (practise the pitches out loud) |

**Keep open the whole time:** [the glossary](docs/lesson/glossary.md). Every term used anywhere
is defined there in plain words.

**Done when** you can, without notes: tell the one-page story above, draw the diagram in
[docs/overview.md](docs/overview.md), and answer each chapter's "Check yourself" questions out
loud.

---

## What you can skip

These repeat the chapters or are for looking things up. Open them only when you need them.

| File | What it is | When to open it |
|---|---|---|
| [docs/phase1.md](docs/phase1.md) … [docs/phase7.md](docs/phase7.md) | one report per floor: a shorter version of its chapter, with full measurement tables | if someone asks for "the Phase N write-up", or you want every number in one place |
| [DECISIONS.md](DECISIONS.md) | all 49 design decisions: options, trade-offs, reasons | when reviewing the delegated decisions (D-019 to D-049), or when asked "why did you choose X?" |
| [benchmarks/results/](benchmarks/results/) | raw numbers from every measurement (`phase2.md` … `phase7.md`, plus `.json`) | to check a number |
| [benchmarks/results/plots/](benchmarks/results/plots/) | the four charts (also shown in [README.md](README.md) and the report) | to look at the results |
| [docs/gpu.md](docs/gpu.md) | step-by-step instructions for the GPU and vLLM measurements | only when you rent a GPU |
| [benchmarks/README.md](benchmarks/README.md) | how each benchmark script works | only to rerun a measurement |
| the course index, [docs/lesson/README.md](docs/lesson/README.md) | the chapter list with a summary of each phase | optional; this page replaces it as the entry point |
| the other code files | command-line demo, helpers, benchmark plumbing (listed below) | only if curious |

---

## Every code file, in one table

The engine is 27 files in [src/minivllm/](src/minivllm/), about 4,300 lines. Here they are in
the order they were built. **Bold** = core, worth opening; the rest are helpers.

| Floor | File | What it does |
|---|---|---|
| 1 | **[layers.py](src/minivllm/layers.py)** | the math pieces: RMSNorm, RoPE, attention, SwiGLU |
| 1 | **[model.py](src/minivllm/model.py)** | the 24 layers glued together (with and without a cache) |
| 1 | [config.py](src/minivllm/config.py), [weights.py](src/minivllm/weights.py), [tokenizer.py](src/minivllm/tokenizer.py), [hub.py](src/minivllm/hub.py) | read the model's settings, load its numbers, text ↔ tokens, find the files |
| 2 | **[kv_cache.py](src/minivllm/kv_cache.py)** | one person's notes (keys and values) |
| 2 | **[sampling.py](src/minivllm/sampling.py)** | choosing the next token: temperature, top-k, top-p |
| 2 | **[generation.py](src/minivllm/generation.py)** | write a whole answer for one person |
| 2 | [generate.py](src/minivllm/generate.py), [benchmark.py](src/minivllm/benchmark.py) | command-line demo; timing helpers |
| 3 | [batch_model.py](src/minivllm/batch_model.py) | many people in one pass (kept as a reference for tests) |
| 3 | **[scheduler.py](src/minivllm/scheduler.py)** | who runs each round, how much, which memory pages, sharing, preemption |
| 3 | **[engine.py](src/minivllm/engine.py)** | the main loop: schedule → run the model → pick tokens → repeat |
| 3 | **[server.py](src/minivllm/server.py)** | the web server (OpenAI-style, streaming) |
| 3 | [loadgen.py](src/minivllm/loadgen.py), [serving_bench.py](src/minivllm/serving_bench.py) | fake users that measure the server; batching benchmarks |
| 4 | **[block_manager.py](src/minivllm/block_manager.py)** | hands out page numbers |
| 4 | **[paged_cache.py](src/minivllm/paged_cache.py)** | the shared memory pool and the "where is token p" formula |
| 4 | **[paged_model.py](src/minivllm/paged_model.py)** | one pass of the model for everyone, over the shared pool |
| 4 | [paging_bench.py](src/minivllm/paging_bench.py) | memory benchmarks |
| 5 | **[decode_attention.py](src/minivllm/decode_attention.py)** | attention for everyone at once (the default) |
| 5 | **[kernels/paged_attention.py](src/minivllm/kernels/paged_attention.py)** | the GPU kernel (Triton) |
| 5 | [decode_bench.py](src/minivllm/decode_bench.py) | attention benchmarks and profile |
| 6 | **[prefix_cache.py](src/minivllm/prefix_cache.py)** | fingerprints for shared text, and pages shared by several people |
| 6 | [prefix_bench.py](src/minivllm/prefix_bench.py) | caching benchmarks |
| 7 | [compare_bench.py](src/minivllm/compare_bench.py) | our side of the comparison with the standard library |

Tests live in [tests/](tests/), mostly one file per code file (`test_<name>.py`). The `test_qwen_*`
files check the real model. Benchmark scripts are in [benchmarks/](benchmarks/) (`run_phase2.py`
… `run_phase7.py`).
