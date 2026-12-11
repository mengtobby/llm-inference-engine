# Phase 7: the comparison with Hugging Face, explained

What Phase 7 measured, how the comparison was made fair, what it shows, what it does *not*
show, and what is still pending. Part 1 is plain language. The full teaching version is
[Chapter 11 of the course](lesson/11-comparison-and-results.md). The whole project in one document
is [report.md](report.md).

Decisions D-047 to D-049 in [DECISIONS.md](../DECISIONS.md). Phase 7 was delegated: every
decision is marked "decided (delegated), pending review".

---

## Part 1: The short version

**The question.** Phases 1–6 each compared minivllm with *itself* (each phase against the one
before). Phase 7 asks the outside question: how does it compare with the way most people
actually run a model? That's Hugging Face **`transformers`**, the standard library.

**What can't run here.** The roadmap also named vLLM. vLLM runs on Linux and targets NVIDIA
GPUs; this machine is a Windows laptop with neither. Renting a GPU needs your account and money,
so it is never done automatically. The exact procedure is written down in [gpu.md](gpu.md), and
the vLLM result is **pending**.

**The four systems**, all on the same 24 chat questions, the same weights, fp32, greedy, up to 256
new tokens, the same laptop and thread count:

| System | What it is |
|---|---|
| HF one at a time | `model.generate()` for each request in turn |
| minivllm one at a time | Phase 2's `generate()`: our forward pass and KV cache |
| HF static batch | one `generate()` call over all 24 requests, padded on the left |
| minivllm engine | Phases 3–5: continuous batching, paged cache, batched attention, up to 16 running |

**The result** (mean of two passes):

| System | Wall time | Tokens/s | vs HF one at a time | Mean finish | p90 finish |
|---|---|---|---|---|---|
| HF one at a time | 244 s | 15.1 | 1.00× | 84 s | 206 s |
| minivllm one at a time | 239 s | 15.5 | 1.02× | 84 s | 202 s |
| HF static batch | 55.6 s | 66.5 | 4.40× | 56 s | 56 s |
| **minivllm engine** | **53.6 s** | **69.0** | **4.56×** | **31 s** | **50 s** |

**All four produced exactly the same 3,700 tokens**: 24 of 24 answers identical, token for token.

Three takeaways, in order of importance:

1. **Correct at the outside boundary.** The whole engine (paged pool, continuous batching, chunked
   prefill, batched attention) reproduces the standard library's greedy answers exactly.
2. **One at a time, we match the library** (a tie, 1.02×). Both are limited by reading 2 GB of
   weights for every token.
3. **Batching is the big lever (4.4–4.6×), and scheduling decides who waits.** The engine and
   HF's static batch have similar throughput, but in a static batch everyone finishes when the
   longest answer does (56 s), while continuous batching lets short answers leave early (mean
   31 s).

---

## Part 2: What makes the comparison fair

- **Same inputs**: the same downloaded weights, fp32 everywhere, the same chat template and 24
  questions, the same 8 CPU threads.
- **Same decoding**: greedy; stop at either of Qwen's end tokens or 256 tokens; every system's
  output is cut right after its first stop token before comparing.
- **Same clock**: everyone "arrives" at time 0; a request's finish time is when its whole answer
  exists. Loading the model, building the engine (with its cache pool) and building the padded
  batch happen before the clock starts (a review fix: the first version started the clock before
  building the engine). Work inside each `generate()` call, including each request's own cache
  for HF and for minivllm one at a time, is timed for both.
- **Drift control**: every system warmed up first; two passes, the second in reverse order,
  averaged. The summary refuses to average if the two passes produced different outputs.
- **The trap: library defaults.** Qwen's `generation_config.json` turns on **sampling**
  (temperature 0.7, top-p 0.8, top-k 20) and a **repetition penalty** of 1.1, and HF's
  `generate()` uses them unless told otherwise. So a plain `model.generate(ids)` does different
  work and writes different text. The baseline overrides every one of them, and a test builds a
  tiny model whose config turns them *on* and checks HF still matches minivllm token for token.
- **Static batching needs left padding.** Generation continues from the last position of each row,
  so short prompts are padded on the left with an attention mask over the padding.

---

## Part 3: What was built

| File | What it does | Decision |
|---|---|---|
| `src/minivllm/compare_bench.py` | The minivllm side (one at a time; the engine, built before the clock starts), workload validation shared by all systems, stop-token truncation, per-request agreement (first differing position), and the summary across passes | D-047 |
| `benchmarks/hf_baseline.py` | The two Hugging Face systems (`transformers` stays out of `src/`, D-003): fp32 loading, greedy overrides, one-at-a-time and left-padded static batch | D-047 |
| `benchmarks/run_phase7.py` | Runs the four systems in alternating order over two passes; writes JSON and Markdown | D-047 |
| `benchmarks/make_plots.py` | Redraws four charts (Phases 4–7, light and dark) from the saved JSON, so plots never need a re-run | D-048 |
| `minivllm.loadgen --model` | Sends a model name, so the same load generator can drive vLLM's server | D-047 |
| [gpu.md](gpu.md) | The GPU and vLLM procedure, step by step | D-047 |

---

## Part 4: Reading the results without overclaiming

Say these caveats yourself:

- **The batch sizes differ.** HF's static batch ran all 24 at once; the engine caps at 16 running
  (its default). On this CPU a bigger batch helps throughput, so the throughput comparison
  slightly favors HF. The finish-time comparison is about the scheduling idea.
- **HF uses a fused attention function** (PyTorch's `scaled_dot_product_attention`) and has years
  of engineering. The claim is *matching* it one at a time, not beating it.
- **This is static batching's best case.** Everyone arrived together. With requests arriving over
  time (a real server), `generate()` can't add a request to a running batch, which is exactly what
  continuous batching is for.
- **One machine, CPU, fp32, one model, two passes.** A GPU changes the ratios (Chapter 4 of the
  course explains why).

---

## Part 5: What the GPU run would add (pending)

Following [gpu.md](gpu.md) on a rented Linux GPU machine:

- the benchmarks of Phases 3–7 rerun with `--device cuda` (including the first real timing of the
  Triton kernel);
- minivllm's server and `vllm serve` run the same model in fp32 and are driven by the same load
  generator at the same request rates (1, 4 and 16 requests per second), recording time to first
  token, time per output token and throughput.

Expected: vLLM wins clearly (CUDA graphs, fused kernels, years of tuning). The useful part is
*where*: time to first token under load measures scheduling; time per output token measures
kernels.

---

## Part 6: How we know the comparison code is correct

- Agreement detection, stop truncation, workload validation and the pass summary are unit tested
  (including mismatched passes, which must raise).
- The HF baseline is tested on a tiny model whose generation config turns sampling and a
  repetition penalty on, checking both HF systems still equal minivllm token for token.
- **Review.** The Codex build escalated (its coverage run was starved by concurrent model tests),
  so the work was finished and verified by hand, then reviewed blind: approved with eight
  findings, all fixed (engine setup excluded from timing, one shared workload check, a pass
  consistency error, an explicit error for missing finish times, the HF-defaults test, a named
  reference constant, `dtype=` for current `transformers`, comment wording).

---

## Part 7: Running it

```bash
uv sync --group bench                                  # adds matplotlib for the plots
uv run python benchmarks/run_phase7.py --threads 8     # four systems, two passes (~20 min here)
uv run python benchmarks/make_plots.py                 # redraw every chart from saved results
```

---

## Part 8: Likely interview questions

See [Chapter 13, "Comparing with Hugging Face"](lesson/13-interview-prep.md). The five most likely:

1. **How did you make it fair?** Same weights, precision, prompts, threads, greedy, stops; setup
   excluded; warm-ups; two passes in alternating order.
2. **What was the trap?** Qwen's generation config turns sampling and a repetition penalty on by
   default; the baseline overrides them and a test proves it.
3. **Why only a tie one at a time?** Both are bound by reading the weights for every token.
4. **Why does the engine finish requests sooner at similar throughput?** Short answers leave the
   batch early; a static batch waits for its longest answer.
5. **Why no vLLM numbers?** It needs Linux and a GPU; the procedure is written down and the
   result is pending.
