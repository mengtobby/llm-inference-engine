# Chapter 11: Against the standard library, and the whole project in numbers (Phase 7)

Phases 1–6 each compared minivllm with *itself* (the previous phase). Phase 7 asks the outside
question: **how does it compare with the way most people actually run a model?** That's
Hugging Face `transformers`, the standard library. This chapter covers what makes a comparison
fair (most of the work), the four systems, the results, how to read them without overclaiming,
what a GPU and vLLM would add, and then the whole project in one table.

Decisions: D-047 to D-049 in [DECISIONS.md](../../DECISIONS.md), delegated like Phases 3–6.

---

## 11.1 What can and can't run here (D-047)

The roadmap said "benchmarks vs HF/vLLM". vLLM runs on Linux and targets GPUs; this machine is
a Windows laptop with no GPU (and no Linux layer). Renting a GPU needs the user's account and
money (D-019). So:

- **Hugging Face**: compared here, in the same process, on the same workload.
- **vLLM**: an exact procedure is written down ([docs/gpu.md](../gpu.md)): rent a GPU, start
  `vllm serve` and `minivllm.server` with the same model, drive both with the same load generator
  (`minivllm.loadgen --model ...`). The result is pending.

An honest, reproducible comparison beats an impressive-sounding one that can't be run.

---

## 11.2 What a fair comparison needs

The same:

- **model and weights** (the same downloaded files), **precision** (fp32 for both), **device and
  thread count** (CPU, 8 threads);
- **prompts** (the 24 chat questions of Phases 4–5, through the same chat template);
- **decoding**: greedy (always the top-scoring token), up to 256 new tokens, stopping at either
  of Qwen's end tokens;
- **what counts as the answer**: every system's output is cut right after its first stop token;
- **what is timed**: everyone "arrives" at time 0; a request's *finish time* is when its whole
  answer exists. Loading the model, building the engine (with its cache pool) and building the
  padded batch happen before the clock starts; work inside each `generate()` call (including each
  request's own cache, for both HF and minivllm one at a time) is timed;
- **conditions**: each system warmed up first; two passes, the second in reverse order, averaged
  (a laptop drifts: Chapter 8.10).

### The trap that would have broken it: library defaults

Hugging Face's `generate()` reads defaults from the model's `generation_config.json`. Qwen's says:

```json
"do_sample": true, "temperature": 0.7, "top_p": 0.8, "top_k": 20, "repetition_penalty": 1.1
```

So a plain `model.generate(ids)` **samples randomly with a repetition penalty**: different work,
different text. The baseline overrides every one of them (`do_sample=False`, `temperature/top_p/
top_k=None`, `repetition_penalty=1.0`), and a test builds a tiny model whose config *turns them
on* and checks that HF still matches minivllm token for token. The reviewer independently checked
that with these settings HF builds no logit-processing steps at all and equals a plain argmax
loop.

### Static batching needs left padding

To batch prompts of different lengths, the short ones are padded. Decoder-only generation
continues from the **last** position of each row, so padding goes on the **left**, with an
attention mask of 0 over it (and positions computed from the mask). Padding on the right would
make short prompts "continue" from padding.

---

## 11.3 The four systems

| System | What it is | How requests are served |
|---|---|---|
| **HF one at a time** | `model.generate()` per request | sequentially; request *k* waits for the *k−1* before it |
| **minivllm one at a time** | Phase 2 `generate()` (our forward pass + KV cache) | the same, with our code |
| **HF static batch** | one `generate()` call over all 24, left-padded | everyone together; nobody finishes until the longest answer does |
| **minivllm engine** | Phases 3–5: continuous batching, paged cache, batched decode attention, at most 16 running | requests join and leave every step |

(Prefix caching is off: these prompts only share the template's short system line.)

---

## 11.4 Results (laptop CPU, fp32, 8 threads; mean of two passes)

Data: [benchmarks/results/phase7.md](../../benchmarks/results/phase7.md).

| System | Wall time | Tokens/s | vs HF one at a time | Mean finish | p90 finish |
|---|---|---|---|---|---|
| HF one at a time | 244 s | 15.1 | 1.00× | 84 s | 206 s |
| minivllm one at a time | 239 s | 15.5 | 1.02× | 84 s | 202 s |
| HF static batch | 55.6 s | 66.5 | 4.40× | 56 s | 56 s |
| **minivllm engine** | **53.6 s** | **69.0** | **4.56×** | **31 s** | **50 s** |

**Agreement: all four systems produced exactly the same 3,700 tokens.** 24 of 24 answers
identical, token for token, in every system.

![Four ways to serve the same requests](../../benchmarks/results/plots/phase7_systems.png)

---

## 11.5 Reading the results (and not overclaiming)

**1. Correctness at the outside boundary.** Every earlier phase was checked against the one
before, ending at Hugging Face in Phase 1 on short tests. Here the *whole engine* (paged pool,
continuous batching, chunked prefill, batched attention) reproduces HF's greedy output on 3,700
tokens of real answers. That is the strongest single correctness claim in the project.

**2. One at a time, we match the library (1.02×).** A hand-written forward pass with a KV cache
runs as fast as `transformers` for a single request. Both are bound by the same thing: reading
2 GB of weights per token (Chapter 4). There's no magic left to find in single-request code.

**3. Batching is the big lever (4.4–4.6×)**, for both libraries. The one weight read per step
serves many requests. This is Phase 3's lesson, now against an outside baseline.

**4. The engine vs a static batch: same throughput, very different waiting.** Tokens per second
are close (69.0 vs 66.5). But in a static batch every request finishes when the *longest* answer
finishes (56 s for all), while continuous batching lets short answers leave as soon as they're
done: **mean finish 31 s vs 56 s**. That's the scheduler's contribution, and it's what users feel.

**Fairness caveats to say yourself:**

- HF's batch ran **all 24 at once**; the engine is capped at **16 running** (its default). On
  this CPU a bigger batch per step helps throughput, so the throughput comparison slightly favors
  HF; the latency comparison is about the scheduling idea, not the cap.
- HF's attention uses PyTorch's fused `scaled_dot_product_attention`; ours is plain PyTorch
  operations. HF also has years of engineering. Matching it one at a time is the claim, not
  beating it.
- A static batch only works if all requests arrive together. With requests arriving over time
  (a real server), `generate()` has no way to add a request to a running batch; that's exactly
  what continuous batching is for, and why this comparison is the *best case* for static batching.
- One machine, CPU only, one model, fp32, two passes. The GPU picture can differ (Chapter 4).

---

## 11.6 What the GPU run would add (pending)

[docs/gpu.md](../gpu.md) is the procedure. On a GPU:

- the Triton kernel gets its first real timing (`run_phase5.py --device cuda`);
- the benchmarks of Phases 3–7 rerun where decode is bandwidth-bound and kernel launches matter;
- minivllm's server and vLLM's are driven by the same load generator at the same request rates,
  recording time to first token, time per output token and throughput. vLLM is expected to win
  clearly (CUDA graphs, fused kernels, years of tuning; both run in fp32 for a fair test); the useful result is *by how much*
  and *where*: time to first token under load measures scheduling; time per output token measures
  kernels.

---

## 11.7 The whole project in numbers (laptop CPU, fp32)

| Phase | What it added | Headline result | Proven against |
|---|---|---|---|
| 1 | Hand-written Qwen2.5 forward pass | Same top token at every position as HF; scores within 0.00015 | Hugging Face |
| 2 | KV cache, sampling | Flat ~62 ms per token at any length; 14.9× faster whole requests at 512-token prompts | Phase 1 |
| 3 | Continuous batching, scheduler, engine, HTTP server | 3.7× tokens/s at batch 16; 3.5× through the server at 16 users | Phase 2 |
| 4 | Paged KV cache, preemption | Same memory: 50% → 95% of held cache used; 4.7 → 8.2 requests per step | Phases 2–3 |
| 5 | Batched decode attention; Triton paged kernel | 1.9× faster batch-16 decode step; 1.41× end to end; 6× fewer operator calls | Phase 4 (and the kernel in Triton's interpreter) |
| 6 | Prefix caching | Shared 320-token system prompt: −86% prompt compute, 4.1× faster time to first token | Phase 2 |
| 7 | Comparison with HF | Identical 3,700 tokens; = HF one at a time; 4.56× HF's speed; mean finish 31 s vs 56 s for HF's static batch | Hugging Face |

Correctness is a chain: every phase matches the one before, and the whole engine matches Hugging
Face end to end.

---

## 11.8 Check yourself

1. Name five things that must be the same for a fair HF-vs-minivllm comparison.
2. What would `model.generate(ids)` with no options have done with Qwen's config, and how was that
   ruled out (twice)?
3. Why left padding, and what does the attention mask do?
4. minivllm and HF are equally fast one at a time. Why is that expected?
5. The engine and HF's static batch have similar throughput. Why does the engine still win, and
   by how much?
6. Give three ways this comparison favors HF.
7. Why isn't vLLM in the table, and what exactly would you run to add it?

### Answers

1. Model files, precision, device/threads, prompts and template, greedy decoding with the same
   token limit and stop tokens, output truncation, timing start and what's excluded, warm-up, run
   order (alternated). Any five.
2. Sampled (temperature 0.7, top-p 0.8, top-k 20) with a 1.1 repetition penalty. Ruled out by
   overriding every option, by a test whose tiny model's config enables them all, and by the
   reviewer checking HF builds no logit processors and equals an argmax loop.
3. Generation continues from each row's last position, so real tokens must end every row; the
   mask (0 on padding) stops attention to padding and positions are computed from it.
4. One request is bound by reading 2 GB of weights per token; both do one weight read per token
   with a KV cache, so the hardware sets the speed.
5. Static batching makes everyone wait for the longest answer; continuous batching releases each
   answer when it's done. Mean finish 31 s vs 56 s (p90 50 vs 56 s).
6. HF's batch runs 24 rows per step vs our 16-seat cap; HF uses fused SDPA attention; and all
   requests arriving together is the best case for static batching (with arrivals spread over
   time, `generate()` can't add requests to a running batch at all).
7. vLLM needs Linux and, realistically, a GPU; this laptop has neither. Rent a GPU, run `vllm
   serve Qwen/Qwen2.5-0.5B-Instruct --dtype float32` and `minivllm.server --device cuda`, and
   drive each with `minivllm.loadgen --model Qwen/Qwen2.5-0.5B-Instruct --rate 1/4/16`
   ([docs/gpu.md](../gpu.md)).
