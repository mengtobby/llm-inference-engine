# Chapter 4: Speed: memory vs compute

This chapter is the "why" behind Phases 2–7. With three numbers (parameters, bytes per number,
and the machine's two speeds) you can predict, on a whiteboard, how fast a model generates text
and why caching and batching help. Interviewers for inference roles ask for exactly this.

---

## 4.1 The two speeds of a machine

Measured on the development laptop (Intel Core Ultra 7 256V, 8 threads, PyTorch CPU, fp32):

| Resource | Measured | How |
|---|---|---|
| Compute | ~299 GFLOP/s | a large fp32 matrix multiply |
| Memory bandwidth | ~46 GB/s | a large memory copy |

Their ratio is the machine's **balance point** (also called the **ridge point**):
299 / 46 ≈ **6.5 FLOPs per byte**. Work that does fewer than 6.5 operations per byte it reads
waits on memory. Work that does more waits on arithmetic.

---

## 4.2 Arithmetic intensity

**Arithmetic intensity** = FLOPs performed ÷ bytes moved from memory.

For a forward pass over T tokens, the dominant cost is multiplying the token rows by each weight
matrix:

- FLOPs ≈ 2 × parameters × T (2 per weight per token, Chapter 1)
- Bytes ≈ parameters × 4 (each fp32 weight read once per pass, *shared by all T tokens*)
- Intensity ≈ 2T / 4 = **T / 2** FLOPs per byte

Set T/2 = 6.5 → **T ≈ 13**. Prediction: below ~13 tokens per pass, the pass is memory-bound
and adding tokens is almost free. Above it, compute-bound, and time grows in proportion to T.

### The roofline picture

```
achievable
GFLOP/s
  299 ┤                     ┌───────────────────────  compute roof (flat)
      │                   ╱
      │                 ╱   memory roof: speed = 46 GB/s × intensity
      │               ╱
      │             ╱
      │           ╱
      │         ╱
      └───────┴─────────────────────────────────▶ arithmetic intensity (FLOPs/byte)
         decode    ≈6.5  (ridge)
        (T=1: 0.5)
```

Decode with one token sits far left on the sloped part: speed limited by memory.

---

## 4.3 Floors: the fastest a pass could possibly be

For one token:

- **Memory floor** = bytes ÷ bandwidth = 494M × 4 B ÷ 46 GB/s ≈ **43 ms**
- **Compute floor** = FLOPs ÷ compute = ~1 GFLOP ÷ 299 GFLOP/s ≈ **3.3 ms**
- Measured: **62 ms**. Near the memory floor and ~19× the compute floor: **memory-bound**.
  (The memory floor alone is already 13× the compute floor.)

For 512 tokens: compute floor 512 × 3.3 ms ≈ 1.7 s. Measured 2.9 s, about 58% of peak matmul speed.
Compute-bound, as predicted.

### The measurements that confirm it (Phase 1)

| Tokens in one pass | Time | Time per token |
|---|---|---|
| 1 | 62 ms | 62 ms |
| 4 | 85 ms | 21 ms |
| 16 | 108 ms | 6.8 ms |
| 64 | 481 ms | 7.5 ms |
| 512 | 2,914 ms | 5.7 ms |

16× the tokens cost only 1.7× the time. Per-token cost flattens between 4 and 16 tokens, right where
the model predicts ~13. (The Phase 2 benchmark re-measured these a day later: 72 / 102 / 159 / 397 /
2,462 ms. Laptop timings vary ±15% with power and heat; the shape is the same.)

---

## 4.4 What this predicts for each phase

| Observation | Consequence | Phase |
|---|---|---|
| Without a cache, token *n* reruns all *n* tokens | Each new token gets slower as text grows; total work grows with length² | Phase 2 adds a KV cache: each new token is a 1-token pass, flat ~62 ms |
| A 1-token pass is memory-bound: 62 ms buys 1 token | Most of the machine idles during decode | Phase 3 batches users: one weight read, many tokens |
| A 16-token pass costs ~108 ms | 16 users' tokens for less than 2× the price of one | Phase 3's measured 3.7× at batch 16 |
| Prefill (a whole prompt) is compute-bound | First-token time scales with prompt length | Phase 6 (prefix caching) skips repeated prompt work |

**Generating text one token at a time is memory-bound.** That sentence is the most important idea
in LLM inference.

---

## 4.5 The KV cache's share of memory traffic

During decode, a token also reads its request's cached keys and values (Chapter 5): 24,576 bytes
per past token in fp32. At 80 tokens of history that is 2 MB, nothing next to 2 GB of weights. But
it grows with context length *and* with the number of requests:

- one request at 32,768 tokens: 32,768 × 24,576 B ≈ **805 MB** of cache to read per step;
- 16 requests at 4,000 tokens: ~1.6 GB per step, comparable to the weights.

At long contexts and large batches, reading the KV cache becomes the bottleneck. That is why GQA
(7× smaller cache), paged caches (Phase 4) and fused attention kernels (Phase 5) matter.

---

## 4.6 What changes on a GPU (prediction, not yet measured)

An NVIDIA L4 (the planned rental, D-001) has roughly **300 GB/s** of bandwidth and roughly **120
TFLOP/s** of bf16 tensor-core compute (vendor figures). Its ridge point is ~400 FLOPs per byte.

In bf16, each weight is 2 bytes, so intensity per token is 2T/2 = T. Decode stays memory-bound
up to **hundreds** of tokens per pass. So on a GPU:

- a batch of 16 should cost almost the same as a batch of 1, and batching should gain far more than
  the CPU's 3.7×;
- the memory floor for one token is ~1 GB ÷ 300 GB/s ≈ 3.3 ms.

This is why Phase 3's absolute numbers are CPU-specific but their *shape* (batching helps because
decode is memory-bound) carries over. It is also why the per-request Python overhead found in
Phase 3 (Chapter 6) will matter even more on a GPU, where the math gets so fast that overhead
dominates.

---

## 4.7 How benchmarks are run fairly (D-016)

- **Warm-up runs are discarded.** The first run pays one-time costs (memory allocation, library
  initialisation) that would distort the result.
- **Median of repeats**, not mean: robust to an occasional slow run.
- **Fixed thread count** (`torch.set_num_threads(8)`): thread count changes CPU speed.
- **Identical work**: greedy decoding with no early stop (`ignore_eos` in Phase 3) so every
  configuration generates exactly the same number of tokens. The no-cache baseline also computes
  logits only for the last position, so the comparison isolates caching.
- **Machine info recorded** with every result (CPU, threads, PyTorch version).
- Benchmarks are **not** part of the test suite (slow and noisy). The timing helpers are tested;
  thin scripts in `benchmarks/` run them and save JSON and Markdown in `benchmarks/results/`.

---

## Check yourself

1. Define arithmetic intensity. What is it for a T-token fp32 forward pass, and why?
2. Compute the laptop's ridge point and the predicted crossover T.
3. Compute the memory and compute floors for one token. Which matches the 62 ms measurement?
4. Why do 16 tokens cost only ~1.7× one token?
5. Why is decode memory-bound but prefill compute-bound?
6. When does KV-cache reading rival weight reading?
7. Why should batching gain more on a GPU than on this CPU?
8. Name four rules that make the benchmarks fair.

### Answers

1. FLOPs ÷ bytes moved. ≈ 2T·P FLOPs ÷ 4P bytes = T/2, because each weight is read once and used by
   all T tokens.
2. 299 / 46 ≈ 6.5 FLOPs/byte; T/2 = 6.5 → T ≈ 13.
3. Memory 2 GB / 46 GB/s ≈ 43 ms; compute 1 GFLOP / 299 ≈ 3.3 ms. The memory floor is close to 62 ms.
4. The weight read (the dominant cost) is shared; only the cheap arithmetic grows.
5. Decode has 1 token per pass (intensity 0.5); prefill has many (intensity ≫ 6.5).
6. Long contexts × many requests: e.g. 16 requests × 4,000 tokens ≈ 1.6 GB per step in fp32.
7. The GPU's ridge point is ~400 FLOPs/byte, so decode stays memory-bound up to hundreds of tokens:
   extra batch members are nearly free.
8. Discard warm-up; median of repeats; fixed threads; identical work (greedy, no early stop);
   record machine info.
