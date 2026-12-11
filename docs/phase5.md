# Phase 5: a paged-attention kernel, explained

What Phase 5 built, why, how we know it is correct, what it bought us (measured), and what it
cannot do yet. Part 1 is plain language. The full teaching version (how a GPU runs code, Triton
from zero, the online softmax worked by hand, the kernel line by line) is
[Chapter 9 of the course](lesson/09-paged-attention-kernel.md). For how Phase 5 connects to the
other phases, read [overview.md](overview.md).

Decisions D-034 to D-039 in [DECISIONS.md](../DECISIONS.md). Phase 5 was delegated, like Phases
3 and 4: every decision is marked "decided (delegated), pending review".

---

## Part 1: The short version

**The problem.** Phase 3 measured one batch-16 decode step: about half its time was the
**per-request attention loop**. For each of the 16 requests, in each of the 24 layers, the engine
made a separate attention call. Phase 4's paged cache added a copy (the *gather*) in front of
each of those calls. Hundreds of small operations per step, each with its own overhead.

**The fix, in two forms.**

- **For GPUs: a Triton kernel.** A *kernel* is a small program a GPU runs thousands of copies of
  at once. Ours handles every decoding request's attention in **one launch**: each copy takes one
  (request, KV head) pair, walks that request's **block table**, reads its keys and values
  **straight out of the paged pool** (no copy), and combines the blocks with the **online
  softmax** (a way to compute softmax one block at a time, exactly, keeping three running
  numbers). Because Qwen's 7 query heads share each KV head, each block is read once for all 7.
- **For this CPU: a batched PyTorch path.** Gather every request's keys and values in **one**
  call each and do the attention for all of them with **one** `einsum` each for scores and output.
  Still a copy, but 2 gathers per layer instead of 32.

The engine and server pick between them with one switch: `attention="loop"` (Phase 4's way),
`"batched"` (the default) or `"triton"`. Only **decode rows** (one new token each) use the new
paths; prompt chunks keep the loop.

**The catch: no GPU here.** Triton kernels normally need an NVIDIA GPU. Triton's **interpreter**
runs the same kernel on the CPU (slowly: about 21 seconds per call at Qwen's size), which proves it
**correct** but says nothing about **speed**. The kernel's speed is pending a GPU rental
([gpu.md](gpu.md)).

**The result** (laptop CPU, fp32; loop vs batched):

| | Loop (Phase 4) | Batched (Phase 5) |
|---|---|---|
| One decode step, 16 requests, 256-token histories (median times; speedup = median of paired ratios) | 416 ms | **247 ms (1.9×)** |
| Operator calls in that step | 50,264 | **8,392 (6× fewer)** |
| Whole chat workload (24 requests, 3,700 tokens) | 111 s, 33.3 tokens/s | **78.6 s, 47.1 tokens/s (1.41×)** |
| Outputs | – | identical, token for token |

---

## Part 2: What was built

| File | What it does | Decision |
|---|---|---|
| `kernels/paged_attention.py` | The Triton kernel (grid = sequences × KV heads; online softmax over blocks; GQA group padded to a power of two) and its launcher `paged_attention_decode` (checks shapes, dtypes, power-of-two sizes, and optionally that lengths and block ids are in range). Turns on the interpreter only when no GPU is visible; imported only when `"triton"` is chosen | D-036 |
| `decode_attention.py` | `DecodeBatch` and `make_decode_batch` (block tables, lengths, slot indices and padding mask, built once per forward pass) and `batched_decode_attention` (one gather, one `einsum` each for scores and output) | D-037 |
| `paged_model.py` | `forward_paged(..., attention=...)`: decode rows to the chosen backend, prompt chunks to the loop; `check_triton_shapes` rejects non-power-of-two sizes before any cache write | D-035 |
| `engine.py`, `server.py` | `attention=` (default `"batched"`) and `--attention`; an impossible `"triton"` setting fails when the engine is created, not mid-step | D-035 |
| `decode_bench.py`, `benchmarks/run_phase5.py` | One decode step timed round-robin, the end-to-end workload per backend, and a `torch.profiler` operator count; Triton is timed only on a GPU | D-039 |

Unchanged on purpose: `forward_paged`'s own default stays `"loop"`, so Phase 4's benchmark means
what it meant, and the loop remains the reference every new path is tested against.

---

## Part 3: The measurements (laptop CPU, fp32, 8 threads)

Raw data: [benchmarks/results/phase5.md](../benchmarks/results/phase5.md) and `phase5.json`.
Chart: `benchmarks/results/plots/phase5_decode.png`.

### 3.1 One decode step

`B` requests, each with 256 tokens of history (16-token blocks, shuffled tables), one full
24-layer step. Both backends timed round-robin (order rotated each repeat, 15 repeats, median).
Their logits agree exactly (largest difference 0).

| Requests | Loop | Batched | Speedup (median of paired ratios) |
|---|---|---|---|
| 1 | 204 ms | 185 ms | 1.0× |
| 4 | 179 ms | 146 ms | 1.2× |
| 8 | 293 ms | 212 ms | 1.5× |
| 16 | 416 ms | 247 ms | **1.9×** |

At one request there is nothing to batch, so they tie. The gap grows with the batch because the
loop adds a gather and an attention call per request per layer and the batched path doesn't. (The
absolute times wobble: 1 request slower than 4 is laptop noise. The ratios are paired within each
repeat, so they are what to quote.)

### 3.2 The whole chat workload

Phase 4's 24 chat questions, up to 256 new tokens, 2,048-slot pool, same session:

| Backend | Wall time | Tokens/s | Steps | Outputs |
|---|---|---|---|---|
| loop | 111 s | 33.3 | 446 | – |
| batched | 78.6 s | **47.1 (1.41×)** | 446 | identical |

Same steps (the scheduler doesn't care how attention is computed), same 3,700 tokens. Less than
1.9× because many steps run fewer than 16 requests, and prompt chunks still use the loop.

### 3.3 The profile

`torch.profiler` on one batch-16 decode step:

| | Loop | Batched |
|---|---|---|
| Operator calls | 50,264 | 8,392 |
| Gathers (`index_select`) | 768 calls | 48 |
| Attention products (`bmm`) | 768 calls | 48 |
| Largest single operator | weight multiplies (`mm`), 72.8 ms, among 50,000 small operations | weight multiplies (`mm`), 86.8 ms |

768 = 24 layers × 16 requests × 2 (gathers: keys and values; products: scores and output);
48 = 24 × 2. After batching, the step is
dominated by the weight multiplies, which is what Chapter 4's memory-bound argument predicts.

**Profiler trap.** The profiler's total for the loop step was 2,843 ms against 416 ms timed
normally: it adds overhead to every operator, and the loop has 50,000 of them. Use the profiler
for *what runs and how often*, plain timing for *how long*.

### 3.4 What a GPU run will add (pending)

`run_phase5.py --device cuda` times all three backends. Predictions, written down before
measuring: `batched` beats `loop` by more than 1.9× (launch overhead is a bigger share of a GPU
step), and `triton` beats `batched` when histories are long or uneven (no copy, no padding).

---

## Part 4: How we know it is correct

- **Reference.** Phase 4's per-request loop, itself proven equal to Hugging Face through Phases
  1–4.
- **Unit tests** (both new paths vs the reference, tolerance 1e-5): GQA groups 1, 2 and 7, block
  sizes 1, 4 and 16, histories of 1 token, exactly one block, one block + 1 and five blocks + 3,
  mixed in one batch, shuffled block tables, and Qwen's exact head shape. The kernel runs in the
  interpreter here and in CI on every push.
- **Validation.** Non-power-of-two sizes, wrong dtypes, mismatched shapes, out-of-range lengths
  and block ids each raise a clear error (index errors checked by message).
- **Model level.** `forward_paged` with each backend equals `"loop"` on mixed batches, including
  the cache contents; the engine with each backend equals Phase 2's `generate` token for token,
  including a pool that forces preemptions.
- **Real model.** The five standard prompts through the engine with `"batched"` equal Phase 2's
  greedy output. For `"triton"`: one decode step through all 24 real layers for two prompts gives
  the same logits as the loop (within 1e-3) and the same next tokens. (Full real-model generation
  in the interpreter would take about 3.4 hours: 576 calls of ~21 s.)
- **Deliberate bugs.** Deleting the online-softmax rescale: 10 of 17 kernel tests fail. Reading
  block `b` instead of `table[b]`: 10 of 17 fail. The 7 survivors (5 validation tests and 2 tests that check Triton isn't imported unless asked for) never reach the arithmetic.
- **Review.** The blind reviewer approved with four medium findings, all fixed: a
  non-power-of-two block size failed mid-step instead of up front; strides were compile-time
  constants (on a GPU, the growing block table would have **recompiled the kernel** again and
  again, a bug no CPU test can see); the "Triton not needed" test was weak; and paired timing
  only worked for exactly two backends.
- **Totals for the new files:** 17 tests for the batched path, 17 for the kernel, 4 for the
  benchmark helpers, plus the model-level and real-model additions.

---

## Part 5: Running it

```bash
# Serve with a chosen attention backend (batched is the default)
uv run python -m minivllm.server --attention batched

# The Phase 5 benchmark (loop vs batched on CPU; all three on a GPU)
uv run python benchmarks/run_phase5.py --threads 8
uv run python benchmarks/run_phase5.py --device cuda       # on a GPU machine, see gpu.md
```

---

## Part 6: Limitations

- **No GPU timing yet.** The kernel's whole purpose is GPU speed, and that number is pending.
- **Prompt chunks still gather and loop.** A paged prefill kernel would remove the rest.
- **The batched CPU path pads and copies.** One long history makes every request in the step pay
  for its length.
- **Few, long requests parallelize poorly.** One Qwen request launches only 2 kernel programs.
  Production kernels split long histories across programs and merge the partial softmaxes
  (flash-decoding, vLLM's PagedAttention V2).
- **fp32, no tensor cores.** Real servers run bf16; for decode, memory traffic matters more.

---

## Part 7: Likely interview questions

See [Chapter 13, "Attention kernels and the GPU"](lesson/13-interview-prep.md) for about 20
questions with answers. The five most likely:

1. **Explain the online softmax.** Running max, running sum, running weighted sum; rescale both
   sums by `exp(m_old − m_new)` when the max grows; divide at the end. Exact, one pass.
2. **Why one program per KV head?** GQA: one program reads each K/V block once for all 7 query
   heads that share it, instead of 7 times.
3. **How did you test a GPU kernel without a GPU?** Triton's interpreter, against the reference,
   at real shapes, plus deliberate bugs that the tests must catch. It proves correctness, not
   speed.
4. **What did the profile show?** 50,264 → 8,392 operator calls; after batching, the step is the
   weight multiplies.
5. **What's still missing?** GPU timing, a prefill kernel, splitting long histories.
