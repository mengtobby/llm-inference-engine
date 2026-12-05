# Phase 1: the forward pass, explained

This document explains what Phase 1 built, why it is built this way, how we know it is correct,
how fast it is, and what it cannot do yet. Part 1 is plain language; later parts add detail.
The last part is a list of questions an interviewer is likely to ask, with short answers.

---

## Part 1: The short version

A language model is a **next-token predictor**. Text is cut into pieces called **tokens** (about
three quarters of a word each). The model reads the tokens so far and gives a **score** to every
token it knows (151,936 of them for our model). Pick the highest-scoring one, append it, and repeat:
that is how text gets generated.

The model itself is a pile of 494 million numbers (**weights**) that Alibaba trained. Running the
model once, from tokens in to scores out, is called a **forward pass**.

**Phase 1 wrote the forward pass by hand** for Qwen2.5-0.5B-Instruct, using only basic math
operations, and proved it gives the same answers as Hugging Face's official implementation.

Results on the real model, on five test prompts (1 to 494 tokens long):

- the same top-scoring token as Hugging Face at **every** position;
- **identical** 50-token generated text;
- scores differ by at most **0.00015** (scores are around 10 to 30), explained in Part 4.

---

## Part 2: What happens to a prompt, step by step

Follow `"The capital of France is"` (T = 5 tokens) through the model. Shapes are written as
`[rows, columns]`.

| Step | Plain language | Math | Shape |
|---|---|---|---|
| 1. Tokenize | Cut text into tokens, look up their ID numbers | BPE tokenizer | text → `[5]` |
| 2. Embed | Swap each ID for a list of 896 numbers describing it | row lookup in a `[151936, 896]` table | `[5]` → `[5, 896]` |
| 3. 24 layers | Refine every token's numbers, 24 times | see below | `[5, 896]` → `[5, 896]` |
| 4. Final norm | Rescale the numbers to a standard size | RMSNorm | `[5, 896]` |
| 5. Scores | Compare each token's numbers with every vocabulary entry | multiply by the embedding table again (tied) | `[5, 896]` → `[5, 151936]` |

The highest score in the last row is the predicted next token (" Paris").

### Inside one layer

Each layer does two things, each wrapped as `x = x + f(normalize(x))` (the **residual** pattern:
each step adds a correction instead of replacing what was there).

**Attention: tokens look at earlier tokens.** "is" needs to know it follows "capital of France".

1. **Normalize** with RMSNorm: divide by the root-mean-square, times a learned scale.
2. **Project** each token into a **query** ("what am I looking for?", 14 heads × 64 numbers), a
   **key** ("what do I contain?", 2 heads × 64) and a **value** ("what do I pass on?", 2 × 64).
3. **RoPE**: rotate queries and keys by an angle that depends on the token's position, so the
   comparison in step 4 can tell how far apart two tokens are.
4. **Score**: compare each query with every earlier key (dot product), divide by √64 = 8.
5. **Mask**: a token may only look at itself and earlier tokens (the future doesn't exist yet when
   generating). Masked scores become −∞.
6. **Softmax**: turn scores into weights that sum to 1.
7. **Mix**: weighted average of the values, then a final projection back to 896 numbers.

**Grouped-query attention (GQA):** there are 14 query heads but only 2 key/value heads; each group
of 7 query heads shares one key/value head. This makes the stored keys and values (the **KV cache**,
Phase 2) 7× smaller.

**MLP: each token thinks on its own.** Normalize, then `down( silu(gate(x)) × up(x) )`: expand 896
numbers to 4,864, apply a gated non-linearity (SwiGLU), shrink back to 896.

### Where the 494 million numbers are

| Part | Numbers | Share |
|---|---|---|
| Embedding table (also used for the final scores) | 136,134,656 | 27.6% |
| 24 × MLP (3 matrices of 896 × 4,864) | 313,786,368 | 63.5% |
| 24 × attention (Q, K, V, O projections + biases) | 44,067,840 | 8.9% |
| Norms | 43,904 | <0.1% |
| **Total** (matches our loader's count) | **494,032,768** | |

---

## Part 3: The design choices, in one line each

Full reasoning is in [DECISIONS.md](../DECISIONS.md).

- **Plain functions, positions passed in explicitly** (D-006). Later phases break "token *i* is at
  position *i*": a cache (Phase 2) and serving many users at once (Phase 3).
- **Split-half RoPE** (D-008). The layout Qwen was trained with; the other common layout produces
  confident garbage (we tested this, see Part 5).
- **Copy-free grouped attention** (D-009). Share each key/value head across its 7 query heads
  without making 7 copies, because the point of GQA is to move less data.
- **Strict weight loading** (D-007). Every tensor's name and shape is checked before anything is
  used; the safetensors format cannot run code when loaded (unlike pickle `.bin` files).
- **fp32 on CPU for now** (D-001). Exact enough to debug; the GPU phases move to 16-bit numbers.

---

## Part 4: Why our numbers differ from Hugging Face by 0.00015

**Plain version.** Computers store each number with about 7 significant digits. Inside this model
a few numbers grow to about 1,700, and at that size the smallest step a number can change by is
about 0.0001. Our code adds numbers up in a different (equally valid) order than Hugging Face,
which rounds differently. Like adding a receipt in a different order and being a cent off.

**Technical version.**

- From layer 2 onward, a few hidden dimensions hold values around 1,700 while the rest are single
  digits. These **massive activations** are a known property of trained LLMs (they act as a
  constant "attention sink").
- fp32 has 24 significant bits. Between 1,024 and 2,048 the gap between neighbouring numbers
  (one **ULP**) is 2⁻¹³ ≈ 1.2e-4. Our per-layer difference there is 2.4e-4: **2 ULPs**, a relative
  error of 1.4e-7, which is the fp32 limit.
- Layer 21 subtracts the huge value back out (~1,703 − 1,700). The few-ULP error survives the
  subtraction but now sits on small numbers (**catastrophic cancellation**), and flows into the
  scores.
- Floating-point addition is not associative, and our copy-free attention sums in a different
  order than Hugging Face. Even Hugging Face's own two attention implementations differ from each
  other by up to 5.9e-5 on these prompts; we are within 2.5× of that.
- The original bar (1e-4) was picked before measuring. The new bar (1e-3, D-012) is derived from
  the format: about 8 ULPs at the 1,700 scale. A real bug (wrong RoPE layout) gives differences of
  ~2, 2,000× larger, and 1e-3 is 6× below the smallest gap we saw between the top two scores
  (0.006), so it cannot hide a wrong prediction.

---

## Part 5: How correctness was tested

1. **Oracle testing.** Hugging Face's implementation is the reference ("oracle"). Same input to
   both, compare outputs. Hugging Face is used only in tests, never in the engine.
2. **Layer by layer.** Every layer's output is compared, so a failure names the layer that broke.
3. **Tiny random models** (D-011). Small Qwen-shaped models with random weights are built locally
   in seconds, with every bias and norm weight randomized so no code path is trivially zero or one.
   Our output matches Hugging Face to ~1e-6 on these, for group sizes 1, 2 and 3.
4. **Breaking the code on purpose** (mutation testing). Switching RoPE to the wrong layout made
   scores differ by ~2, top-token agreement drop to ~50%, and 8 tests fail. The tests catch real
   bugs.
5. **A profiler test.** A test records every operation PyTorch performs and fails if keys or values
   are copied per query group (see the next part for why).

92 tests in total; the 75 that don't need the real weights run on every push (GitHub Actions).

### A bug the review caught

The first version of attention gave **correct numbers** but **secretly copied** the keys and values
7 times. PyTorch's batched matrix multiply quietly copies data to line up mismatched shapes.
The PyTorch profiler showed `aten::clone` on a `[2, 7, 64, 512]` tensor: the keys, copied 7×.
The fix folds the 7 query heads of each group into the rows of a single matrix multiply, so the
shapes already line up and nothing is copied. Lesson: **correct output does not prove efficient
code; profile it.**

---

## Part 6: How fast it is, and why

Measured on the development laptop (Intel Core Ultra 7 256V, 8 threads, fp32, PyTorch CPU).
Measured machine limits: ~46 GB/s memory copy bandwidth, ~299 billion fp32 operations/s (matmul).
(A reproducible benchmark script arrives in Phase 2.)

| Tokens in one pass | Time | Time per token |
|---|---|---|
| 1 | 62 ms | 62 ms |
| 4 | 85 ms | 21 ms |
| 16 | 108 ms | 6.8 ms |
| 64 | 481 ms | 7.5 ms |
| 512 | 2,914 ms | 5.7 ms |

**Plain version.** Every pass has to read all 2 GB of weights from memory. For one token, that
reading dominates: the processor mostly waits for data (**memory-bound**). With 16 tokens, each
weight read is reused 16 times, so 16× the work costs only 1.7× the time. Past roughly a dozen
tokens, the math itself becomes the limit (**compute-bound**).

**Back-of-envelope.**

- Work per token ≈ 2 operations per weight ≈ 2 × 494M ≈ **1 GFLOP**. At 299 GFLOP/s that is
  **~3.3 ms**: the compute floor.
- Data per pass ≈ 494M weights × 4 bytes ≈ **2 GB**. At ~46 GB/s that is **~43 ms**: the memory
  floor. Measured 62 ms for one token, so one token is memory-bound (~19× the compute floor; the memory floor alone is 13× it).
- **Arithmetic intensity** (operations per byte read) with T tokens ≈ 2T / 4 = T/2. The machine
  balance is 299 / 46 ≈ 6.5 operations per byte, so the switch should happen around **T ≈ 13**.
  Measured: between 4 and 16.
- At 512 tokens: compute floor 512 × 3.3 ms ≈ 1.7 s; measured 2.9 s (~58% of peak matmul speed).

This is the central fact of LLM serving: **generating text one token at a time is memory-bound**,
which is why caching (Phase 2) and serving many users together (Phase 3) matter so much.

---

## Part 7: Known limitations (deliberate, with the phase that fixes each)

| Limitation | Cost today | Fixed in |
|---|---|---|
| No KV cache: generating token *n* re-runs all *n* tokens | At ~500 tokens each new token costs ~2.9 s instead of ~0.06 s | Phase 2 |
| Scores computed for every position, though generation needs only the last | 445 ms of 2.9 s (15%) at 512 tokens | Phase 2 |
| Greedy only (always the top token); no temperature / top-p sampling | Repetitive text | Phase 2 |
| One sequence at a time | No batching across users | Phase 3 |
| Full T × T attention score table | At the model's 32,768-token limit the table alone would be 14 × 32,768² × 4 B ≈ 60 GB | Phase 5 (FlashAttention-style kernel) |
| fp32 only | 2 GB of weights instead of 1 GB in bf16 | GPU phases |
| Weights converted to fp32 at load | The safetensors file is memory-mapped, but converting every tensor puts all 2 GB in RAM; mmap only avoids an extra copy during loading | GPU phases (load bf16 directly) |
| Input validation on every call | Free on CPU; on a GPU, checks like "are all IDs < vocab size" force the CPU to wait for the GPU | Phase 3 |

---

## Part 8: Likely interview questions

**What is a forward pass?**
One run of the model: token IDs in, a score for every vocabulary token at every position out.
Embedding lookup, 24 × (attention + MLP) with residual connections, final norm, projection to the
vocabulary.

**Why is generating one token at a time slow?**
It is memory-bound. Each token needs ~1 GFLOP of math but must read ~2 GB of weights (fp32).
The math takes ~3 ms on this laptop; the reading takes ~43 ms. Measured: 62 ms.

**What is arithmetic intensity and where is the crossover?**
Operations per byte moved. With T tokens per pass it is about T/2 here; the laptop's balance
point is ~6.5, so the crossover is near 13 tokens. Measured between 4 and 16.

**How many operations per token?**
About 2 × parameters ≈ 1 GFLOP (one multiply and one add per weight). Attention's own math is small
at these lengths: ~86,000 × T operations per token across all layers, ≈ 44 MFLOP at T = 512.

**Where are the parameters?**
64% in the MLPs, 28% in the embedding table (shared with the output layer), 9% in attention.

**What is grouped-query attention and why use it?**
Several query heads share one key/value head (here 7:1). Keys and values are what a server stores
per token for every request (the KV cache), so this shrinks that memory 7×: 12 KB per token in
bf16 instead of 84 KB for full multi-head attention (24 layers × K and V × heads × 64 × 2 bytes).

**Why RoPE instead of learned position embeddings?**
RoPE rotates queries and keys by position-dependent angles, so their dot product depends only on
the distance between tokens. No extra parameters, and it encodes relative position directly.

**Split-half vs. interleaved RoPE?**
Two conventions for which dimensions are paired for rotation. They are equivalent up to a
reordering of the Q/K weights, so you must use the one the model was trained with. Using the wrong
one gave differences of ~2 and 8 failing tests.

**Why divide attention scores by √d?**
A dot product of two d-dimensional vectors with unit-variance entries has variance d. Without
scaling, scores get large, softmax becomes nearly one-hot, and its gradients vanish (in training).
Dividing by √d keeps the variance around 1.

**Why subtract the maximum before softmax?**
exp(1000) overflows to infinity. Softmax is unchanged by subtracting a constant from every score,
so subtracting the row maximum keeps every exponent ≤ 0. The same idea, applied block by block, is
FlashAttention's "online softmax".

**Why RMSNorm instead of LayerNorm?**
It skips the mean subtraction and the bias: cheaper, and works as well in practice. We compute it
in fp32 even when the inputs are lower precision.

**Why pre-norm (normalize before each block)?**
It keeps the residual stream (the running sum) untouched, which makes deep models train stably.

**What is SwiGLU?**
A gated MLP: `down(silu(gate(x)) * up(x))`. The gate decides, per dimension, how much of the
up-projection passes through. Three matrices instead of two, but better quality per parameter.

**What are tied embeddings?**
The same matrix turns token IDs into vectors at the input and vectors into scores at the output.
Here it saves 136M parameters (28% of the model). Our loader shares one tensor, no copy.

**How did you verify correctness?**
Oracle comparison against Hugging Face per layer and on final scores, same top token everywhere,
identical 50-token generation; tiny random models with randomized biases; mutation testing; a
profiler test for hidden copies.

**Why not require exactly equal numbers?**
Floating-point addition is not associative; two correct implementations that sum in a different
order disagree in the last bits. Hugging Face's own two attention paths disagree by up to 5.9e-5.

**How did you choose the tolerance?**
From the number format and measured magnitudes: hidden values reach ~1,700, where one fp32 step
is ~1.2e-4. The bar (1e-3) is ~8 steps at that scale, far below real-bug differences (~2) and
below the smallest top-1 vs. top-2 score gap (0.006). The first bar (1e-4) was picked before
measuring and was wrong; that is the lesson.

**What changes in bf16?**
bf16 keeps only 8 significant bits. At 1,700 the step between representable numbers is 8, not
0.0001, so small updates to large values vanish. This is why sums, norms and softmax are computed
in fp32 even when storage is bf16, and why the tolerance has to be re-derived on the GPU.

**What was the hardest bug?**
Attention silently copied keys and values 7× through PyTorch's broadcasting inside a batched
matrix multiply. Numbers were right; only the profiler showed it. Fixed by folding query groups
into the matrix rows.

**What would you do next?**
Exactly the next phases: a KV cache so each new token costs one token of work, scores only for
the last position, sampling, then batching many users, paged memory for the cache, and a custom
attention kernel.
