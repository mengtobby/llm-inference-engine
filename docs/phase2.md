# Phase 2: KV cache and sampling, explained

What Phase 2 built, why, how we know it is correct, what it bought us (measured), and what it
cannot do yet. Part 1 is plain language; later parts add detail. The last part is a list of
likely interview questions with short answers.

---

## Part 1: The short version

**The problem.** In Phase 1, writing each new token re-ran the model over the *whole* text so
far. Token 500 redid the work for tokens 1 to 499. Like rereading an entire essay before writing
each new sentence.

**The fix: a KV cache.** In attention, every token produces a *key* ("what I contain") and a
*value* ("what I pass on"). Because tokens only look backwards, a token's key and value never
change once computed. So we save them the first time (the **KV cache**), and each new token only
computes its own and looks up the rest.

**Sampling.** Instead of always picking the top token (greedy), we can roll weighted dice:
*temperature* (how adventurous), *top-k* (only the k best), *top-p* (only the most likely tokens
until their chances add up to p). A *seed* makes the dice repeatable.

**Result on this laptop** (real Qwen2.5-0.5B, fp32, CPU, 32 new tokens):

| Prompt length | Without cache, per new token | With cache, per new token | Whole request faster by |
|---|---|---|---|
| 16 tokens | 177 ms | 62 ms | 2.8× |
| 128 tokens | 551 ms | 63 ms | 6.9× |
| 512 tokens | 1,690 ms | 63 ms | 14.9× |

The longer the text, the bigger the win, and with the cache each new token costs the same ~62 ms
no matter how long the text is.

---

## Part 2: The two stages of generation

With a cache, generating text splits into two stages:

| Stage | What happens | Bottleneck |
|---|---|---|
| **Prefill** | Process the whole prompt in one pass, filling the cache | Math (many tokens share each weight read) |
| **Decode** | One new token per pass, reading the cache | Memory (every pass reads all 2 GB of weights for one token) |

Two numbers describe them:

- **Time to first token (TTFT)**: how long until the first word appears. Mostly prefill.
- **Time per output token**: how fast the rest streams. Set by decode.

**The cache does not speed up the first token.** Prefill does the same work with or without it.
In the table below, TTFT is the same for both modes (142 vs 116 ms, 518 vs 519 ms, 1,620 vs
1,663 ms; the differences are noise). Speeding up the *first* token is what Phase 6 (sharing
prompt work across requests) is for.

---

## Part 3: The measurements

Machine: Intel Core Ultra 7 256V, 8 threads, PyTorch 2.15 CPU, fp32. Method (D-016): one warm-up
run discarded, median of 3 runs, greedy decoding with no stop tokens so both modes generate
exactly 32 tokens and do identical work except for caching. Raw data:
[benchmarks/results/phase2.json](../benchmarks/results/phase2.json). Re-run with
`python benchmarks/run_phase2.py`. Numbers vary by roughly ±15% between runs (laptop
power and thermal state).

| Prompt | Mode | Time to first token | Per output token | Total | Tokens/s | Cache memory | Speedup |
|---|---|---|---|---|---|---|---|
| 16 | no cache | 142 ms | 177 ms | 5.6 s | 5.7 | – | |
| 16 | cache | 116 ms | 62 ms | 2.0 s | 15.6 | 1.2 MB | **2.8×** |
| 128 | no cache | 518 ms | 551 ms | 17.6 s | 1.8 | – | |
| 128 | cache | 519 ms | 63 ms | 2.6 s | 12.5 | 3.9 MB | **6.9×** |
| 512 | no cache | 1,620 ms | 1,690 ms | 53.9 s | 0.6 | – | |
| 512 | cache | 1,663 ms | 63 ms | 3.6 s | 8.9 | 13.3 MB | **14.9×** |

### What the numbers say

1. **Without a cache, each token gets slower as the text grows** (177 → 551 → 1,690 ms), because
   each step reprocesses everything. Total work grows with the *square* of the length.
2. **With a cache, each token costs a flat ~62 ms.** That is the Phase 1 "one token" time: the
   cost of reading all 2 GB of weights once. Decode is memory-bound, exactly as Phase 1 predicted.
   Reading the cache itself (13 MB at 512 tokens) is tiny next to the 2 GB of weights.
3. **Per output token, the cache is up to 27× faster** (1,690 / 63 at 512 tokens). The
   *whole-request* speedup is lower (14.9×) because both modes pay the same prefill: at 512 tokens
   prefill is 1.66 s of the cached request's 3.6 s. Speeding up only part of a job limits the
   total gain (Amdahl's law). Longer answers push the total speedup toward the per-token one.
4. **My estimate before building** was "25 to 30× faster" for a ~500-token prompt. The per-token
   speedup (27×) matched; the whole-request speedup (14.9× with 32 new tokens) did not, because I
   did not separate prefill from decode in the estimate.

### Memory

Per token, the cache stores 24 layers × (key + value) × 2 KV heads × 64 numbers = 6,144 numbers:
**24 KB in fp32** (12 KB in the 16-bit format GPUs use). A 512-token prompt plus 31 fed-back
tokens is 543 slots = 13.3 MB.

That is nothing for one user. A server with 1,000 users at 4,000 tokens each would need about
48 GB in 16-bit, just for caches. Without grouped-query attention (14 KV heads instead of 2) it
would be 7× that. This is why memory management (Phase 4) and sharing (Phase 6) exist.

In this benchmark, reserved = used, because generation never stops early. In real use answers
end early, and the space reserved for "up to N tokens" that never get written is wasted. That
waste is Phase 4's "before" number.

---

## Part 4: The design choices, in one line each

Full reasoning in [DECISIONS.md](../DECISIONS.md) (D-013 to D-018).

- **Reserve the cache up front, write in place** (D-013). Growing it by gluing would copy the
  whole cache every step. Space is reserved for prompt + max new tokens − 1 (the last token is
  returned but never fed back, so its keys/values are never stored). This is the project's one
  deliberate exception to "never modify data in place".
- **Keys are cached after RoPE** (D-014). The position rotation is applied once, before storing,
  so cached keys never need re-rotating.
- **`forward_with_cache` handles both stages** (D-014). Prefill = one call with the prompt;
  decode = one call per token. It is the same operation: "process these new tokens, looking back
  at everything before them". Phase 1's explicit positions made this a small change: decode asks
  from position *n* and looks at positions 0 to *n*.
- **Only the last position gets vocabulary scores** (D-014). Removes the ~15% waste found in
  Phase 1 (151,936 scores for tokens whose scores are never used).
- **Sampling order: temperature, then top-k, then top-p** (D-015). Same as Hugging Face and vLLM.
  The order matters, and a test proves it (Part 5).
- **One random generator per request** (D-015). Same seed gives the same text; in Phase 3 each
  user's dice will be independent of everyone else's.
- **A fair baseline** (D-016). The no-cache mode also computes scores for the last position only,
  so the speedup measures caching alone, not caching mixed with another fix.

---

## Part 5: How correctness was tested

The key idea: **the cache must change speed, never answers.**

1. **Cached text = no-cache text = Hugging Face text**, token for token. On tiny random models
   (every push) and on the real model for all five Phase 1 prompts, including 494 tokens.
2. **At every decode step, cached scores match a full recompute** of the same text (≤ 1e-5 on
   tiny models, ≤ 1e-3 on the real one, the D-012 bar). This catches off-by-one position bugs
   even when the top token happens to still agree.
3. **Chunked prefill** (5 tokens, then 3, then 1): each chunk's scores match a full recompute of
   the text so far.
4. **Sampling**: same seed → same output; extremely low temperature → greedy; top-k / top-p never
   pick outside their sets; over 20,000 seeded draws, token frequencies match their probabilities
   within 0.02; a case where temperature-before-top-p and top-p-before-temperature give different
   answers proves the order.
5. **Exact cache bookkeeping**: bytes reserved and used are checked exactly, including when
   generation stops early.
6. **Guard rails**: overfilling the cache, or asking for more tokens than the model's 32,768
   position limit, fails up front with a clear message.

158 tests total (131 run on every push; 27 need the real weights, ~6.5 minutes on this laptop).

### What the reviews caught

Two independent reviewers (who saw only the code and the decisions) approved the code but found
weak spots, all fixed:

- **No test checked the dial order.** Swapping temperature and top-p passed every test. Fixed
  with numbers where the two orders disagree.
- **The position limit was checked too late.** Asking for too many tokens streamed output, then
  crashed mid-answer. Now refused before starting.
- **One cache slot was always wasted** (see Part 4). Matters because Phase 4 measures waste.
- **Tiny temperatures crashed** (1e-39 overflowed to infinity). Fixed by shifting scores so the
  best is 0 before dividing; softmax is unaffected by the shift.
- A reviewer also deliberately broke the generation code in two ways; existing tests caught both.

---

## Part 6: Try it

```bash
python -m minivllm.generate "Explain a KV cache in one paragraph."
python -m minivllm.generate "Same question" --no-cache        # feel the difference
python -m minivllm.generate "Tell a story" --temperature 1.0 --seed 42
```

It streams text as it is generated and then prints prompt tokens, time to first token and
tokens/s. Characters spread across several tokens (emoji, Chinese) are held back until complete,
so they never print as broken symbols.

A half-billion-parameter model is often confidently wrong (asked about KV caches, it described a
"KVM cache"). The engine computes exactly what the model says; the model is just small.

---

## Part 7: Known limitations

| Limitation | Effect | Fixed in |
|---|---|---|
| One request at a time | The 62 ms weight read serves one user; it could serve many | Phase 3 (batching) |
| Cache reserved for the worst case | Space for unused tokens is wasted when answers end early | Phase 4 (paged cache) |
| Prefill is redone for every request | Same system prompt, same work, every time (1.6 s for 512 tokens) | Phase 6 (prefix caching) |
| fp32 cache and weights | 24 KB per token instead of 12 KB; 2 GB weight reads instead of 1 GB | GPU phases |
| No repetition penalty | Sampled text can repeat itself (deliberately left out, D-015) | Can be added in a few lines |
| CPU measurements | GPU numbers will differ in size, not in shape | Phase 3+ on a rented GPU |

---

## Part 8: Likely interview questions

**What is a KV cache?**
Storage for every past token's attention keys and values, per layer. Each new token computes only
its own query, key and value, and attends over the stored ones instead of recomputing them.

**Why is caching allowed at all?**
Causal attention: tokens only look backwards, so nothing generated later can change an earlier
token's keys and values.

**Why cache keys and values but not queries?**
Only the newest token asks a question (has a query that matters). Old tokens' queries were used
once and are never needed again.

**Why cache keys after RoPE?**
RoPE depends only on the token's own position, which never changes. Rotating once before storing
means no re-rotation per step.

**What are prefill and decode, and which is the bottleneck where?**
Prefill processes the whole prompt in one pass (compute-bound; many tokens share each weight
read). Decode produces one token per pass (memory-bound; every step reads all weights for one
token). Here: decode is a flat ~62 ms/token, the cost of reading 2 GB of weights.

**What do time to first token and time per output token measure?**
TTFT: wait until the first token, dominated by prefill. TPOT: streaming speed, set by decode.
A KV cache improves TPOT, not TTFT.

**How much speedup did the cache give, and why isn't it bigger?**
14.9× for a 512-token prompt and 32 new tokens; 27× per output token. The difference is prefill,
which both modes pay (Amdahl's law). Longer outputs approach the per-token speedup.

**How big is the KV cache?**
2 (K and V) × layers × KV heads × head dim × bytes per number, per token. Here
2 × 24 × 2 × 64 × 2 bytes = 12 KB in 16-bit. At scale that, not the weights, limits how many
users fit on a GPU.

**Why preallocate instead of growing the cache?**
Growing by concatenation copies the whole cache every step (quadratic total copying).
Preallocating writes each token once. The cost is reserving space that may go unused, which is
what paged caches (vLLM's PagedAttention, Phase 4) fix.

**What do temperature, top-k and top-p do, and does the order matter?**
Temperature divides scores before softmax (low = safer, high = more random). Top-k keeps the k
highest. Top-p keeps the smallest set whose probability adds up to p. Order matters because
temperature reshapes probabilities, which changes which tokens fall inside top-p; we apply
temperature, then top-k, then top-p, like Hugging Face and vLLM, and a test proves it.

**Why one random generator per request?**
Reproducibility (same seed, same text) and independence: with a shared generator, one user's
output would depend on what other users' requests drew.

**How did you make the speed comparison fair?**
Both modes generate the same tokens (greedy, no early stop), both compute vocabulary scores only
for the last position, warm-up runs are discarded and the median of repeats is reported.

**How do you stream text without breaking emoji?**
Decode all generated tokens so far and print only the new complete suffix, holding back while the
decoded text ends in the Unicode replacement character (an incomplete multi-byte character).

**What would you do next?**
Serve many requests at once: the 62 ms weight read is the same whether it produces one token or
many, so batching users together (Phase 3) multiplies throughput.
