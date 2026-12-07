# Chapter 5: KV cache and sampling (Phase 2)

Phase 1 can score text, but generating with it is wasteful: token 500 recomputes tokens 1–499.
Phase 2 adds the **KV cache**, so each new token costs one token's work, and **sampling**, so
answers can vary.

Files: [kv_cache.py](../../src/minivllm/kv_cache.py), [model.py](../../src/minivllm/model.py)
(`forward_with_cache`), [generation.py](../../src/minivllm/generation.py),
[sampling.py](../../src/minivllm/sampling.py), [generate.py](../../src/minivllm/generate.py) (CLI).

---

## 5.1 Why caching is allowed: what never changes

In attention, every token produces a key and a value at every layer. Because of the causal mask,
a token only ever looks *backwards*. So nothing generated later can change an earlier token's
hidden states, and therefore its keys and values **never change once computed**.

So: compute each token's K and V once, store them, and reuse them forever. That store is the
**KV cache**. Each new token computes only its own Q, K, V and attends over the stored K/V.

Analogy: rereading an entire essay before writing each new sentence (Phase 1) vs keeping notes as
you go (Phase 2).

**Why not cache queries?** Only the *newest* token asks a question. Old queries were used once
and are never needed again.

**Why cache keys *after* RoPE?** RoPE depends only on the token's own position, which never
changes. Rotate once, store rotated, never re-rotate (D-014).

---

## 5.2 Prefill and decode: two stages of generation

| Stage | What happens | Tokens per pass | Bottleneck |
|---|---|---|---|
| **Prefill** | Process the whole prompt in one pass, filling the cache, producing the first token | the prompt (many) | compute |
| **Decode** | One new token per pass, reading the cache | 1 | memory (reads all weights for one token) |

Two user-facing metrics map onto them:

- **TTFT (time to first token)**: dominated by prefill.
- **TPOT (time per output token)**: set by decode.

**A cache does not speed up the first token.** Prefill does identical work with or without it. It
speeds up every token after that.

**They are the same operation.** "Process these new tokens, looking back at everything before
them." Prefill = new tokens are the prompt, nothing before. Decode = one new token, the cache
before. So one function handles both (D-014).

---

## 5.3 The cache's layout and size (D-013)

Per request, two preallocated buffers (keys and values), each shaped:

```
[num_layers, max_len, num_kv_heads, head_dim]  =  [24, max_len, 2, 64]
```

plus `length`, the number of filled slots.

**Bytes per token** = 2 (K and V) × 24 layers × 2 KV heads × 64 × bytes per number
= 6,144 numbers = **24,576 bytes in fp32** (12 KB in bf16).

Without GQA (14 KV heads) it would be 7× more: 84 KB per token in bf16. At server scale, 1,000 users
× 4,000 tokens × 12 KB ≈ 48 GB just for caches. **KV cache memory, not weights, limits how many
users fit.** That is the theme of Phases 4 and 6.

### Preallocate vs grow (the options)

- **A. Grow by concatenation** (`torch.cat` each step): simple, but each step copies the whole
  cache, so total copying grows with length². Rejected.
- **B. Preallocate** `max_len` slots and write each new token into the next slot. No copying. The
  weakness: space is reserved for the *maximum* length even if the answer ends early. That waste is
  exactly what Phase 4 (paged cache) fixes, so we **measure reserved vs used bytes** now as Phase 4's
  "before". Chosen. (Phase 2's `generate` still uses this contiguous cache; the serving engine
  switched to the paged pool in Phase 4, Chapter 8.)

### How many slots? `cache_slots_needed`

```python
def cache_slots_needed(prompt_tokens, max_new_tokens):
    return prompt_tokens + max_new_tokens - 1 if max_new_tokens > 0 else 0
```

Why −1? The **last** generated token is returned to the user but never fed back into the model (we
stop), so its keys/values are never computed. A reviewer caught the earlier version wasting that
one slot per request. It matters because Phase 4 measures waste. The Phase 3 scheduler reserves
exactly this number.

---

## 5.4 The `KVCache` object: one deliberate mutation

```python
@dataclass(frozen=True)
class KVCache:
    keys: Tensor      # [24, max_len, 2, 64]
    values: Tensor
    length: int = 0
```

The project's coding rule is **immutability**: never modify data in place, create new values.
The cache is the documented exception (D-013): copying 13 MB of buffers per step to stay immutable
would recreate option A's cost. So:

- `write(layer, k, v)` **copies the new tokens' K/V in place** into slots `[length, length+T)` of
  that layer, and returns views of slots `[0, length+T)` (the full history including the new
  tokens) for attention to use.
- `advance(T)` returns a **new** `KVCache` value with `length + T`, sharing the same buffers.
  The object stays frozen; only the buffer contents change.
- Docstring rule: **use linearly**. After advancing, use only the new value. An old value still
  points at the same buffers, and writing through it would overwrite slots.

Every write validates first (layer in range, shapes, dtype, device, room left) and **fails without
touching the buffers**, which a test checks.

`reserved_bytes()` = the full buffers; `used_bytes()` = the filled fraction. `allocate_kv_cache(config,
max_len, dtype, device)` creates zero-filled buffers.

---

## 5.5 `forward_with_cache`: one function for prefill and decode

```python
forward_with_cache(weights, config, token_ids, positions, cache, logit_positions=None)
    -> (logits, new_cache)
```

1. Validate inputs and the cache. **Positions must be exactly `cache.length, cache.length+1, ...`**
   (consecutive, continuing where the cache left off). There must be room left.
2. Run the 24 layers on **only the new tokens**. Inside each layer's attention
   (`attention_block` in model.py):

   ```python
   k, v = cache.write(layer_index, k, v)              # store new K/V, get the full history back
   k_positions = torch.arange(cache.length + tokens)  # 0 .. n
   attended = gqa_attention(q, k, v, positions, k_positions)
   ```

   This is where Phase 1's design pays off: queries at positions [n] (decode) or [0..T) (prefill),
   keys at [0..n], and the **position-based causal mask** handles both with no change.
3. `new_cache = cache.advance(count)`, once, after all 24 layers have written.
4. `logit_positions` selects which of the new tokens get vocabulary scores. During generation, only
   the last one. That removes Phase 1's ~15% waste on the 136M-weight output head (D-014).

`forward` (Phase 1) is untouched. Phase 1's code and tests didn't change.

---

## 5.6 The generation loop (`generation.py`)

`_stream` is the heart; `stream_generate` (yields tokens) and `generate` (collects them plus
timings and cache bytes into a `GenerationResult`) wrap it.

```python
validate_request(config, prompt_ids, max_new_tokens)   # before any work
generator = make_generator(seed, device)                # this request's own dice
cache = allocate_kv_cache(config, cache_slots_needed(len(prompt), max_new), ...)
new = prompt
for _ in range(max_new_tokens):
    ids = tensor(new)
    positions = arange(cache.length, cache.length + len(new))
    logits, cache = forward_with_cache(weights, config, ids, positions, cache, [len(new)-1])
    token = sample_next(logits[0], params, generator)
    yield token
    if token in stop_ids: break
    new = [token]                          # next step feeds just this one token
```

- First iteration = prefill (all prompt tokens). Every later iteration = decode (one token).
- **The stop token is yielded** (so callers know why it ended) and then generation stops. The
  CLI and the Phase 3 server don't *show* its text.
- `validate_request` rejects, **before generating anything**, empty prompts, out-of-vocabulary
  IDs, and prompt + new tokens beyond the model's 32,768-position limit. (A reviewer found the
  earlier version streamed half an answer, then crashed at the limit.)
- **The no-cache baseline uses the same loop**: `use_cache=False` allocates a fresh cache sized to
  the current text each step and feeds *all* tokens. Same code path, same logit selection, so the
  benchmark isolates the effect of caching alone (D-016).

---

## 5.7 Sampling: choosing the next token (D-015)

Greedy (always argmax) is deterministic and tends to repeat itself. **Sampling** draws from the
probabilities, shaped by three dials, applied in this order (the Hugging Face and vLLM order):

1. **Temperature** T: divide logits by T before softmax. T < 1 sharpens (safer); T > 1 flattens
   (more random); **T = 0 means greedy** (handled as argmax, not division by zero).
2. **Top-k**: keep only the k highest-scoring tokens (k = 0 means off).
3. **Top-p** (nucleus): keep the smallest set of top tokens whose probabilities add up to at
   least p (p = 1 means off).

Then softmax over the survivors (forbidden tokens set to −∞ → probability 0) and draw one.

### Worked example: why the order matters

Logits for 4 tokens: `[2.0, 1.0, 0.5, −1.0]`, top-p = 0.9.

**With temperature 0.5 first:**
- shift by max → `[0, −1, −1.5, −3]`, divide by 0.5 → `[0, −2, −3, −6]`
- softmax → `[0.842, 0.114, 0.042, 0.002]`
- top-p 0.9: token 0 alone has 0.842 < 0.9, so add token 1 → 0.956 ≥ 0.9. **Keep 2 tokens.**

**At temperature 1** (no sharpening): softmax `[0.609, 0.224, 0.136, 0.030]` → cumulative 0.609,
0.833, 0.969 → **keep 3 tokens**.

Temperature changes the shape, which changes which tokens fall inside top-p. Applying top-p first
would give a different set. A test (`test_temperature_is_applied_before_top_p`) pins this exact
behaviour. Without it, swapping the order passed every test (a reviewer found that).

### The code (`filter_logits`, `sample_next`)

```python
shifted = logits.float() - logits.float().max()   # best score becomes 0
scores = shifted / temperature
if top_k: keep the top_k indices, set the rest to -inf
if top_p < 1:
    sort descending; probs = softmax(sorted)
    before = probs.cumsum(0) - probs              # mass of strictly better tokens
    keep where before < top_p                     # smallest set reaching top_p
token = torch.multinomial(softmax(scores), 1, generator=generator)
```

Details worth knowing:

- **The shift before dividing** fixes a crash a reviewer found: with temperature 1e-39, dividing a
  logit of 20 gives 2e40, which overflows to infinity in fp32 and becomes NaN in softmax. After
  shifting, the best score is 0 (0/T = 0) and the others go to −∞: correctly greedy. Softmax is
  unaffected by the shift.
- `before < top_p` keeps a token if the tokens ranked above it don't yet reach p. The top token
  is always kept.
- Everything in fp32.
- `SamplingParams` is a frozen dataclass that validates itself (temperature finite and ≥ 0, top_k a
  non-negative integer, 0 < top_p ≤ 1). `GREEDY = SamplingParams(temperature=0.0)`.

### One random generator per request

`make_generator(seed, device)` creates a **`torch.Generator`** (an independent random number
stream) per request: seeded → reproducible (same seed, same text); unseeded → seeded from the OS.
Never PyTorch's global random state, because in Phase 3, with a shared generator, one user's
output would depend on what other users' requests drew. With one each, **being batched with
strangers can't change your dice rolls**. That's what makes the Phase 3 "seeded sampling is
identical batched or alone" test possible.

**Left out on purpose:** repetition penalty (a quality tweak, not infrastructure).

---

## 5.8 Streaming text without breaking characters

Tokens are byte pieces. A character like 🚀 or 日 can span several tokens, and decoding only some
of them produces the Unicode **replacement character** `�` (U+FFFD).

`new_text(tokenizer, generated_ids, printed)` in generate.py:

1. Decode **all** generated tokens so far.
2. If the result ends with `�`, return "" (wait for the rest of the character).
3. Otherwise return the part after what was already printed.

Decoding everything each time is simple and always correct, because the tokenizer's merges can
depend on neighbours. The Phase 3 server reuses this function.

---

## 5.9 The CLI demo (D-018)

```bash
python -m minivllm.generate "Explain a KV cache in one paragraph."
python -m minivllm.generate "Same question" --no-cache
python -m minivllm.generate "Tell a story" --temperature 1.0 --seed 42
```

Chat-formatted by default (`--raw` sends text as-is). Defaults: temperature 0.7, top-k 20,
top-p 0.8 (Qwen's recommended settings). Streams text, then prints prompt tokens, TTFT and decode
tokens/s on stderr. `find_model_dir` uses the local copy first and downloads only if needed.
Stdout is switched to UTF-8 because Windows consoles may not handle emoji.

---

## 5.10 Measurements (real model, 32 new tokens, laptop CPU fp32)

| Prompt | Mode | TTFT | Per output token | Total | Speedup |
|---|---|---|---|---|---|
| 16 | no cache | 142 ms | 177 ms | 5.6 s | |
| 16 | cache | 116 ms | 62 ms | 2.0 s | **2.8×** |
| 128 | no cache | 518 ms | 551 ms | 17.6 s | |
| 128 | cache | 519 ms | 63 ms | 2.6 s | **6.9×** |
| 512 | no cache | 1,620 ms | 1,690 ms | 53.9 s | |
| 512 | cache | 1,663 ms | 63 ms | 3.6 s | **14.9×** |

Reading it:

1. **Without a cache, per-token cost grows with text length** (177 → 551 → 1,690 ms).
2. **With a cache, per-token cost is flat ~62 ms**: exactly Phase 1's 1-token pass, the cost of
   reading the weights once. Decode is memory-bound, as Chapter 4 predicted.
3. **TTFT is the same with or without cache** (differences are noise): prefill is identical work.
4. **Per output token, 27× faster at 512** (1,690 / 63). **Whole request only 14.9×**, because
   both modes pay the same 1.66 s prefill out of the cached request's 3.6 s. Speeding up part of a
   job limits the total gain: **Amdahl's law**. Longer answers approach 27×.
5. Cache memory: 512 + 31 = 543 slots × 24,576 B = 13.3 MB. Reserved = used here, because
   generation never stops early in the benchmark.

---

## Check yourself

1. Why can keys and values be cached? Why not queries?
2. Why cache keys after RoPE?
3. Define prefill and decode, their bottlenecks, and which metric each drives.
4. Compute the KV cache bytes per token for Qwen2.5-0.5B in fp32 and bf16. With 14 KV heads?
5. Why preallocate? What's the cost, and which phase fixes it?
6. Why `prompt + max_new − 1` slots?
7. The `KVCache` dataclass is frozen, yet the cache is written in place. Explain.
8. What does `forward_with_cache` require of `positions`, and why does Phase 1's mask just work?
9. Apply temperature 0.5 and top-p 0.9 to logits `[2, 1, 0.5, −1]`. Which tokens survive?
10. Why shift logits by their max before dividing by temperature?
11. Why one generator per request?
12. Why is the whole-request speedup (14.9×) lower than the per-token speedup (27×)?
13. How does streaming avoid printing half an emoji?

### Answers

1. Causal attention: earlier tokens never see later ones, so their K/V never change. Only the
   newest token's query is ever used.
2. RoPE depends only on the token's fixed position; rotating once avoids re-rotating every step.
3. Prefill: the prompt in one pass, compute-bound, drives TTFT. Decode: one token per pass,
   memory-bound, drives TPOT.
4. 2 × 24 × 2 × 64 × 4 B = 24,576 B (fp32); 12,288 B (bf16). With 14 KV heads, 7× more (84 KB bf16).
5. Concatenation copies the whole cache every step (quadratic). Preallocation reserves worst-case
   space that may go unused. Phase 4's paged cache fixes it.
6. The last generated token is never fed back, so its K/V are never stored.
7. The object (shape, length) is immutable; `advance` returns a new value. Only the buffer
   *contents* are written in place: the one documented exception (D-013), to avoid copying.
8. Consecutive, starting at `cache.length`. The mask compares query positions with key positions
   (0..n), so a query at n with keys 0..n needs no special case.
9. Probabilities ≈ [0.842, 0.114, 0.042, 0.002]; keep tokens 0 and 1 (cumulative 0.956 ≥ 0.9).
10. Dividing large logits by a tiny temperature overflows to infinity (then NaN). After the shift
    the best is 0 and others go to −∞, which is correctly greedy. Softmax ignores the shift.
11. Reproducibility per seed, and independence: neighbours in a batch can't change your draws.
12. Amdahl's law: prefill (same in both modes) is a fixed part of the total.
13. Decode all tokens so far; hold back while the text ends with U+FFFD; print only the new suffix.
