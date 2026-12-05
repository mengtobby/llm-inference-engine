# Chapter 3: Proving it is correct

A hand-written model can produce fluent, confident, *wrong* text: a swapped RoPE layout or a
mis-mapped attention head still gives words, just not the model's words. "It looks right" proves
nothing. This chapter explains how the project proves each phase is correct, and why the
tolerances are what they are. Interviewers love this part: it shows engineering judgment, not
just coding.

---

## 3.1 The core method: oracle testing

An **oracle** is a trusted reference that tells you the right answer. Ours is Hugging Face
`transformers`, the official implementation of Qwen2. We feed both implementations the same input
and compare the outputs.

Rules (D-003, D-004):

- `transformers` is a **test-only** dependency, used in `tests/hf_oracle.py`, never imported by
  `src/`.
- The oracle runs in fp32 with its plain "eager" attention, the most straightforward reference
  path.

### Three checks on real weights (D-004, amended by D-012)

On five fixed prompts chosen to stress different things ([tests/prompts.py](../../tests/prompts.py)):
a single token (`"Hello"`), a short sentence, a chat-formatted prompt with system message, a
~494-token long prompt, and unusual Unicode (accents, Japanese, emoji, Greek, math symbols):

1. **Logits close**: max absolute difference ≤ 1e-3 (originally 1e-4, see 3.4).
2. **Same argmax** (top token) at every position.
3. **Identical greedy generation** for 50 tokens.

Check 1 catches structural bugs even when the top token happens to survive. Checks 2–3 confirm
that the behaviour that matters is identical.

### Layer by layer

`hf_layer_outputs` registers a **forward hook** (a callback PyTorch runs after a module computes)
on each of Hugging Face's 24 decoder layers and records their outputs. Our forward pass is compared
layer by layer, so a failure says *which layer* broke, not just "the logits are off".

### Each component on its own

`test_layers.py` checks each building block on its own: RMSNorm, RoPE (against HF's
`apply_rotary_pos_emb`) and the SwiGLU MLP against Hugging Face's classes, and attention against a
simple hand-written reference that does copy K/V (`repeat_interleave`). Attention is then also
covered by the whole-model HF comparisons. Small, fast, precise.

---

## 3.2 Tiny random models: fast tests that run everywhere (D-011)

The real model is 1 GB and slow on CPU, and at the start huggingface.co was unreachable from the
laptop. Solution: build **tiny Qwen2 models with random weights**, locally, in seconds.

`make_tiny_hf_checkpoint(tmp_dir, seed, **overrides)` (in `tests/hf_oracle.py`):

- creates a Hugging Face `Qwen2ForCausalLM` with tiny sizes (3 layers, hidden 64, 4 heads, 2 KV
  heads, vocab 256),
- fills **every** parameter with random values, including Q/K/V biases and norm weights (norm
  weights around 1, not exactly 1). A bias of zero or a norm weight of one would hide a bug where
  the code forgets to apply it: **no code path may be trivially zero or one**,
- saves it in the real format (`config.json` + `model.safetensors`).

Our loader and forward pass then run on this checkpoint and are compared with HF's model:
per-layer and logits within 1e-5, argmax, 20-token greedy text. Parametrised over **GQA group sizes
1, 2 and 3** and **tied and untied** heads, so the head mapping is tested in general.

These tests need no download, take seconds, and run in CI on every push. The real-model tests are
marked `@pytest.mark.model` and skip themselves when the weights aren't on disk
(`conftest.py`). Measured on tiny models: differences ≈ 1e-6.

`tests/tiny_model.py` (`make_tiny_model_dir`) adds a tiny tokenizer, so the CLI, server and load
generator can be tested end to end without the real model.

---

## 3.3 Proving the tests can fail: mutation testing

A test suite that never fails proves nothing. **Mutation testing** deliberately breaks the code and
checks that tests catch it.

- Switching RoPE to the interleaved layout: logits differed by ~2, argmax agreed at only ~50% of
  positions, and **8 tests failed**. The tests catch the classic bug.
- In Phase 2, an independent reviewer broke the generation code in two ways, and existing tests
  caught both. Swapping the order of temperature and top-p initially passed every test. That was
  a real gap, closed by a test with numbers where the two orders give different answers.

---

## 3.4 Tolerances: how close is close enough? (D-012)

This is the most interview-worthy story in Phase 1.

### What happened

The original bar for check 1 was 1e-4, picked before measuring. On the real weights, checks 2 and 3
passed on all five prompts, but check 1 failed on two: max logit differences **1.21e-4** (chat)
and **1.49e-4** (Unicode).

The wrong response is to bump the number until it passes. The right one is to find out *why*.

### The diagnosis (measured)

1. **Massive activations.** From layer 2 on, a few dimensions of the hidden state hold values
   around **1,700**, while the rest are single digits. This is a known property of trained LLMs:
   a few huge, nearly constant values act as an "attention sink".
2. **fp32 spacing at that size.** fp32 has 24 significant bits. Between 1,024 and 2,048, one ULP is
   2⁻¹³ ≈ **1.2e-4**. Our per-layer difference there was 2.4e-4: **two ULPs**, a relative error of
   1.4e-7. That is the limit of the number format, not a bug.
3. **Different summation order.** Our copy-free GQA attention adds things in a different order
   from Hugging Face's, and floating-point addition isn't associative, so the rounding differs.
4. **Catastrophic cancellation.** Layer 21 subtracts the huge value back out (~1,703 − 1,700). The
   few-ULP absolute error survives, but now sits on small numbers, and flows into the logits.
5. **The reference disagrees with itself.** Hugging Face's own two attention implementations
   (eager and SDPA) differ from each other by up to **5.9e-5** on the same prompts. Ours is within
   2.5× of that.

### The new bar, derived instead of guessed

**1e-3**, about 8 ULPs at the 1,700 scale. Checked against what matters:

| Quantity | Value | Margin vs 1e-3 |
|---|---|---|
| Our worst observed difference | 1.5e-4 | ~7× headroom |
| A real bug (wrong RoPE layout) | ~2 | caught by ~2,000× |
| Smallest gap between the top-2 scores on any prompt | 0.006 | 6× larger, so 1e-3 can't hide a top-token flip |

**The lesson**: tolerances come from the number format and the measured magnitudes, not from a
number picked in advance. In bf16 on a GPU (8 significant bits, ULP of 8 at 1,700), the tolerance
must be re-derived the same way.

---

## 3.5 Testing for hidden inefficiency: the profiler test

**Story (Phase 1's hardest bug).** The first attention version gave correct numbers but **secretly
copied the keys and values 7 times**. PyTorch's batched matrix multiply quietly materialises a
copy when shapes need broadcasting. The output was right. Only the **profiler** (a tool that records
every operation and allocation) showed an `aten::clone` of shape `[2, 7, 64, 512]`: the keys,
copied 7×.

**Fix**: fold the 7 query heads of each group into the matrix rows (Chapter 2, GQA), so shapes line
up and nothing is copied.

**Test** (`test_attention_does_not_materialize_grouped_kv`): run attention under
`torch.profiler.profile(profile_memory=True)` with 7 groups, 2 KV heads, 512 tokens, and assert that
**no single allocation is as large as a 7× copy of K**. If anyone reintroduces `repeat_kv`, it
fails.

**Lesson**: correct output does not prove efficient code. Profile it.

---

## 3.6 The correctness chain across phases

Each phase is tested against the one below it, so trust flows upward:

```
Hugging Face  ──(Phase 1 tests: per layer, logits ≤1e-3, argmax, 50-token greedy)──▶  forward
forward       ──(Phase 2 tests: cached = no-cache, token for token; scores per step)──▶  forward_with_cache / generate
generate      ──(Phase 3 tests: every request in any batch = generate alone)──────────▶  forward_batch / LLMEngine / server
```

Because of the chain, a Phase 3 answer that equals Phase 2's is, transitively, Hugging Face's
answer.

**The rule at every level: the new technique may change speed, never answers.** Logits may differ
in the last bits (different summation order when a matrix multiply has more rows), so logits are
compared with a tolerance (1e-5 tiny, 1e-3 real) and **tokens must be exactly equal**.

### Phase 2 checks (D-017)

1. Cached greedy = no-cache greedy = HF greedy, token for token (tiny models, and the real model on
   all five prompts).
2. At **every decode step**, the cached logits match a full no-cache forward of the same text. This
   catches off-by-one position bugs even when the top token still agrees.
3. Chunked prefill (5 tokens, then 3, then 1): each chunk's logits equal a full no-cache forward
   of the text so far.
4. Sampling: same seed → same output; extreme low temperature → greedy; top-k/top-p never pick
   outside their sets; over 20,000 seeded draws, token frequencies match probabilities within
   0.02 (seeded, so never flaky); a case where the dial order changes the answer proves the order.
5. Exact byte accounting for the cache; overflow and position-limit errors raised *before*
   generating, not mid-answer.

### Phase 3 checks (D-025)

1. `forward_batch` with a mix of prompt chunks and single decode tokens = each request run alone
   through `forward_with_cache` (logits ≤ 1e-5, caches identical).
2. **Engine vs Phase 2**, token for token, for many requests with different lengths, greedy and
   seeded sampling, under every scheduler setting: batch 1, tiny token budgets that force chunked
   prefill, memory so tight that requests must wait for others to finish, static policy, requests arriving mid-run.
3. **Real model**: the five prompts batched together = Phase 2 greedy exactly.
4. Scheduler alone: budgets, FCFS order, admission without skipping, chunking, abort, static mode,
   and a **simulation** that checks the limits (tokens per step, reserved memory, running count)
   hold at every step and that every request gets exactly its tokens.
5. Server: streaming and non-streaming formats; streamed tokens = non-streamed = engine;
   concurrent requests each correct; bad input → 400; failing step → error body or error event;
   disconnected client → aborted and memory freed; the stop token's text is hidden.
6. Load generator: percentile maths on hand-computed numbers; an end-to-end run against the
   in-process server; HTTP failures and mid-stream error events recorded as errors.

---

## 3.7 The test suite in numbers

| | Count |
|---|---|
| Fast tests (no real weights; run in CI on every push) | 173 |
| Real-model tests (`pytest -m model`, ~10 min on the laptop) | 28 |
| Coverage of `src/` | 95% (CI fails below 80%) |

Test files mirror source files (`test_layers.py` ↔ `layers.py`...). Files named `*_parity.py` are
the real-model comparisons.

**Independent review.** Every phase's code was also reviewed by a fresh AI session that saw only
the code and the decisions ("blind review"). Its findings were fixed: for example the missing
dial-order test (Phase 2), and in Phase 3 the seed range check, disconnect handling for
non-streaming requests, error responses, and benchmark warm-up.

---

## Check yourself

1. What is an oracle test? Which oracle do we use and where is it allowed?
2. What are the three real-weight checks, and what does each catch?
3. Why random *non-trivial* biases and norm weights in tiny models?
4. Why was the 1e-4 tolerance wrong, and how was 1e-3 justified? Give the three margins.
5. What is a ULP, and what is it at 1,700 in fp32? In bf16?
6. What bug did the profiler find, and how is it now prevented?
7. Describe the correctness chain. Why compare logits with a tolerance but tokens exactly?
8. Name four Phase 3 scheduler settings the engine-vs-Phase-2 test runs under.

### Answers

1. Compare our output with a trusted reference on the same input. Hugging Face `transformers`,
   test-only.
2. Logits ≤ 1e-3 (structural bugs even when argmax survives); same argmax everywhere (behaviour);
   identical 50-token greedy text (end-to-end behaviour).
3. A zero bias or a norm weight of one would make a forgotten bias or norm invisible.
4. It was picked before measuring. The measured error came from massive activations (~1,700) where
   one fp32 ULP is ~1.2e-4. 1e-3 ≈ 8 ULPs: 7× above our worst error, 2,000× below a real RoPE bug,
   6× below the smallest top-1/top-2 gap.
5. The gap to the next representable number. ~1.2e-4 in fp32; 8 in bf16.
6. Attention silently copied K/V 7× via broadcasting in a batched matmul. Fixed by folding query
   groups into rows. A profiler test asserts no allocation reaches the size of a 7× K copy.
7. HF → Phase 1 → Phase 2 → Phase 3, each tested against the previous. Different batch/row counts
   change summation order (last-bit logit differences), but the chosen tokens must not change.
8. Batch size 1; tiny token budgets (chunked prefill); tight memory (requests must wait for others); static
   policy; requests arriving mid-run.
