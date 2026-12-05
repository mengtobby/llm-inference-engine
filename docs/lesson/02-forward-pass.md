# Chapter 2: The forward pass (Phase 1)

A **forward pass** is one run of the model: token IDs in, a score for every vocabulary token at
every position out. Phase 1 wrote it by hand for Qwen2.5-0.5B-Instruct and proved it matches the
official implementation (Chapter 3). This chapter goes through every operation with its theory,
its exact shapes for our model, and the code that does it.

Files: [config.py](../../src/minivllm/config.py), [weights.py](../../src/minivllm/weights.py),
[layers.py](../../src/minivllm/layers.py), [model.py](../../src/minivllm/model.py).

---

## 2.1 The model's dimensions (config.py)

Everything about the model's shape comes from `config.json`, parsed into a frozen (read-only)
dataclass `ModelConfig`:

| Field | Value | Meaning |
|---|---|---|
| `vocab_size` | 151,936 | Number of tokens the model knows |
| `hidden_size` (d) | 896 | Length of each token's hidden-state vector |
| `num_layers` | 24 | The same block structure repeated 24 times (different weights) |
| `num_heads` | 14 | Query heads in attention |
| `num_kv_heads` | 2 | Key/value heads (grouped-query attention, 14 / 2 = 7 per group) |
| `head_dim` | 64 | Numbers per head (14 × 64 = 896) |
| `intermediate_size` | 4,864 | Width of the MLP's middle |
| `rms_norm_eps` | 1e-6 | Tiny constant in RMSNorm to avoid dividing by zero |
| `rope_theta` | 1,000,000 | Base of RoPE's frequencies |
| `max_position_embeddings` | 32,768 | Longest sequence the model supports |
| `tie_word_embeddings` | true | Input embedding table reused as output head |

`config_from_dict` **validates** instead of trusting the file: it rejects missing keys, non-positive
sizes, `num_heads` not divisible by `num_kv_heads`, an odd `head_dim` (RoPE needs pairs), and
features we did not implement (RoPE scaling, sliding-window attention, a different activation or
model type). Unsupported features fail loudly at load time instead of producing quietly wrong
numbers (D-007).

---

## 2.2 Loading the weights (weights.py)

`load_weights(model_dir, config, dtype=float32, device="cpu")`:

1. Opens `model.safetensors` with `safe_open` (memory-mapped).
2. `_validate`: computes the **expected name and shape of every tensor** from the config
   (`expected_shapes`), and fails if any is missing, any is unexpected, or any shape differs.
   If the file has a separate `lm_head.weight` despite tied embeddings, it must equal the
   embedding table exactly.
3. Converts each tensor from bf16 to fp32 and moves it to the device.
4. Packs them into frozen dataclasses: `LayerWeights` (12 tensors per layer) and `ModelWeights`
   (embedding, 24 layers, final norm, `lm_head`, and precomputed RoPE tables).

**Tied embeddings**: `lm_head` is *the same tensor object* as `embed`, not a copy. That saves 136M
numbers (544 MB in fp32). `num_parameters` counts distinct storage by data pointer, which gives
494,032,768.

Each layer's 12 tensors (checkpoint name → our field, shape):

| Our field | Checkpoint name | Shape |
|---|---|---|
| `input_norm` | `input_layernorm.weight` | [896] |
| `q_w`, `q_b` | `self_attn.q_proj.weight/.bias` | [896, 896], [896] |
| `k_w`, `k_b` | `self_attn.k_proj.weight/.bias` | [128, 896], [128] |
| `v_w`, `v_b` | `self_attn.v_proj.weight/.bias` | [128, 896], [128] |
| `o_w` | `self_attn.o_proj.weight` | [896, 896] |
| `post_attn_norm` | `post_attention_layernorm.weight` | [896] |
| `gate_w`, `up_w` | `mlp.gate_proj/up_proj.weight` | [4864, 896] |
| `down_w` | `mlp.down_proj.weight` | [896, 4864] |

(128 = 2 KV heads × 64. Qwen2 has biases on Q, K and V only, a quirk the code must handle.)

### Where the 494M parameters are (derive it yourself)

- Embedding: 151,936 × 896 = **136,134,656** (27.6%)
- Attention per layer: Q 896·896 + 896, K 128·896 + 128, V 128·896 + 128, O 896·896
  = 1,836,160; × 24 = **44,067,840** (8.9%)
- MLP per layer: 3 × 896 × 4,864 = 13,074,432; × 24 = **313,786,368** (63.5%)
- Norms: 24 × 2 × 896 + 896 = **43,904**
- Total **494,032,768**. Small models spend a big share on the vocabulary table; the MLP dominates.

---

## 2.3 The big picture of one forward pass

Follow `"The capital of France is"`, 5 tokens: `[785, 6722, 315, 9625, 374]`.

```
token IDs [5]
   │ embed: look up row i of the [151936, 896] table
   ▼
x [5, 896]
   │ × 24 decoder layers:
   │     h = x + Attention(RMSNorm(x))      ← tokens look at earlier tokens
   │     x = h + MLP(RMSNorm(h))            ← each token thinks on its own
   ▼
x [5, 896]
   │ final RMSNorm, then x @ embed.T  (tied lm_head)
   ▼
logits [5, 151936]      row t = scores for the token after position t
```

The last row's highest score is token 12095, `" Paris"`.

Code: `forward(weights, config, token_ids, positions)` in [model.py](../../src/minivllm/model.py):

```python
x = embed(weights, token_ids)                       # [T, 896]
for layer in weights.layers:
    x = decoder_layer(layer, config, weights.rope, x, positions)
return final_logits(weights, config, x).float()     # [T, 151936]
```

**Why `positions` is an explicit argument (D-006).** A naive implementation assumes "token *i* is
at position *i*". That's true only when processing a whole sequence from the start. With a KV cache
(Phase 2), the one new token is at position *n*. In a batch (Phase 3), every request's tokens are
at different positions. Passing positions in made both later phases possible without touching this
code. It is the most important design choice in Phase 1.

**Why plain functions and frozen weight objects, not PyTorch `nn.Module` classes (D-006).** Module
classes bring training conveniences (parameter registration, gradients) we don't need, and they
hide each step's inputs inside objects. Plain functions make every input visible and testable.

### The residual stream

Each layer *adds* its result to `x` instead of replacing it: `x = x + f(x)`. Picture `x` as a
running document that each layer annotates. This **residual connection** lets information and
(during training) gradients flow straight through 24 layers. The norm is applied *before* each
block (**pre-norm**), so the stream itself is never rescaled, which makes deep models stable.

---

## 2.4 Embedding

`embed(weights, token_ids) = weights.embed[token_ids]`: pick row *id* of the `[151936, 896]`
table for each token. No arithmetic, just a lookup. Shape `[T] → [T, 896]`.

---

## 2.5 RMSNorm

Normalisation keeps the numbers in each token's vector at a standard size, so no layer receives
inputs that are wildly too big or too small.

```
rms_norm(x) = weight * x / sqrt(mean(x²) + eps)          (per row)
```

- Divide each row by its **root mean square**, then multiply each of the 896 positions by a learned
  scale (`weight`, shape [896]).
- Compared with LayerNorm, it **skips subtracting the mean and adding a bias**. That's cheaper and
  works as well in practice.
- Computed in fp32 (`x.float()`) even if inputs are lower precision, then cast back. Squares of
  big numbers would overflow or lose precision in 16-bit.

```python
x32 = x.float()
normed = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + eps)   # rsqrt = 1/sqrt
return weight * normed.to(x.dtype)
```

---

## 2.6 Attention: tokens looking at earlier tokens

This is the only step where tokens exchange information. "is" must learn it follows
"capital of France".

### The idea, in plain language

Each token produces three vectors from its hidden state:

- a **query** (q): "what am I looking for?"
- a **key** (k): "what do I contain?"
- a **value** (v): "what will I pass on if someone attends to me?"

Each token compares its query with the keys of itself and all earlier tokens (dot products), turns
those similarity scores into weights with softmax, and takes the weighted average of the
corresponding values. Like a search: the query is the search box, keys are document titles, values
are document contents, and the result is a blend of the best-matching contents.

### Multi-head

Instead of one big query of 896 numbers, attention runs **14 heads** of 64 numbers each, in
parallel, each with its own projections. Different heads learn to look for different
relationships (the previous word, the subject of the sentence, a matching bracket...). Head outputs
are concatenated back to 896 numbers and mixed by the output projection `o_w`.

### The math for one head

```
scores[i, j] = (q_i · k_j) / sqrt(64)       for every query i and key j
scores[i, j] = −∞  if j is after i           (causal mask: no peeking at the future)
weights      = softmax(scores, over j)
out_i        = Σ_j weights[i, j] · v_j
```

**Why divide by √d (√64 = 8)?** If q and k have entries of variance 1, their dot product over 64
dimensions has variance 64 (standard deviation 8). Large scores make softmax nearly one-hot
(all weight on one key), which kills the learning signal in training. Dividing by √d brings
the spread back to ~1.

**Why a causal mask?** In generation the future doesn't exist yet, and the model was trained to
predict each token from earlier ones only. Masked scores become −∞ → weight 0.

**Our mask is position-based** (`causal_mask(q_positions, k_positions)` = "key position ≤ query
position"), not a fixed lower triangle. A triangle assumes queries and keys are the same list of
positions. With a cache, the query is position 80 and the keys are 0..80. The position-based mask
handles that unchanged (D-009).

### Grouped-query attention (GQA)

Qwen has 14 query heads but only **2 key/value heads**. Each KV head is shared by a group of 7 query
heads (heads 0–6 use KV head 0, heads 7–13 use KV head 1).

- **Why**: keys and values of every past token are what a server stores per request (the KV cache,
  Chapter 5). 2 KV heads instead of 14 makes that storage, and the memory reading it causes,
  **7× smaller**, with little quality loss. Memory, not math, is the bottleneck.
- **The naive implementation** (Hugging Face's `repeat_kv`) copies each KV head 7 times to make 14,
  then does ordinary attention. Correct, but it moves 7× more data, which throws away GQA's benefit.
- **Ours (D-009)** reshapes the *queries* so the 7 heads of a group become extra rows, and multiplies
  against the single shared K/V head with no copy.

The reshaping in `gqa_attention` ([layers.py](../../src/minivllm/layers.py)), with shapes for
tq query tokens and tk keys:

```python
q: [tq, 14, 64]   k, v: [tk, 2, 64]
qg = q.reshape(tq, 2, 7, 64)          # split 14 heads into 2 groups of 7
      .permute(1, 2, 0, 3)            # [2, 7, tq, 64]   group-major
      .reshape(2, 7*tq, 64)           # fold the 7 heads into rows: [2, 7·tq, 64]
scores = qg @ k.permute(1, 2, 0)      # [2, 7·tq, 64] @ [2, 64, tk] → [2, 7·tq, tk]
         * 64**-0.5
scores = scores.reshape(2, 7, tq, tk) # unfold to apply the [tq, tk] mask by broadcasting
probs  = stable_softmax(scores.masked_fill(~mask, -inf))
out    = probs.reshape(2, 7*tq, tk) @ v.permute(1, 0, 2)    # [2, 7·tq, 64]
out    = out.reshape(2, 7, tq, 64).permute(2, 0, 1, 3).reshape(tq, 14, 64)
```

Head numbering: head h = group·7 + g, so heads 0–6 use KV head 0. That matches the checkpoint's
training layout, and the tests prove it.

### RoPE: telling attention where tokens are

Attention by itself has no idea of order: shuffle the tokens and each dot product is unchanged.
**Rotary position embedding (RoPE)** fixes this by **rotating** each query and key by an angle
proportional to its position, before the dot product.

**The intuition.** Split a 64-number vector into 32 pairs. Treat each pair as an arrow on a
2-D plane. A token at position m rotates pair i by angle m·θᵢ. When a query at position m and a key
at position n take a dot product, the rotation of one partly undoes the other, so the result
depends only on **m − n**, the distance between them. Relative position comes out of the
geometry, with no learned position parameters.

**Frequencies.** θᵢ = base^(−2i/64) for i = 0..31, base (`rope_theta`) = 1,000,000. Pair 0 rotates
fast (1 radian per position), and the last pairs rotate extremely slowly. Fast pairs distinguish
neighbours; slow pairs still differ across thousands of tokens. Like a clock's second, minute and
hour hands.

**The rotation** of a pair (x₁, x₂) by angle a:

```
x₁' = x₁·cos a − x₂·sin a
x₂' = x₂·cos a + x₁·sin a
```

**Which numbers form a pair: split-half vs interleaved (D-008).** Two conventions exist:

- **interleaved** (GPT-J): pairs (0,1), (2,3), ...
- **split-half** (GPT-NeoX, Hugging Face `rotate_half`): pairs (0,32), (1,33), ..., (31,63)

They are equally valid mathematically, but a model only works with the one it was **trained with**.
Qwen uses split-half. Using the other gives fluent-looking garbage: in our mutation test, logits
off by ~2, top-token agreement only ~50%, 8 tests failing.

**Code.** `build_rope_tables` precomputes `cos` and `sin` of every (position, frequency) once,
in fp32, shape `[32768, 32]` each, stored inside `ModelWeights`. `apply_rope(x, positions, rope)`
looks up the rows for the given positions and rotates:

```python
c, s = rope.cos[positions][:, None, :], rope.sin[positions][:, None, :]   # [T, 1, 32]
x1, x2 = x.float().chunk(2, dim=-1)        # split-half: first 32, last 32
return torch.cat((x1 * c - x2 * s, x2 * c + x1 * s), dim=-1)
```

RoPE is applied to **queries and keys only, never values**. Values carry content, not the "where".

### The whole attention block (`attention_block` in model.py)

```python
q = linear(x, q_w, q_b).view(T, 14, 64)      # [T, 896]  → [T, 14, 64]
k = linear(x, k_w, k_b).view(T, 2, 64)       # [T, 896]  → [T, 2, 64]
v = linear(x, v_w, v_b).view(T, 2, 64)
q = apply_rope(q, positions, rope)
k = apply_rope(k, positions, rope)
# (Phase 2: with a cache, k and v are written to it here and the full history comes back)
attended = gqa_attention(q, k, v, positions, k_positions)     # [T, 14, 64]
return linear(attended.reshape(T, 896), o_w)                   # [T, 896]
```

---

## 2.7 The MLP (SwiGLU)

After attention, each token "thinks on its own" through a feed-forward network. Qwen's is a
**gated** MLP, SwiGLU:

```
mlp(x) = down( silu(gate(x)) * up(x) )          896 → 4864 → 896
silu(z) = z · sigmoid(z)                         a smooth version of max(0, z)
```

- `up` expands each token to 4,864 numbers. `gate` makes a second 4,864-number vector that, after
  SiLU, decides per dimension how much of `up` passes through (multiplied element by element).
  `down` shrinks back to 896.
- Three matrices instead of the classic two, but better quality per parameter. This is where
  63.5% of the parameters, and of the per-token arithmetic, live.

Code: `swiglu_mlp` in layers.py, one line:
`linear(functional.silu(linear(x, gate_w)) * linear(x, up_w), down_w)`.

---

## 2.8 The final norm and the output head

`final_logits`: RMSNorm with `final_norm`, then `linear(x, lm_head)` = `x @ embed.T`: the dot
product of each final hidden state with every token's embedding row. "Which vocabulary entry does
this vector look most like?" Shape `[T, 896] → [T, 151936]`, returned in fp32.

That matrix multiply is large (136M weights) and in generation only the last position's scores are
needed. Phase 1 measured computing all positions as 15% wasted time at 512 tokens. Phase 2 fixed it
with `logit_positions` (Chapter 5).

---

## 2.9 One decoder layer, complete

```python
def decoder_layer(layer, config, rope, x, positions, *, cache=None, layer_index=0):
    h = x + attention_block(layer, config, rope,
                            rms_norm(x, layer.input_norm, eps), positions,
                            cache=cache, layer_index=layer_index)
    return h + swiglu_mlp(rms_norm(h, layer.post_attn_norm, eps),
                          layer.gate_w, layer.up_w, layer.down_w)
```

Two residual updates per layer, each pre-normalised. 24 of these, and that's the model.

---

## 2.10 Input validation

`forward` validates before computing: token IDs must be a non-empty 1-D integer tensor within the
vocabulary; positions must match in length; everything on the same device as the weights. The
low-level layer functions also check shapes and dtypes. Bad input fails with a clear message at
the boundary instead of a confusing error deep inside a matrix multiply. (A known cost, noted for
the GPU phases: checks like "all IDs < vocab size" force the CPU to wait for the GPU.)

`greedy_generate` (also in model.py) is the Phase 1 generator: rerun the whole sequence through
`forward` for every new token and take the argmax. Correct but quadratic. It is the slow baseline
that Phase 2's cache is measured against.

---

## Check yourself

1. Write the data flow of a forward pass with shapes, from `[T]` token IDs to logits.
2. What is a residual connection, and what does pre-norm mean?
3. RMSNorm vs LayerNorm: what's dropped and why is it computed in fp32?
4. Derive the parameter count of one attention block in Qwen2.5-0.5B.
5. What are queries, keys and values? Write the attention formula for one head.
6. Why divide by √d? Why mask, and why is our mask position-based?
7. What is GQA, what does it save, and why does copying K/V (repeat_kv) defeat its purpose?
8. Walk through the GQA reshape: what shape is `qg` and why does no copy of K happen?
9. Why does RoPE make attention depend on relative position? Why are there many frequencies?
10. Split-half vs interleaved: which does Qwen use, and what happened when we used the wrong one?
11. Why is `positions` an explicit input? Which later phases depend on it?
12. Why does the output head take no extra parameters here?

### Answers

1. `[T]` → embed → `[T, 896]` → 24 × (attention + MLP, each residual and pre-normed) → `[T, 896]`
   → final norm → `@ embed.T` → `[T, 151936]`.
2. A block's output is *added* to its input (`x + f(x)`), keeping a running stream. Pre-norm
   normalises the block's input, not the stream itself.
3. It drops the mean subtraction and bias. It is computed in fp32 because squaring large values loses
   precision or overflows in 16-bit.
4. Q: 896·896 + 896; K: 128·896 + 128; V: 128·896 + 128; O: 896·896 → 1,836,160.
5. Query: what a token looks for; key: what it contains; value: what it passes on.
   `softmax(q·kᵀ/√d + mask) · v`.
6. To keep score variance ~1 so softmax isn't one-hot. The mask stops tokens seeing the future.
   It is position-based so cached keys (positions 0..n) vs a new query (position n) work unchanged.
7. Several query heads share one KV head (7:1 here). It shrinks the KV cache and the memory traffic
   7×. Copying K/V moves 7× the data again.
8. `[2, 7·tq, 64]`: the 7 query heads of a group are folded into rows, so one matmul against the
   group's `[2, 64, tk]` keys lines up with no broadcasting copy.
9. Rotating q by m·θ and k by n·θ leaves their dot product depending on (m − n)·θ. Many
   frequencies resolve both short and long distances, like clock hands.
10. Split-half. The wrong one gave logit differences ~2, ~50% argmax agreement, 8 failing tests.
11. Because with a cache (Phase 2) and in batches (Phase 3), tokens are not at positions 0..T−1.
12. The embeddings are tied: the output head *is* the embedding table, the same tensor, no copy.
