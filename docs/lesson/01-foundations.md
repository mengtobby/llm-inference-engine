# Chapter 1: Foundations

Before any code: what a language model computes, the handful of math objects it uses, and how a
computer stores and moves numbers. Everything later is built from what is on this page.

---

## 1.1 What a language model does

A **large language model (LLM)** is a function with one job:

> Given a sequence of text pieces, give every possible next piece a score.

That's all. Writing a paragraph is calling this function in a loop:

```
text = "The capital of France is"
repeat:
    scores = model(text)            # one score per possible next piece
    piece  = choose(scores)         # e.g. the highest score: " Paris"
    text   = text + piece
until the model chooses its "end of answer" piece, or we hit a length limit
```

This loop is called **autoregressive generation**: each output becomes part of the next input.
Two consequences drive the whole project:

1. **Answers come out one piece at a time**, and each piece needs a full run of the model.
2. **Each run of the model is expensive**, so how the runs are organised (caching, batching) is
   what makes a server fast or slow. That organisation is what an **inference engine** does.
   ("Inference" means *using* a trained model, as opposed to *training* it.)

### Tokens and the tokenizer

The model never sees letters. Text is cut into **tokens**, common word pieces, and each token has
an integer **ID**. Qwen2.5's **vocabulary** has 151,936 tokens.

```
"Hello world!"  →  ["Hello", " world", "!"]  →  [9707, 1879, 0]
```

- A token is about ¾ of an English word on average. Common words are one token; rare words are
  split into several; emoji and Chinese characters may take several tokens *per character*.
- The **tokenizer** converts text ↔ token IDs. Ours is Hugging Face's `tokenizers` library (Rust),
  loaded from the model's `tokenizer.json`. It uses **BPE (byte-pair encoding)**: start from
  bytes, repeatedly merge the most frequent adjacent pair into a new token. Writing a BPE
  tokenizer was ruled out of scope (D-010). It is a solved, separate problem from inference.
- **Special tokens** are control markers, not text. Qwen's chat format uses `<|im_start|>` and
  `<|im_end|>` ("im" = instant message). When the model emits `<|im_end|>`, its answer is over.
  That token's ID is a **stop token** (also called EOS, end of sequence).

Code: [src/minivllm/tokenizer.py](../../src/minivllm/tokenizer.py) wraps the library (`encode`,
`decode`) and `format_chat` builds the chat prompt:

```
<|im_start|>system
You are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>
<|im_start|>user
Tell me a joke<|im_end|>
<|im_start|>assistant
```

The model was trained on conversations in exactly this format, so it answers best when given it.
Our prompt ends by opening the assistant's turn, so the model's next tokens *are* the answer.

---

## 1.2 Vectors, matrices and shapes: the only math objects you need

**Vector**: a list of numbers. `[0.2, -1.3, 0.7]` is a vector of length 3. In the model, each token
is represented by a vector of **896 numbers**, its **hidden state**. Think of it as a point in
896-dimensional space, where directions encode meaning ("plural", "French", "is a verb"...). These
meanings are not designed. They emerge from training.

**Matrix**: a grid of numbers, rows × columns. A 3×2 matrix has 3 rows and 2 columns.

**Tensor**: the general word for a grid with any number of dimensions. A vector is a 1-D tensor,
a matrix is 2-D. PyTorch (the library we use) calls every array a tensor.

**Shape**: the size along each dimension, written in brackets. `[5, 896]` = 5 rows of 896 numbers =
5 tokens' hidden states. **Tracking shapes is the main skill in reading model code.** This course
writes the shape next to every step.

**Matrix multiply** (`@` in Python): the workhorse. `x @ W.T` with `x` of shape `[T, 896]` and `W`
of shape `[out, 896]` gives `[T, out]`. Each output number is a **dot product**: multiply two
vectors element by element and add everything up.

```
dot([1, 2, 3], [4, 5, 6]) = 1·4 + 2·5 + 3·6 = 32
```

A dot product measures how much two vectors point the same way: large positive = similar, near
zero = unrelated. Attention (Chapter 2) is built on this.

**Linear layer**: `y = x @ W.T + b`. `W` is a learned matrix, `b` an optional learned **bias**
vector. It turns each row of `x` into a new row, possibly of a different length. This is
`linear()` in [layers.py](../../src/minivllm/layers.py). PyTorch stores weights as
`[out_features, in_features]`, hence the `.T` (transpose: swap rows and columns).

**Cost of a matrix multiply.** `[T, n] @ [n, m]` does T·n·m multiplications and as many additions:
**2·T·n·m operations** (FLOPs, floating-point operations). For one token (T = 1) against a weight
matrix with n·m numbers, that is 2 operations per weight. Remember **"2 FLOPs per weight per
token"**. Chapter 4 uses it.

**Row-wise operation**: an operation that treats each row (each token) on its own, ignoring the
others. Linear layers, normalisation and the MLP are all row-wise. Only attention mixes rows.
That single fact is what makes batching possible (Chapter 6).

---

## 1.3 Logits, softmax and probabilities

The model's final output, for each position, is a vector of 151,936 **logits**: one raw score per
vocabulary token. Logits can be any real number, and only their differences matter.

**Softmax** turns scores into probabilities (positive, summing to 1):

```
softmax(z)_i = exp(z_i) / Σ_j exp(z_j)
```

Example: logits `[2.0, 1.0, 0.1]` → exp → `[7.39, 2.72, 1.11]`, sum 11.21 → probabilities
`[0.66, 0.24, 0.10]`.

Two properties used constantly:

1. **Adding the same constant to every logit changes nothing** (the constant's exp factor cancels
   top and bottom). So we can subtract the maximum first, making every exponent ≤ 0. This keeps
   `exp` from overflowing (`exp(1000)` is infinity in a computer). That's `stable_softmax` in
   [layers.py](../../src/minivllm/layers.py), and it is the seed of FlashAttention's "online softmax".
2. **A score of −∞ gives probability exactly 0** (exp(−∞) = 0). We use this to forbid tokens: set
   their score to −∞ (masking).

**Greedy decoding** = always pick the highest logit (**argmax**). **Sampling** = draw randomly
according to the probabilities, which allows variety (Chapter 5).

---

## 1.4 Weights, parameters and the model files

A trained model is a fixed set of learned numbers: **weights** or **parameters**. Qwen2.5-0.5B has
494,032,768 of them. Training found these numbers. Inference only reads them.

The model arrives as files from the Hugging Face Hub (a public model repository):

| File | Contents |
|---|---|
| `config.json` | The shape of the model: layers, heads, sizes, constants |
| `model.safetensors` | All the weights (988 MB, stored as bf16) |
| `tokenizer.json` | The tokenizer's vocabulary and merge rules |
| `generation_config.json` | Generation defaults, including the stop-token IDs |

**safetensors** is a simple format: a JSON header (each tensor's name, shape, type and byte
offset) followed by raw bytes. It can be **memory-mapped** (the operating system maps the file into
memory and reads pages only when touched) and, crucially, **cannot run code when loaded**. The
older `.bin` format is Python pickle, which can execute arbitrary code: a security risk (D-007).

We **pin** the exact version (a Git commit hash, `MODEL_REVISION` in
[hub.py](../../src/minivllm/hub.py)) so the model can never silently change under the tests.

---

## 1.5 How a computer stores numbers: floating point

Model numbers are **floating-point** numbers: like scientific notation in binary,
`sign × 1.fraction × 2^exponent`.

| Format | Bits | Significant (fraction) bits | ≈ decimal digits | Used for |
|---|---|---|---|---|
| fp32 | 32 | 23 (+1 implicit) = 24 | ~7 | Our CPU phases; accumulation everywhere |
| bf16 | 16 | 7 (+1) = 8 | ~2–3 | GPU weights/activations; the file's format |
| fp16 | 16 | 10 (+1) = 11 | ~3 | Older GPUs |

The important idea is the **ULP (unit in the last place)**: the gap between a number and the next
representable number. It grows with the number's size. In fp32, numbers between 1,024 and 2,048 are
spaced 2⁻¹³ ≈ 0.000122 apart. In bf16, numbers in that range are spaced **8** apart.

Two consequences used in Chapter 3:

1. **Floating-point addition is not associative**: `(a + b) + c` can differ from `a + (b + c)` in
   the last bit, because each addition rounds. Two correct programs that add in different orders
   give slightly different answers. So "matches the reference" must mean "within a tolerance".
2. **Catastrophic cancellation**: subtract two nearly equal large numbers (1,703.0001 − 1,700) and
   the small leftover keeps the *absolute* rounding error of the large numbers, which is now huge
   *relative* to the small result.

We load the bf16 file and convert everything to fp32 on CPU (D-001, D-007): exact enough to debug,
at the cost of 2 GB instead of 1 GB of weights. Softmax and normalisation are computed in fp32
even when inputs are lower precision.

---

## 1.6 How a computer moves numbers: memory bandwidth vs compute

A processor does two things that matter here:

- **Compute**: arithmetic. The laptop measured ~299 billion fp32 operations per second (**GFLOP/s**)
  in matrix multiplies.
- **Memory traffic**: fetching numbers from RAM into the processor. Measured ~46 GB/s
  (**bandwidth**).

Analogy: a chef (compute) and a warehouse (memory). If every dish needs ingredients from the
warehouse and the walk is long, the chef mostly waits. Work limited by the walk is
**memory-bound**. Work limited by cooking speed is **compute-bound**.

To make one token, the model must fetch all 494M weights (× 4 bytes in fp32 ≈ 2 GB): 2 GB ÷ 46 GB/s
≈ **43 ms** of walking. The arithmetic (2 FLOPs per weight ≈ 1 GFLOP) takes 1 ÷ 299 ≈ **3.3 ms**.
So generating text one token at a time is memory-bound by more than 10×. Chapter 4 makes this
precise. Chapters 5 and 6 exploit it.

---

## 1.7 The tools: PyTorch, uv, pytest

- **PyTorch**: the tensor library. We use it only for basic operations (matmul, elementwise math,
  indexing). Its ready-made model classes and its fused attention function are *forbidden* (D-003),
  so every piece of model math is ours. Concepts you'll see in the code:
  - `dtype`: the number format (`torch.float32`, `torch.int64`...).
  - `device`: where a tensor lives (`"cpu"` or `"cuda"` for an NVIDIA GPU). All code takes a
    device argument and never hard-codes one (D-001), so the GPU phases need no rewrite.
  - `torch.inference_mode()`: tells PyTorch we will not train, so it skips the bookkeeping needed
    for gradients (faster, less memory).
  - `view` / `reshape` / `permute`: reinterpret or reorder a tensor's dimensions. `view` and often
    `reshape` cost nothing (no data copied), while `permute` changes how memory is walked. Hidden
    copies matter (Chapter 3 has a bug story).
- **Hugging Face `transformers`**: the official reference implementation of thousands of models.
  We use it **only in tests**, as the "oracle" we compare against (D-003). Never in `src/`.
- **uv**: a fast Python package manager with a **lockfile** (`uv.lock`) that pins every
  dependency's exact version, so the laptop and a GPU box get identical environments (D-005).
- **pytest**: the test runner. **ruff**: linter and formatter. **GitHub Actions** (CI, continuous
  integration): runs lint and every test that doesn't need the real weights on every push.

---

## Check yourself

1. What is the one job of a language model's forward pass? What is the generation loop?
2. What is a token, and why does an emoji sometimes need several?
3. What shape is the hidden state for a 5-token prompt in Qwen2.5-0.5B?
4. How many FLOPs does `[T, n] @ [n, m]` take? What is the rule of thumb per weight per token?
5. Why may we subtract the maximum logit before softmax?
6. Why can two correct implementations disagree in the last digits?
7. Why is safetensors preferred over pickle `.bin` files?
8. One token needs ~1 GFLOP and ~2 GB of reads. On a 299 GFLOP/s, 46 GB/s machine, which limit
   dominates and by how much?
9. Which operations in the model mix information between tokens, and which are row-wise?

### Answers

1. Given tokens, output a score (logit) for every vocabulary token as the next token. The loop:
   score, choose a token, append it, repeat until a stop token or a length limit.
2. A word piece with an integer ID. The tokenizer works on bytes, and an emoji's UTF-8 bytes may not
   be a single learned token, so it is split across several.
3. `[5, 896]`.
4. 2·T·n·m. About 2 FLOPs per weight per token (one multiply, one add).
5. Softmax is unchanged by adding a constant to every input, and subtracting the max keeps
   `exp` from overflowing.
6. Floating-point addition rounds at each step and is not associative; different summation orders
   round differently.
7. It is just a header plus raw bytes: memory-mappable and unable to execute code on load. Pickle
   can run arbitrary code.
8. Memory: 2 GB ÷ 46 GB/s ≈ 43 ms vs 1 GFLOP ÷ 299 GFLOP/s ≈ 3.3 ms. Memory-bound by ~13×.
9. Only attention mixes tokens. Embedding, norms, linear layers, RoPE, MLP and the output head are
   row-wise.
