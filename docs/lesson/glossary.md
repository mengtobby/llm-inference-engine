# Glossary

Alphabetical. The chapter where each term is explained in depth is in brackets.

- **Abort**: removing a request before it finishes (e.g. the client disconnected); frees its seat
  and cache reservation. [7]
- **Admission**: the scheduler moving a request from the waiting queue to running. [6]
- **Amdahl's law**: speeding up part of a job limits the total speedup to that part's share. Why
  the cache gave 14.9× per request but 27× per token. [5]
- **Argmax**: the index of the largest value; greedy decoding picks the argmax logit. [1]
- **Arithmetic intensity**: FLOPs per byte moved from memory. ≈ T/2 for a T-token fp32 pass. [4]
- **asyncio / event loop / coroutine**: Python's single-threaded cooperative concurrency; `async
  def` functions pause at `await` so others can run. [7]
- **Attention**: the operation where each token mixes in information from earlier tokens, weighted
  by query–key similarity. The only operation that mixes tokens. [2]
- **Autoregressive**: generating one token at a time, feeding each output back as input. [1]
- **Bandwidth**: bytes per second memory can deliver (~46 GB/s on the laptop). [4]
- **Batching**: processing tokens from several requests in one forward pass, sharing the weight
  read. [6]
- **bf16 / fp16 / fp32**: 16-bit (8 significant bits), 16-bit (11), 32-bit (24) floating-point
  formats. [1]
- **Bias**: a learned vector added after a matrix multiply. Qwen2 has them on Q/K/V only. [2]
- **Block**: room for `block_size` (16) consecutive token positions of one request, in every
  layer, keys and values: 16 × 24,576 B = 393 KB in fp32. The unit of cache allocation. [8]
- **Block size**: tokens per block. Smaller wastes less (≤ block_size − 1 slots per request) but
  means longer tables; 16 is vLLM's default. [8]
- **Block table**: a request's list of block ids; entry i holds positions 16i … 16i+15. Like an
  operating system's page table. [8]
- **BPE**: byte-pair encoding, the tokenizer algorithm (merge frequent byte pairs). [1]
- **Budget (token budget)**: `max_num_batched_tokens`, the most tokens in one step (512). [6]
- **Catastrophic cancellation**: subtracting nearly equal large numbers leaves their rounding error
  on a small result. [3]
- **Causal mask**: forbids a token from attending to later tokens; ours compares positions. [2]
- **Chained hash**: block `i`'s digest is the hash of block `i−1`'s digest followed by block `i`'s
  tokens, so one digest identifies the whole prefix at the cost of hashing one block. [10]
- **ChatML**: Qwen's chat format with `<|im_start|>role ... <|im_end|>`. [1]
- **Chunked prefill**: splitting a long prompt across steps under the token budget. [6]
- **Closed loop / open loop**: load tests with a fixed number in flight vs a fixed random arrival
  rate. [7]
- **Compute-bound / memory-bound**: limited by arithmetic speed vs by memory traffic. [4]
- **`constexpr` (Triton)**: a kernel argument fixed at compile time (shapes such as block size);
  each new value compiles a new kernel. Strides must *not* be constexpr if they change. [9]
- **Continuous batching (iteration-level scheduling)**: re-deciding the batch every step (Orca).
  [6]
- **Coordinated omission**: a closed-loop test hiding queueing because a slow server slows the
  test. [7]
- **Coverage**: the share of source lines run by tests (95%). [3]
- **CUDA**: NVIDIA's platform and C++ dialect for GPU programming. Triton compiles to the same
  machine code without writing CUDA by hand. [9]
- **Decode**: generating one token per pass using the cache; memory-bound; sets TPOT. [5]
- **Device**: where tensors live (`cpu`, `cuda`). All code is device-agnostic. [1]
- **Digest**: the fixed-size output of a hash function (32 bytes for SHA-256). [10]
- **Dot product**: sum of element-wise products; measures similarity. [1]
- **E2E latency**: request sent → last token received. [7]
- **einsum**: "Einstein summation": name each tensor axis with a letter; letters missing from the
  output are summed over. `"nhgd,nlhd->nhgl"` is a batched dot product. [9]
- **Embedding**: the table turning token IDs into 896-number vectors. [2]
- **Engine (`LLMEngine`)**: the synchronous step loop: schedule → forward_batch → sample. [6]
- **EOS / stop token**: the token that ends an answer (`<|im_end|>` 151645, `<|endoftext|>`
  151643). [1]
- **Eviction**: reusing a cached-but-free block for new data, forgetting what it held. Lazy here:
  only when `allocate` needs the space, oldest released first (LRU-like). [10]
- **FCFS**: first come, first served. [6]
- **Finish reason**: `stop` (stop token), `length` (max tokens), `abort`. [6]
- **FlashAttention**: computing attention in tiles with the online softmax so the full score
  matrix is never stored; the prefill counterpart of the paged decode kernel. [9]
- **Flattened (ragged) batch**: all requests' new tokens concatenated into one list, no padding. [6]
- **FLOP**: one floating-point operation; a matmul does ~2 per weight per token. [1]
- **Forward hook**: a callback PyTorch runs after a module; used to capture HF's layer outputs. [3]
- **Forward pass**: one run of the model, tokens in, logits out. [2]
- **Fragmentation (internal / external)**: internal = unused slots inside an allocated block
  (at most one partial block per request with paging); external = free memory split into gaps too
  small to use, which paging eliminates. [8]
- **Free list**: the allocator's queue of unused block ids; any free block can serve any request. [8]
- **Gather**: copying scattered rows (a request's history slots) into one contiguous tensor with
  `index_select`. Our CPU stand-in for a paged-attention kernel. [8]
- **Generation config**: the defaults a Hugging Face model ships for `generate()` (Qwen's turn on
  sampling and a repetition penalty); a fair greedy baseline must override all of them. [11]
- **GIL**: CPython's lock letting one thread run Python at a time; released inside PyTorch ops. [7]
- **GQA (grouped-query attention)**: several query heads share one key/value head (7:1 here). [2]
- **Greedy decoding**: always choosing the highest-scoring token (temperature 0). [1]
- **Grid / program (Triton)**: a kernel launch runs one *program* per grid cell, in parallel;
  ours is one per (sequence, KV head). CUDA calls a program a *thread block*. [9]
- **HBM / SRAM (shared memory)**: a GPU's large, slower main memory (tens of GB, ~2 TB/s on an
  A100) vs its small, fast on-chip memory (hundreds of KB per SM). [9]
- **Head (attention head)**: one of 14 parallel attention computations of 64 dimensions. [2]
- **Head-of-line blocking**: the queue's first request, if it doesn't fit, blocks those behind it;
  done deliberately to prevent starvation. [6]
- **Hidden state**: the 896-number vector representing a token inside the model. [1]
- **Hit rate (prefix cache)**: tokens reused from the cache ÷ tokens looked up at admission. [10]
- **Hugging Face `transformers`**: the standard Python library for running models; the oracle
  in tests and the baseline in Phase 7, never imported by the engine itself. [3, 11]
- **Inference**: using a trained model (vs training it). [1]
- **Interpreter (Triton)**: `TRITON_INTERPRET=1` runs a kernel's source as Python/NumPy on the
  CPU: exact semantics for testing, no speed (~21 s per call at Qwen's size here). [9]
- **ITL (inter-token latency)**: each gap between consecutive streamed tokens. [7]
- **Kernel (GPU)**: a function that runs on the GPU, launched over a grid of parallel
  instances. Each launch costs microseconds, so fewer, bigger launches win. [9]
- **KV cache**: stored keys and values of past tokens, per layer, per request. [5]
- **Left padding**: padding shorter prompts at the *start* so every row of a static batch ends
  with its last real token, which is where decoder-only generation continues. [11]
- **Little's law**: L = λW; in-flight requests = arrival rate × time in system. [7]
- **Liveness**: the guarantee that every request eventually finishes (no deadlock, no livelock).
  Ours follows from age-ordered preemption plus "any single request fits the pool". [8]
- **Logits**: raw scores, one per vocabulary token. [1]
- **Massive activations**: a few huge (~1,700) hidden values in trained LLMs. [3]
- **Matrix multiply (matmul)**: the core operation; `[T, n] @ [n, m]` costs 2·T·n·m FLOPs. [1]
- **max_num_seqs / max_cache_tokens**: scheduler limits on running requests (16) and total KV
  slots in the pool (16,384 = 1,024 blocks of 16). [6, 8]
- **Memory-mapping (mmap)**: the OS maps a file into memory, reading pages on demand. [1]
- **MLP (SwiGLU)**: the per-token feed-forward block `down(silu(gate(x)) * up(x))`. [2]
- **Mutation testing**: breaking code on purpose to check that tests fail. [3]
- **Online softmax**: softmax in one pass, block by block, keeping a running max `m`, sum `l`
  and weighted sum `acc`, rescaling old sums by `exp(m_old − m_new)` when the max grows. Exact. [9]
- **Oracle**: a trusted reference implementation (Hugging Face) used in tests. [3]
- **Orca**: the 2022 paper introducing iteration-level scheduling. [6]
- **Over-reservation**: memory held for tokens that will never be written (the answer stopped
  early). Phase 3's main waste. [6, 8]
- **PagedAttention / paged KV cache**: vLLM's block-based cache: a shared pool of fixed-size
  blocks, taken on demand and located through a per-request block table. Built in Phase 4. [8]
- **Paging**: the operating-system technique of splitting memory into fixed-size pages mapped
  through a page table; the paged KV cache applies it to attention memory. [8]
- **Percentile (p50/p90/p99)**: the value below which that share of observations fall. [7]
- **Pool (`PagedKVCache`)**: the engine's one preallocated K/V store,
  `[layers, num_blocks, block_size, kv_heads, head_dim]`. [8]
- **Positions**: each token's index in its sequence; an explicit input here. [2]
- **Preemption**: taking memory back from a running request when the pool runs out. Ours
  preempts the most recently admitted request and later recomputes its cache. [6, 8]
- **Prefill**: processing a prompt in one pass; compute-bound; sets TTFT. [5]
- **Prefill–decode interference**: decode tokens stalled behind a large prefill step. [7]
- **Prefix caching**: keeping the K/V blocks of completed prompt prefixes and reusing them for
  later requests that start with the same tokens. Correct because attention is causal. [10]
- **Pre-norm**: normalising a block's input rather than its output. [2]
- **Profiler**: a tool recording operations and allocations; found the hidden K/V copy. [3]
- **Pydantic**: data validation library FastAPI uses for request bodies. [7]
- **Radix tree**: a tree of shared token prefixes; SGLang's alternative to block hashing
  (token-level matches, more complex). [10]
- **Recomputation**: redoing a preempted request's cache as a prefill over its prompt plus
  generated tokens; counted as `recomputed_tokens`. [8]
- **Reference count**: how many running requests use a block; it is free only at 0. [10]
- **Repetition penalty**: a sampling option that lowers the score of tokens already used;
  changes the output, so it must be off (1.0) in a greedy comparison. [11]
- **Reserve vs on demand**: Phase 3's admission rule (worst case must fit) vs Phase 4's (take
  blocks as tokens are written). Both available via `allocation`. [8]
- **Residual connection**: adding a block's output to its input (`x + f(x)`). [2]
- **Ridge point (balance point)**: compute ÷ bandwidth; the intensity where memory-bound turns
  compute-bound (~6.5 here). [4]
- **RMSNorm**: divide by root-mean-square, times a learned scale. [2]
- **RoPE**: rotary position embedding; rotates q/k pairs by position-dependent angles. [2]
- **Round-robin timing**: timing several variants in an order that rotates every repeat and
  comparing them within each repeat, so slow drift can't favor one. [9]
- **Row-wise operation**: treats each token independently; everything except attention. [1, 6]
- **safetensors**: a safe, memory-mappable weight file format (header + raw bytes). [1]
- **Sampling**: drawing the next token at random from (filtered) probabilities. [5]
- **Scheduler**: decides which tokens of which requests run each step. [6]
- **Seed / generator**: a per-request random stream; same seed → same output. [5]
- **SHA-256**: a cryptographic hash with 32-byte digests; no known way to make two inputs
  collide, which is why prefix caches use it. [10]
- **Slot**: one token's place in the pool: `table[p // block_size] * block_size + p % block_size`. [8]
- **SM / warp**: a GPU's streaming multiprocessor (an A100 has 108) and its unit of 32 threads
  executing one instruction together. [9]
- **Softmax**: exp then normalise; turns scores into probabilities. [1]
- **Split-half vs interleaved**: RoPE pairing conventions; Qwen uses split-half. [2]
- **SSE (Server-Sent Events)**: a streaming HTTP format of `data: ...` lines. [7]
- **Starvation**: a request waiting forever because others keep skipping ahead. [6]
- **Static batching**: run a fixed group until all finish. [6]
- **Step**: one scheduling decision + one forward pass + sampling. [6]
- **Stride**: how many elements to skip in memory to move one step along a tensor dimension;
  kernels compute addresses from strides. [9]
- **Swapping**: the other preemption style: copy a victim's blocks to slower memory and back.
  Not used here (the cache already lives in CPU RAM). [8]
- **Temperature / top-k / top-p**: sampling dials, applied in that order. [5]
- **Tensor / shape / dtype**: an n-dimensional array, its sizes, its number format. [1]
- **Thrashing**: repeated preempt-and-recompute cycles when memory is far too small; progress
  continues but slowly. [8]
- **Throughput**: output tokens per second across all users. [7]
- **Tied embeddings**: the embedding table reused as the output head. [2]
- **Token / tokenizer / vocabulary**: word pieces, the converter, the set of 151,936 pieces. [1]
- **TPOT**: time per output token after the first. [5, 7]
- **Triton**: a Python-embedded language and compiler for GPU kernels that works on blocks of
  data rather than individual threads (OpenAI; also used inside PyTorch's compiler). [9]
- **TTFT**: time to first token. [5, 7]
- **ULP**: unit in the last place, the gap to the next representable number. [1, 3]
- **uv / lockfile**: Python package manager pinning exact dependency versions. [1]
- **vLLM**: the open-source LLM serving engine this project imitates; Phase 7 explains why it
  could not run here and how to compare against it on a GPU. [8, 11, 13]
- **Warm-up**: a discarded first run so one-time costs don't distort timings. [4]
