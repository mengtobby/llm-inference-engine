# Running the GPU measurements

Everything in this project was built and measured on a laptop CPU (no GPU, Windows). Three
results need a CUDA GPU and are **pending**:

1. **The Triton kernel's speed** (Phase 5). On the CPU it runs in Triton's interpreter, which
   proves it correct but says nothing about speed (D-034).
2. **The serving numbers on real hardware** (Phases 3–6): on a GPU, a decode step is limited by
   memory bandwidth, so the ratios change (Chapter 4 of the course explains why).
3. **minivllm vs vLLM** (Phase 7). vLLM runs on Linux and targets GPUs; it can't run on this
   laptop (D-047).

This page is the exact procedure. Renting a GPU needs your cloud account and money, so it is never
started automatically (D-019).

## 1. Get a machine

Any Linux VM with one NVIDIA GPU and its driver installed works. A 24 GB card (an L4 or A10) is
plenty for a 0.5B-parameter model in fp32 (2 GB of weights). Note the GPU name: every result
records the machine it ran on.

## 2. Install

```bash
git clone <this repository> && cd llm-inference-engine
curl -LsSf https://astral.sh/uv/install.sh | sh     # installs uv
uv sync --group bench                               # on Linux: CUDA PyTorch + triton
uv run python -c "import torch; print(torch.cuda.get_device_name(0))"
uv run pytest -q                                    # all tests, incl. real-model ones (downloads the model)
```

On a GPU the kernel module compiles for real instead of using the interpreter
(`TRITON_INTERPRET` is only set when no GPU is visible), so the real-model tests now exercise the
compiled kernel.

## 3. minivllm's own benchmarks on the GPU

```bash
uv run python benchmarks/run_phase3.py --device cuda --output-dir benchmarks/results/gpu
uv run python benchmarks/run_phase4.py --device cuda --output-dir benchmarks/results/gpu
uv run python benchmarks/run_phase5.py --device cuda --output-dir benchmarks/results/gpu   # adds triton
uv run python benchmarks/run_phase6.py --device cuda --output-dir benchmarks/results/gpu
uv run python benchmarks/run_phase7.py --device cuda --output-dir benchmarks/results/gpu
```

`run_phase5.py` detects CUDA and times three backends (`loop`, `batched`, `triton`) round-robin,
and its profile records CUDA time per operator. What to look for: the Triton kernel's decode step
should beat `batched` once histories are long or uneven (no padded copy), and both should beat
`loop` by more than on the CPU, because kernel launches are a larger share of a GPU step.

## 4. minivllm vs vLLM, same load generator

Both servers speak the same OpenAI-style API, so `minivllm.loadgen` can drive either one.

```bash
# Terminal 1: minivllm. Run the load once with each attention backend: drop --attention for
# the default (batched), keep it for the Triton kernel.
uv run python -m minivllm.server --device cuda --port 8000 --enable-prefix-caching --attention triton

# Terminal 2: vLLM (install it in its own environment: it pins its own torch)
pip install vllm
vllm serve Qwen/Qwen2.5-0.5B-Instruct --dtype float32 --port 8001

# Terminal 3: the same load against each
for url in http://127.0.0.1:8000 http://127.0.0.1:8001; do
  for rate in 1 4 16; do
    uv run python -m minivllm.loadgen --url $url --model Qwen/Qwen2.5-0.5B-Instruct \
      --num-requests 64 --prompt-len 128 --max-tokens 128 --rate $rate
  done
done
```

Keep everything else equal: fp32 on both (vLLM defaults to bf16 for this model, so
`--dtype float32` matters), greedy (`loadgen` sends `temperature: 0` and `ignore_eos`, so every
request produces exactly `--max-tokens` tokens), the same prompts (`--seed`), and one server
running at a time. Record TTFT, TPOT and throughput at each rate. vLLM is expected to win (CUDA
graphs, fused kernels, years of tuning); the interesting result is *by how much*, and where
(TTFT under load is the scheduler; TPOT is the kernels).

## 5. Bring the results back

Commit `benchmarks/results/gpu/`, then redraw the charts:

```bash
uv run python benchmarks/make_plots.py --results benchmarks/results/gpu
```
