# Benchmarks

Scripts that measure speed and memory (decision D-016). They are not part of the test suite:
they are slow and their numbers vary between runs. Results are written to `benchmarks/results/`.

| Script | Phase | Measures |
|---|---|---|
| `run_phase2.py` | 2 | forward time vs tokens; KV cache vs no cache |
| `run_phase3.py` | 3 | output tokens/s vs batch size; continuous vs static batching; the HTTP server under 1/4/16 concurrent users (TTFT, TPOT, ITL, p50/p99) |
| `step_breakdown.py` | 3 | one decode step split into shared work vs the per-request attention loop |
| `run_phase4.py` | 4 | reserved vs on-demand cache allocation; block-size sweep; gather cost of the paged pool |
| `run_phase5.py` | 5 | one decode step per attention backend (round-robin timing); the chat workload end to end per backend; a `torch.profiler` operator count. Triton is timed only on a GPU |
| `run_phase6.py` | 6 | prefix caching off vs on: shared system prompt (all at once, and staggered), and a control with little sharing |
| `run_phase7.py` | 7 | Hugging Face one at a time and static batch vs minivllm one at a time and the engine; token agreement; `--passes` (default 2) |
| `hf_baseline.py` | 7 | not a script: the Hugging Face side of Phase 7 (kept out of `src/`) |
| `make_plots.py` | 4–7 | redraws the charts in `results/plots/` (light and `-dark` PNGs) from the saved JSON; `--results` points at another results folder. Needs `uv sync --group bench` |

All `run_*` scripts accept `--threads` and `--device` (`--device cuda` on a GPU box), and write to
`benchmarks/results/` next to the scripts unless `--output-dir` is given. The GPU procedure, and
the vLLM comparison, are in [docs/gpu.md](../docs/gpu.md).

## Phase 4

Run `python benchmarks/run_phase4.py --threads 8 --device cpu` to compare reserved and
on-demand cache allocation, sweep block sizes, and measure paged decode gather overhead.
The workload uses 24 fixed chat questions and greedy decoding, stopping at the model's end
of answer or 256 generated tokens. Warm-ups are discarded. The gather cost is timed in 15
alternating contiguous/paged pairs and reported as the median paired difference, because this
laptop's speed drifts within a run (up to 2× between runs); compare allocation results by the
deterministic columns (steps, requests per step, waste, preemptions) and only within one run.
Machine details and settings are saved with the JSON and Markdown results.

## Phase 5

`python benchmarks/run_phase5.py --threads 8` times one 24-layer decode step for 1, 4, 8 and 16
requests with 256-token histories (shuffled 16-token block tables). Backends are timed
round-robin, rotating the order every repeat (15 repeats); speedups are medians of per-repeat
ratios. It also runs the Phase 4 chat workload with each backend, checking outputs are identical,
and profiles one batch-16 step. The profiler's totals are inflated by per-operator overhead: use
its call counts, not its times. On the CPU the Triton backend runs in the interpreter, which is
correct but not timed (D-034).

## Phase 6

`python benchmarks/run_phase6.py --threads 8` puts a 320-token system prompt in front of the 24
chat questions (up to 64 new tokens) and runs each setting off, on, on, off; times are the mean,
and the deterministic counts (tokens computed, hit tokens, steps) must match between runs or the
script stops with an error.

## Phase 7

`python benchmarks/run_phase7.py --threads 8` runs the four systems (Hugging Face one at a time,
minivllm one at a time, Hugging Face static batch, minivllm engine) on the 24 chat questions,
greedy, up to 256 tokens, two passes in alternating order. Hugging Face's generation defaults
for Qwen (sampling, repetition penalty) are overridden; outputs are cut at the first stop token
and compared token by token. Loading, building the engine and building the padded batch happen before the clock starts; work
inside each `generate()` call is timed.
