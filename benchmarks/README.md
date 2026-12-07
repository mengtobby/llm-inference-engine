# Benchmarks

Scripts that measure speed and memory (decision D-016). They are not part of the test suite:
they are slow and their numbers vary between runs. Results are written to `benchmarks/results/`.

| Script | Phase | Measures |
|---|---|---|
| `run_phase2.py` | 2 | forward time vs tokens; KV cache vs no cache |
| `run_phase3.py` | 3 | output tokens/s vs batch size; continuous vs static batching; the HTTP server under 1/4/16 concurrent users (TTFT, TPOT, ITL, p50/p99) |
| `step_breakdown.py` | 3 | one decode step split into shared work vs the per-request attention loop |
| `run_phase4.py` | 4 | reserved vs on-demand cache allocation; block-size sweep; gather cost of the paged pool |

All accept `--threads` and `--device` (`--device cuda` on a GPU box), and write to
`benchmarks/results/` next to the scripts unless `--output-dir` is given.

## Phase 4

Run `python benchmarks/run_phase4.py --threads 8 --device cpu` to compare reserved and
on-demand cache allocation, sweep block sizes, and measure paged decode gather overhead.
The workload uses 24 fixed chat questions and greedy decoding, stopping at the model's end
of answer or 256 generated tokens. Warm-ups are discarded. The gather cost is timed in 15
alternating contiguous/paged pairs and reported as the median paired difference, because this
laptop's speed drifts within a run (up to 2× between runs); compare allocation results by the
deterministic columns (steps, requests per step, waste, preemptions) and only within one run.
Machine details and settings are saved with the JSON and Markdown results.
