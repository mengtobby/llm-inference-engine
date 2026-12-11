# Phase 7 benchmark

| system | passes | wall_s | generated_tokens | tokens_per_s | finish_mean_s | finish_p90_s | identical_to_reference | requests | speedup_vs_reference |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| HF one at a time | 2 | 244 | 3700 | 15.1 | 84.4 | 206 | 24 | 24 | 1 |
| minivllm one at a time | 2 | 239 | 3700 | 15.5 | 84.2 | 202 | 24 | 24 | 1.02 |
| HF static batch | 2 | 55.6 | 3700 | 66.5 | 55.6 | 55.6 | 24 | 24 | 4.4 |
| minivllm engine | 2 | 53.6 | 3700 | 69 | 31.4 | 50 | 24 | 24 | 4.56 |

## Agreement

### minivllm one at a time

All answers match.

### HF static batch

All answers match.

### minivllm engine

All answers match.
