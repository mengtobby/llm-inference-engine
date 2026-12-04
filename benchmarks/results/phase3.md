# Phase 3 benchmark

## Batch sizes

| max_num_seqs | total_s | output_tokens_per_s | mean_step_ms | speedup |
| --- | --- | --- | --- | --- |
| 1 | 30.9 | 16.6 | 60.4 | 1.0x |
| 2 | 22.4 | 22.9 | 87.4 | 1.4x |
| 4 | 13.8 | 37 | 108 | 2.2x |
| 8 | 10.1 | 50.6 | 158 | 3.1x |
| 16 | 8.27 | 61.9 | 243 | 3.7x |

## Policies

| policy | total_s | output_tokens_per_s | mean_latency_s | p90_latency_s | mean_cache_use | mean_reserved_tokens | mean_used_tokens |
| --- | --- | --- | --- | --- | --- | --- | --- |
| continuous | 11.6 | 41.3 | 6.34 | 10.2 | 0.813 | 526 | 415 |
| static | 14.1 | 34.1 | 7.62 | 12.8 | 0.801 | 395 | 312 |

## Server

| concurrency | requests | errors | output_tokens_per_s | ttft_p50_ms | ttft_p99_ms | tpot_p50_ms | tpot_p99_ms | itl_p50_ms | itl_p99_ms | e2e_p50_ms | e2e_p99_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 16 | 0 | 14.7 | 232 | 298 | 63.2 | 65.6 | 63.1 | 69.2 | 2188 | 2282 |
| 4 | 16 | 0 | 31 | 707 | 729 | 111 | 125 | 111 | 179 | 4152 | 4221 |
| 16 | 16 | 0 | 51.4 | 2460 | 2855 | 239 | 278 | 234 | 1380 | 9858 | 9944 |
