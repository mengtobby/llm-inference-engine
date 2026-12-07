# Phase 4 benchmark

## Allocation

| label | allocation | block_size | max_cache_tokens | total_s | output_tokens | output_tokens_per_s | steps | mean_running | mean_reserved_tokens | mean_used_tokens | mean_wasted_tokens | mean_cache_use | num_preemptions | recomputed_tokens | mean_latency_s | p90_latency_s | same_outputs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| reserve, 2048 slots | reserve | 16 | 2048 | 199 | 3700 | 18.6 | 776 | 4.74 | 1440 | 724 | 716 | 0.548 | 0 | 0 | 80.1 | 164 | True |
| on demand, 2048 slots | on_demand | 16 | 2048 | 150 | 3700 | 24.6 | 446 | 8.25 | 1323 | 1261 | 61.7 | 0.953 | 8 | 1441 | 77.6 | 140 | True |
| on demand, 1024 slots | on_demand | 16 | 1024 | 172 | 3700 | 21.5 | 680 | 5.41 | 867 | 827 | 40.4 | 0.954 | 27 | 2527 | 69.9 | 159 | True |

## Block size

| label | allocation | block_size | max_cache_tokens | total_s | output_tokens | output_tokens_per_s | steps | mean_running | mean_reserved_tokens | mean_used_tokens | mean_wasted_tokens | mean_cache_use | num_preemptions | recomputed_tokens | mean_latency_s | p90_latency_s | same_outputs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | on_demand | 1 | 2048 | 147 | 3700 | 25.2 | 437 | 8.42 | 1287 | 1287 | 0 | 1 | 7 | 1203 | 75.8 | 135 | True |
| 8 | on_demand | 8 | 2048 | 140 | 3700 | 26.5 | 442 | 8.32 | 1301 | 1272 | 29.1 | 0.977 | 8 | 1296 | 71.3 | 126 | True |
| 16 | on_demand | 16 | 2048 | 123 | 3700 | 30.1 | 446 | 8.25 | 1323 | 1261 | 61.7 | 0.953 | 8 | 1441 | 64.4 | 114 | True |
| 64 | on_demand | 64 | 2048 | 112 | 3700 | 33.1 | 469 | 7.84 | 1443 | 1199 | 245 | 0.836 | 9 | 1392 | 54.1 | 104 | True |
| 256 | on_demand | 256 | 2048 | 185 | 3700 | 20 | 600 | 6.13 | 1748 | 937 | 812 | 0.547 | 7 | 713 | 87.6 | 180 | True |

## Gather

| batch | history | block_size | contiguous_ms | paged_ms | overhead_pct |
| --- | --- | --- | --- | --- | --- |
| 1 | 256 | 16 | 102 | 107 | 5.16 |
| 16 | 256 | 16 | 395 | 456 | 15.3 |
