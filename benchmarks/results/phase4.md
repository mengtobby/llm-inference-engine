# Phase 4 benchmark

## Allocation

| label | allocation | block_size | max_cache_tokens | total_s | output_tokens | output_tokens_per_s | steps | mean_running | mean_reserved_tokens | mean_used_tokens | mean_wasted_tokens | mean_cache_use | num_preemptions | recomputed_tokens | mean_latency_s | p90_latency_s | same_outputs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| reserve, 2048 slots | reserve | 16 | 2048 | 322 | 3700 | 11.5 | 776 | 4.74 | 1440 | 724 | 716 | 0.548 | 0 | 0 | 157 | 290 | True |
| on demand, 2048 slots | on_demand | 16 | 2048 | 250 | 3700 | 14.8 | 446 | 8.25 | 1323 | 1261 | 61.7 | 0.953 | 8 | 1441 | 114 | 225 | True |
| on demand, 1024 slots | on_demand | 16 | 1024 | 274 | 3700 | 13.5 | 680 | 5.41 | 867 | 827 | 40.4 | 0.954 | 27 | 2527 | 126 | 260 | True |

## Block size

| label | allocation | block_size | max_cache_tokens | total_s | output_tokens | output_tokens_per_s | steps | mean_running | mean_reserved_tokens | mean_used_tokens | mean_wasted_tokens | mean_cache_use | num_preemptions | recomputed_tokens | mean_latency_s | p90_latency_s | same_outputs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | on_demand | 1 | 2048 | 144 | 3700 | 25.7 | 437 | 8.42 | 1287 | 1287 | 0 | 1 | 7 | 1203 | 76.2 | 134 | True |
| 8 | on_demand | 8 | 2048 | 120 | 3700 | 30.8 | 442 | 8.32 | 1301 | 1272 | 29.1 | 0.977 | 8 | 1296 | 60.3 | 110 | True |
| 16 | on_demand | 16 | 2048 | 124 | 3700 | 29.9 | 446 | 8.25 | 1323 | 1261 | 61.7 | 0.953 | 8 | 1441 | 61.6 | 113 | True |
| 64 | on_demand | 64 | 2048 | 145 | 3700 | 25.6 | 469 | 7.84 | 1443 | 1199 | 245 | 0.836 | 9 | 1392 | 69.4 | 133 | True |
| 256 | on_demand | 256 | 2048 | 121 | 3700 | 30.6 | 600 | 6.13 | 1748 | 937 | 812 | 0.547 | 7 | 713 | 54.8 | 117 | True |

## Gather

| batch | history | block_size | contiguous_ms | paged_ms | overhead_pct |
| --- | --- | --- | --- | --- | --- |
| 16 | 256 | 1 | 306 | 327 | 8.53 |
| 1 | 256 | 16 | 75.4 | 78.7 | -1.55 |
| 16 | 256 | 16 | 319 | 324 | 6.3 |
| 16 | 256 | 256 | 315 | 311 | 0.879 |
