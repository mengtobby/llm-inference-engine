# Phase 2 benchmark

Machine: {'platform': 'Windows-11-10.0.26300-SP0', 'processor': 'Intel64 Family 6 Model 189 Stepping 1, GenuineIntel', 'torch_version': '2.15.0+cpu', 'threads': 8}

## Forward

| tokens | median_ms | ms_per_token |
| --- | --- | --- |
| 1 | 72.5 | 72.5 |
| 4 | 102 | 25.5 |
| 16 | 159 | 9.96 |
| 64 | 397 | 6.21 |
| 256 | 1110 | 4.33 |
| 512 | 2462 | 4.81 |

## Generation

| prompt_len | mode | ttft_ms | ms_per_output_token | total_ms | tokens_per_s | cache_reserved_bytes | cache_used_bytes | speedup |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 16 | no-cache | 142 | 177 | 5636 | 5.68 | 0.00 MB | 0.00 MB |  |
| 16 | cache | 116 | 62.1 | 2048 | 15.6 | 1.16 MB | 1.16 MB | 2.8x |
| 128 | no-cache | 518 | 551 | 17588 | 1.82 | 0.00 MB | 0.00 MB |  |
| 128 | cache | 519 | 62.9 | 2566 | 12.5 | 3.91 MB | 3.91 MB | 6.9x |
| 512 | no-cache | 1620 | 1690 | 53902 | 0.594 | 0.00 MB | 0.00 MB |  |
| 512 | cache | 1663 | 62.9 | 3612 | 8.86 | 13.34 MB | 13.34 MB | 14.9x |
