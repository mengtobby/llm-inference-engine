# Phase 6 benchmark

Only the default template's own system prompt is shared in the control.

System prompt tokens: 320.

## Shared system prompt

| caching | arrival_interval | requests | prompt_tokens | computed_tokens | hit_tokens | hit_rate | steps | wall_s | ttft_mean_ms | ttft_p90_ms | tokens_per_s | same_outputs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| False | 0 | 24 | 8184 | 9171 | 0 | 0 | 81 | 47 | 18392 | 33282 | 21.5 | True |
| True | 0 | 24 | 8184 | 2131 | 7040 | 0.86 | 77 | 17.5 | 4533 | 6693 | 57.7 | True |

## Shared system prompt, staggered

| caching | arrival_interval | requests | prompt_tokens | computed_tokens | hit_tokens | hit_rate | steps | wall_s | ttft_mean_ms | ttft_p90_ms | tokens_per_s | same_outputs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| False | 2 | 24 | 8184 | 9171 | 0 | 0 | 110 | 55.5 | 1631 | 1754 | 18.2 | True |
| True | 2 | 24 | 8184 | 1811 | 7360 | 0.899 | 110 | 22.8 | 307 | 313 | 44.3 | True |

## Control

| caching | arrival_interval | requests | prompt_tokens | computed_tokens | hit_tokens | hit_rate | steps | wall_s | ttft_mean_ms | ttft_p90_ms | tokens_per_s | same_outputs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| False | 0 | 24 | 888 | 2046 | 0 | 0 | 113 | 21.5 | 3819 | 5894 | 54.9 | True |
| True | 0 | 24 | 888 | 1886 | 160 | 0.18 | 113 | 21 | 3585 | 5260 | 56.2 | True |
