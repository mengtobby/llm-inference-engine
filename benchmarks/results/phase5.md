# Phase 5 benchmark

Triton CPU interpreter timings are omitted because they are not meaningful.

## Decode step

| batch | history | block_size | max_abs_diff | loop_ms | batched_ms | batched_speedup |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 256 | 16 | 0 | 204 | 185 | 1.0x |
| 4 | 256 | 16 | 0 | 179 | 146 | 1.2x |
| 8 | 256 | 16 | 0 | 293 | 212 | 1.5x |
| 16 | 256 | 16 | 0 | 416 | 247 | 1.9x |

## End to end

| attention | wall_s | generated_tokens | steps | tokens_per_s | same_outputs |
| --- | --- | --- | --- | --- | --- |
| loop | 111 | 3700 | 446 | 33.3 | True |
| batched | 78.6 | 3700 | 446 | 47.1 | True |

## Profile

### loop

Total: 2842.725 ms; operator calls: 50264.

| name | self_ms | calls |
| --- | --- | --- |
| aten::mm | 72.8 | 169 |
| aten::bmm | 26.1 | 768 |
| aten::index_select | 22.6 | 768 |
| aten::matmul | 10.2 | 937 |
| aten::reshape | 7.8 | 3994 |
| aten::exp | 7.76 | 384 |
| aten::select | 6.91 | 2352 |
| aten::as_strided | 6.03 | 9179 |
| aten::mul | 5.88 | 730 |
| aten::copy_ | 5.86 | 1634 |
| aten::any | 4.56 | 480 |
| aten::sum | 4.42 | 433 |

### batched

Total: 216.041 ms; operator calls: 8392.

| name | self_ms | calls |
| --- | --- | --- |
| aten::mm | 86.8 | 169 |
| aten::copy_ | 7.95 | 197 |
| aten::index_select | 5.51 | 48 |
| aten::bmm | 4.02 | 48 |
| aten::mul | 3.63 | 355 |
| aten::index | 2.92 | 139 |
| aten::add | 2.25 | 234 |
| aten::einsum | 1.84 | 48 |
| aten::silu | 1.63 | 24 |
| aten::permute | 1.61 | 409 |
| aten::sum | 1.54 | 73 |
| aten::as_strided | 1.43 | 1342 |
