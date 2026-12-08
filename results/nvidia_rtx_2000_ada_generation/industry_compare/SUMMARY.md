# Our kernels against industry FP32-attention options, RTX 2000 Ada

`NVIDIA RTX 2000 Ada Generation · SMs 22 · L2 24.0 MB · torch 2.14.1+cu130 · DRAM copy bandwidth 206.5 GB/s (read + write of 512 MiB)` · secb1013-d10, GPU idle at start and end. Times: median of 3 interleaved rounds. Error: worst relative L2 against float64 (forward: O; forward + backward: worst of dQ, dK, dV). Inputs and outputs are FP32 for every row; the cast rows include the casts.

## Forward, N = 4096

| Variant | d=64 ms | our speedup | d=128 ms | our speedup | rel. L2 error (64 / 128) | extra MiB (64 / 128) |
|---|---|---|---|---|---|---|
| ours: K5_CuTe (3xTF32 tensor cores) | 0.56 | 1.00× | 1.15 | 1.00× | 6.11e-07 / 8.20e-07 | 3 / 6 |
| SDPA FP32 default (mem-efficient, 3xTF32) | 1.02 | 1.83× | 1.40 | 1.21× | 9.13e-07 / 9.47e-07 | 1 / 2 |
| SDPA MATH, strict FP32 (cuBLAS) | 2.56 | 4.60× | 3.04 | 2.64× | 5.71e-07 / 7.88e-07 | 145 / 146 |
| SDPA MATH, TF32 matmuls on | 2.52 | 4.52× | 2.59 | 2.25× | 4.42e-04 / 4.27e-04 | 145 / 146 |
| FlexAttention FP32 (torch.compile) | 1.68 | 3.01× | 55.81 | 48.40× | 1.21e-06 / 1.25e-06 | 1 / 2 |
| cast BF16 + SDPA default | 0.17 | 0.30× | 0.30 | 0.26× | 3.86e-03 / 3.82e-03 | 3 / 6 |
| cast BF16 + FlashAttention-2 | 0.17 | 0.31× | 0.32 | 0.27× | 3.86e-03 / 3.82e-03 | 3 / 6 |
| cast FP16 + FlashAttention-2 | 0.17 | 0.31× | 0.32 | 0.28× | 4.84e-04 / 4.68e-04 | 3 / 6 |
| cast BF16 + cuDNN attention | 0.17 | 0.31× | 0.31 | 0.27× | 3.86e-03 / 3.82e-03 | 3 / 6 |

'our speedup' = this variant's time / ours (above 1 = ours is faster).

## Forward, N = 16384

| Variant | d=64 ms | our speedup | d=128 ms | our speedup | rel. L2 error (64 / 128) | extra MiB (64 / 128) |
|---|---|---|---|---|---|---|
| ours: K5_CuTe (3xTF32 tensor cores) | 9.10 | 1.00× | 19.00 | 1.00× | 7.42e-07 / 9.58e-07 | 4 / 8 |
| SDPA FP32 default (mem-efficient, 3xTF32) | 15.36 | 1.69× | 22.58 | 1.19× | 1.04e-06 / 1.06e-06 | 4 / 8 |
| SDPA MATH, strict FP32 (cuBLAS) | 41.40 | 4.55× | 52.52 | 2.76× | 5.28e-07 / 6.03e-07 | 2308 / 2312 |
| SDPA MATH, TF32 matmuls on | 39.52 | 4.34× | 40.48 | 2.13× | 4.27e-04 / 4.22e-04 | 2308 / 2312 |
| FlexAttention FP32 (torch.compile) | 34.08 | 3.74× | 834.64 | 43.93× | 2.33e-06 / 2.35e-06 | 4 / 8 |
| cast BF16 + SDPA default | 1.66 | 0.18× | 3.33 | 0.18× | 3.76e-03 / 3.76e-03 | 12 / 24 |
| cast BF16 + FlashAttention-2 | 1.84 | 0.20× | 3.72 | 0.20× | 3.76e-03 / 3.76e-03 | 12 / 24 |
| cast FP16 + FlashAttention-2 | 1.84 | 0.20× | 3.77 | 0.20× | 4.73e-04 / 4.69e-04 | 12 / 24 |
| cast BF16 + cuDNN attention | 1.86 | 0.20× | 3.75 | 0.20× | 3.77e-03 / 3.76e-03 | 12 / 24 |

'our speedup' = this variant's time / ours (above 1 = ours is faster).

## Forward + backward, N = 4096

| Variant | d=64 ms | our speedup | d=128 ms | our speedup | rel. L2 error (64 / 128) | extra MiB (64 / 128) |
|---|---|---|---|---|---|---|
| ours: K5_CuTe (3xTF32 tensor cores) | 2.31 | 1.00× | 5.05 | 1.00× | 7.26e-07 / 9.50e-07 | 4 / 8 |
| SDPA FP32 default (mem-efficient, 3xTF32) | 3.81 | 1.65× | 6.55 | 1.30× | 1.20e-06 / 1.24e-06 | 6 / 12 |
| SDPA MATH, strict FP32 (cuBLAS) | 6.08 | 2.63× | 7.79 | 1.54× | 5.88e-07 / 8.22e-07 | 260 / 264 |
| SDPA MATH, TF32 matmuls on | 6.02 | 2.60× | 7.19 | 1.42× | 3.29e-04 / 3.05e-04 | 260 / 264 |
| FlexAttention FP32 (torch.compile) | 14.68 | 6.35× | 83.29 | 16.49× | 1.26e-06 / 1.30e-06 | 5 / 10 |
| cast BF16 + SDPA default | 0.68 | 0.29× | 0.95 | 0.19× | 4.59e-03 / 4.49e-03 | 6 / 12 |
| cast BF16 + FlashAttention-2 | 0.56 | 0.24× | 0.97 | 0.19× | 4.59e-03 / 4.49e-03 | 6 / 12 |
| cast FP16 + FlashAttention-2 | 0.56 | 0.24× | 0.96 | 0.19× | 5.73e-04 / 5.62e-04 | 6 / 12 |
| cast BF16 + cuDNN attention | 0.64 | 0.27× | 1.09 | 0.22× | 4.59e-03 / 4.49e-03 | 7 / 14 |

'our speedup' = this variant's time / ours (above 1 = ours is faster).

## Forward + backward, N = 16384

| Variant | d=64 ms | our speedup | d=128 ms | our speedup | rel. L2 error (64 / 128) | extra MiB (64 / 128) |
|---|---|---|---|---|---|---|
| ours: K5_CuTe (3xTF32 tensor cores) | 35.85 | 1.00× | 85.35 | 1.00× | 8.62e-07 / 1.10e-06 | 16 / 32 |
| SDPA FP32 default (mem-efficient, 3xTF32) | 59.36 | 1.66× | 106.31 | 1.25× | 1.32e-06 / 1.37e-06 | 24 / 48 |
| SDPA MATH, strict FP32 (cuBLAS) | 96.67 | 2.70× | 130.69 | 1.53× | 1.08e-06 / 1.13e-06 | 4112 / 4128 |
| SDPA MATH, TF32 matmuls on | 94.24 | 2.63× | 116.17 | 1.36× | 3.23e-04 / 3.06e-04 | 4112 / 4128 |
| FlexAttention FP32 (torch.compile) | 241.11 | 6.73× | 1264.27 | 14.81× | 2.40e-06 / 2.40e-06 | 20 / 40 |
| cast BF16 + SDPA default | 6.51 | 0.18× | 13.81 | 0.16× | 4.57e-03 / 4.49e-03 | 24 / 48 |
| cast BF16 + FlashAttention-2 | 6.58 | 0.18× | 13.80 | 0.16× | 4.57e-03 / 4.49e-03 | 24 / 48 |
| cast FP16 + FlashAttention-2 | 6.72 | 0.19× | 14.08 | 0.17× | 5.72e-04 / 5.62e-04 | 24 / 48 |
| cast BF16 + cuDNN attention | 7.26 | 0.20× | 14.87 | 0.17× | 4.57e-03 / 4.49e-03 | 28 / 56 |

'our speedup' = this variant's time / ours (above 1 = ours is faster).

## Block-sparse (G6): ours against FlexAttention with the same 64 × 64 block masks

| pass | d | N | mask | kept | ours ms | FlexAttention ms | Flex / ours | error ours / Flex |
|---|---|---|---|---|---|---|---|---|
| fwd | 64 | 16384 | causal | 50.2% | 4.220 | 16.440 | 3.90× | 5.16e-07 / 9.76e-07 |
| fwd | 64 | 16384 | random 10% | 10.3% | 0.929 | 3.416 | 3.68× | 5.34e-07 / 7.91e-07 |
| fwd | 64 | 16384 | sliding window 2 | 1.2% | 0.114 | 0.424 | 3.74× | 4.62e-07 / 3.73e-07 |
| fwd | 128 | 16384 | causal | 50.2% | 10.747 | 280.555 | 26.10× | 7.80e-07 / 1.03e-06 |
| fwd | 128 | 16384 | random 10% | 10.3% | 2.194 | 57.302 | 26.11× | 7.82e-07 / 8.40e-07 |
| fwd | 128 | 16384 | sliding window 2 | 1.2% | 0.289 | 6.556 | 22.70× | 6.73e-07 / 4.54e-07 |
| fwd+bwd | 64 | 16384 | causal | 50.2% | 17.603 | 118.938 | 6.76× | 8.00e-07 / 2.99e-06 |
| fwd+bwd | 64 | 16384 | random 10% | 10.3% | 3.731 | 24.487 | 6.56× | 7.17e-07 / 8.78e-07 |
| fwd+bwd | 64 | 16384 | sliding window 2 | 1.2% | 0.608 | 2.959 | 4.87× | 6.15e-07 / 4.59e-07 |
| fwd+bwd | 128 | 16384 | causal | 50.2% | 42.142 | 485.906 | 11.53× | 1.10e-06 / 2.99e-06 |
| fwd+bwd | 128 | 16384 | random 10% | 10.3% | 9.962 | 100.769 | 10.11× | 9.42e-07 / 9.28e-07 |
| fwd+bwd | 128 | 16384 | sliding window 2 | 1.2% | 1.231 | 11.689 | 9.50× | 8.25e-07 / 5.40e-07 |

## G2: throughput as K and V outgrow the 24 MB L2

Useful TFLOP/s = 4·N²·d / time (the same count for every kernel). Roof = the kernel's tensor-core peak (3xTF32 9.33, 1xTF32 28.0 TFLOP/s).

| d | N | K and V (MiB) | in L2? | K5 (3xTF32) TFLOP/s | % of roof | 1-product (1xTF32) TFLOP/s | % of roof | worst-case DRAM GB/s for 1-product |
|---|---|---|---|---|---|---|---|---|
| 64 | 4096 | 2 | yes | 6.63 | 71% | 16.32 | 58% | 255 |
| 64 | 8192 | 4 | yes | 7.41 | 79% | 17.88 | 64% | 279 |
| 64 | 16384 | 8 | yes | 7.40 | 79% | 17.93 | 64% | 280 |
| 64 | 32768 | 16 | yes | 7.54 | 81% | 17.60 | 63% | 275 |
| 64 | 65536 | 32 | no | 7.49 | 80% | 17.10 | 61% | 267 |
| 128 | 4096 | 4 | yes | 6.98 | 75% | 12.34 | 44% | 193 |
| 128 | 8192 | 8 | yes | 7.24 | 78% | 12.83 | 46% | 201 |
| 128 | 16384 | 16 | yes | 7.32 | 78% | 12.33 | 44% | 193 |
| 128 | 32768 | 32 | no | 7.30 | 78% | 12.04 | 43% | 188 |
| 128 | 65536 | 64 | no | 7.30 | 78% | 12.13 | 43% | 190 |

The last column assumes no L2 reuse at all (every 128-row block re-reads K and V from DRAM); real traffic is lower, so it is an upper bound on the bandwidth the 1-product build would need.

