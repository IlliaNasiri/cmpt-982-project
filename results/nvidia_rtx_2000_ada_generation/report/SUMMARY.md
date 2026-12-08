# Report tables (report)

`env_start.txt`: secb1013u-d10 · Mon Dec  7 07:35:39 PM MST 2026 · NVIDIA RTX 2000 Ada Generation, 595.112.07, 3105 MHz, 30

`env_end.txt`: Mon Dec  7 07:43:37 PM MST 2026

Times: median over 3 rounds of the median of 8 (N = 16384), 20 (N ≤ 4096) or 50 (N = 1024) launches, after 3 warm-up launches. Memory: peak extra allocation of one call. Error: against a float64 reference (row chunks). Masks and block lists are built outside every timed region.

## 1. Dense forward, N = 16384

| Kernel | d=64 ms | × SDPA | d=128 ms | × SDPA | rel. L2 err (64 / 128) | max abs err (64 / 128) | V×1e6 rel. L2 (64 / 128) | extra MiB (64 / 128) | round spread (64 / 128) |
|---|---|---|---|---|---|---|---|---|---|
| K1 (fwd_v1) | 44.66 | 0.33× | 91.07 | 0.24× | 2.330e-06 / 2.347e-06 | 4.063e-07 / 3.809e-07 | 1.196e-06 / 1.244e-06 | 4.0 / 8.0 | 0.0% / 0.6% |
| K2 (fwd_v2) | 18.62 | 0.79× | 52.76 | 0.41× | 2.294e-06 / 2.298e-06 | 3.858e-07 / 3.797e-07 | 1.163e-06 / 1.184e-06 | 4.0 / 8.0 | 0.6% / 0.8% |
| K3 (fwd_v3) | 12.67 | 1.17× | – | – | 2.297e-06 / – | 3.784e-07 / – | 1.164e-06 / – | 4.0 / – | 1.5% / – |
| v4 (fwd_v4) | 12.65 | 1.17× | 37.05 | 0.59× | 2.297e-06 / 2.300e-06 | 3.784e-07 / 3.872e-07 | 1.164e-06 / 1.185e-06 | 4.1 / 8.1 | 1.2% / 0.7% |
| K4 (CuTe base) | 10.43 | 1.42× | 21.23 | 1.03× | 7.418e-07 / 9.584e-07 | 1.515e-07 / 1.256e-07 | 6.398e-07 / 8.479e-07 | 4.1 / 8.1 | 0.0% / 0.1% |
| K4 +padding | 10.48 | 1.41× | 21.56 | 1.01× | 7.418e-07 / 9.584e-07 | 1.515e-07 / 1.256e-07 | 6.398e-07 / 8.479e-07 | 4.1 / 8.1 | 0.1% / 1.1% |
| K4 +overlap | 9.64 | 1.53× | 18.48 | 1.18× | 7.418e-07 / 9.584e-07 | 1.515e-07 / 1.256e-07 | 6.398e-07 / 8.479e-07 | 4.1 / 8.1 | 0.7% / 1.0% |
| K4 +Q in registers | 8.97 | 1.65× | – | – | 7.418e-07 / – | 1.515e-07 / – | 6.398e-07 / – | 4.1 / – | 0.7% / – |
| K5_CuTe (ablation build) | 8.92 | 1.66× | 18.37 | 1.19× | 7.418e-07 / 9.584e-07 | 1.515e-07 / 1.256e-07 | 6.104e-07 / 8.200e-07 | 4.1 / 8.1 | 1.2% / 1.0% |
| K5_CuTe 1 product | 3.73 | 3.96× | 10.97 | 1.98× | 4.247e-04 / 4.202e-04 | 3.833e-05 / 3.608e-05 | 4.361e-04 / 4.177e-04 | 4.1 / 8.1 | 0.8% / 0.2% |
| K5_CuTe (library fwd_cute) | 8.98 | 1.64× | 18.55 | 1.17× | 7.418e-07 / 9.584e-07 | 1.515e-07 / 1.256e-07 | 6.104e-07 / 8.200e-07 | 4.1 / 8.1 | 1.3% / 1.0% |
| PyTorch SDPA | 14.77 | 1.00× | 21.77 | 1.00× | 1.038e-06 / 1.061e-06 | 1.601e-07 / 1.734e-07 | 9.165e-07 / 9.475e-07 | 4.0 / 8.0 | 0.5% / 0.7% |
| naive (materialized CUDA) | 72.45 | 0.20× | 132.6 | 0.16× | 2.300e-06 / 2.322e-06 | 4.298e-07 / 4.057e-07 | 1.192e-06 / 1.232e-06 | 1028.1 / 1032.1 | 0.5% / 0.5% |
| explicit PyTorch | 33.15 | 0.45× | 44.20 | 0.49× | 5.250e-07 / 5.991e-07 | 7.495e-08 / 8.550e-08 | 5.662e-07 / 7.843e-07 | 2052.0 / 2056.0 | 0.2% / 0.8% |
| K3 (fwd_v3, BR_ROWS=64) | – | – | 29.85 | 0.73× | – / 2.300e-06 | – / 3.872e-07 | – / 1.185e-06 | – / 8.0 | – / 0.8% |
| K3 32 rows (fwd_v3 default) | – | – | 37.13 | 0.59× | – / 2.300e-06 | – / 3.872e-07 | – / 1.185e-06 | – / 8.0 | – / 1.1% |

**Dense forward vs N, d = 64** (ms)

| Kernel | 1024 | 2048 | 4096 | 8192 | 16384 |
|---|---|---|---|---|---|
| K1 (fwd_v1) | 0.319 | 0.736 | 2.885 | 11.310 | 44.663 |
| K2 (fwd_v2) | 0.132 | 0.284 | 1.109 | 4.481 | 18.621 |
| K3 (fwd_v3) | 0.092 | 0.259 | 1.048 | 3.257 | 12.666 |
| v4 (fwd_v4) | 0.093 | 0.260 | 1.018 | 3.195 | 12.647 |
| K4 (CuTe base) | 0.115 | 0.216 | 0.846 | 2.631 | 10.429 |
| K4 +padding | 0.107 | 0.212 | 0.842 | 2.616 | 10.483 |
| K4 +overlap | 0.100 | 0.196 | 0.764 | 2.341 | 9.643 |
| K4 +Q in registers | 0.096 | 0.185 | 0.722 | 2.257 | 8.971 |
| K5_CuTe (ablation build) | 0.050 | 0.150 | 0.550 | 2.248 | 8.922 |
| K5_CuTe 1 product | 0.031 | 0.072 | 0.238 | 0.926 | 3.733 |
| K5_CuTe (library fwd_cute) | 0.050 | 0.150 | 0.551 | 2.256 | 8.980 |
| PyTorch SDPA | 0.115 | 0.308 | 0.985 | 3.701 | 14.768 |
| naive (materialized CUDA) | 0.284 | 1.061 | 4.610 | 18.223 | 72.454 |
| explicit PyTorch | 0.072 | 0.397 | 2.061 | 8.148 | 33.149 |
| K3 (fwd_v3, BR_ROWS=64) | – | – | – | – | – |
| K3 32 rows (fwd_v3 default) | – | – | – | – | – |

**Dense forward vs N, d = 128** (ms)

| Kernel | 1024 | 2048 | 4096 | 8192 | 16384 |
|---|---|---|---|---|---|
| K1 (fwd_v1) | 0.541 | 1.492 | 5.873 | 23.179 | 91.067 |
| K2 (fwd_v2) | 0.313 | 0.838 | 3.330 | 13.356 | 52.761 |
| K3 (fwd_v3) | – | – | – | – | – |
| v4 (fwd_v4) | 0.200 | 0.773 | 2.318 | 9.232 | 37.045 |
| K4 (CuTe base) | 0.211 | 0.421 | 1.669 | 5.228 | 21.230 |
| K4 +padding | 0.210 | 0.422 | 1.706 | 5.412 | 21.563 |
| K4 +overlap | 0.188 | 0.372 | 1.460 | 4.640 | 18.480 |
| K4 +Q in registers | – | – | – | – | – |
| K5_CuTe (ablation build) | 0.092 | 0.294 | 1.104 | 4.635 | 18.367 |
| K5_CuTe 1 product | 0.057 | 0.171 | 0.656 | 2.608 | 10.973 |
| K5_CuTe (library fwd_cute) | 0.093 | 0.297 | 1.212 | 4.748 | 18.549 |
| PyTorch SDPA | 0.129 | 0.462 | 1.421 | 5.556 | 21.768 |
| naive (materialized CUDA) | 0.522 | 1.994 | 8.261 | 33.092 | 132.6 |
| explicit PyTorch | 0.110 | 0.531 | 2.515 | 10.228 | 44.199 |
| K3 (fwd_v3, BR_ROWS=64) | 0.167 | 0.623 | 1.878 | 7.460 | 29.850 |
| K3 32 rows (fwd_v3 default) | 0.203 | 0.774 | 2.336 | 9.254 | 37.127 |

## 2. Dense backward (forward outside the timer; O, L from K5_CuTe), N = 16384

| Kernel | d=64 ms | × SDPA | d=128 ms | × SDPA | worst rel. L2 of dQ,dK,dV (64 / 128) | worst max-rel (64 / 128) | extra MiB (64 / 128) |
|---|---|---|---|---|---|---|---|
| bwd v1 | 145.5 | 0.31× | 348.6 | 0.24× | 2.4e-06 / 2.5e-06 | 5.6e-06 / 5.6e-06 | 12.1 / 24.1 |
| bwd v2 | 91.31 | 0.49× | 361.7 | 0.23× | 2.4e-06 / 2.4e-06 | 6.5e-06 / 6.1e-06 | 12.1 / 24.1 |
| bwd v3 | 61.21 | 0.73× | 154.9 | 0.54× | 2.4e-06 / 2.4e-06 | 6.5e-06 / 6.1e-06 | 12.1 / 24.1 |
| bwd v4 (library) | 42.05 | 1.06× | 123.7 | 0.67× | 2.4e-06 / 2.4e-06 | 4.9e-06 / 5.2e-06 | 12.1 / 24.1 |
| PyTorch SDPA | 44.43 | 1.00× | 83.27 | 1.00× | 1.3e-06 / 1.4e-06 | 3.2e-06 / 3.4e-06 | 20.1 / 40.1 |
| explicit autograd | 65.14 | 0.68× | 87.04 | 0.96× | 1.1e-06 / 1.1e-06 | 1.6e-06 / 1.6e-06 | 3076.0 / 3080.0 |

**2. Dense backward (forward outside the timer; O, L from K5_CuTe) vs N, d = 64** (ms)

| Kernel | 1024 | 2048 | 4096 | 8192 | 16384 |
|---|---|---|---|---|---|
| bwd v1 | 0.804 | 2.363 | 9.249 | 36.593 | 145.5 |
| bwd v2 | 0.489 | 1.914 | 5.732 | 22.848 | 91.311 |
| bwd v3 | 0.326 | 1.255 | 3.799 | 15.177 | 61.211 |
| bwd v4 (library) | 0.231 | 0.888 | 2.663 | 10.515 | 42.050 |
| PyTorch SDPA | 0.328 | 1.059 | 3.110 | 11.342 | 44.427 |
| explicit autograd | 0.148 | 0.982 | 4.285 | 16.466 | 65.141 |

**2. Dense backward (forward outside the timer; O, L from K5_CuTe) vs N, d = 128** (ms)

| Kernel | 1024 | 2048 | 4096 | 8192 | 16384 |
|---|---|---|---|---|---|
| bwd v1 | 1.495 | 5.683 | 22.455 | 89.212 | 348.6 |
| bwd v2 | 1.461 | 5.792 | 23.099 | 92.106 | 361.7 |
| bwd v3 | 0.820 | 2.443 | 9.681 | 38.795 | 154.9 |
| bwd v4 (library) | 0.588 | 1.735 | 6.865 | 27.481 | 123.7 |
| PyTorch SDPA | 0.525 | 1.943 | 5.469 | 20.827 | 83.266 |
| explicit autograd | 0.235 | 1.340 | 5.299 | 20.769 | 87.043 |

## 3. Dense forward + backward, N = 16384

| Kernel | d=64 ms | × SDPA | d=128 ms | × SDPA | worst rel. L2 of dQ,dK,dV (64 / 128) | worst max-rel (64 / 128) | extra MiB (64 / 128) |
|---|---|---|---|---|---|---|---|
| K5_CuTe fwd + bwd v4 (attention()) | 51.33 | 1.14× | 141.8 | 0.75× | 2.4e-06 / 2.4e-06 | 4.9e-06 / 5.2e-06 | 16.1 / 32.1 |
| v4 fwd + bwd v4 | 55.37 | 1.06× | 161.6 | 0.65× | 2.4e-06 / 2.4e-06 | 5.6e-06 / 5.3e-06 | 16.1 / 32.1 |
| PyTorch SDPA fwd + bwd | 58.66 | 1.00× | 105.8 | 1.00× | 1.3e-06 / 1.4e-06 | 3.2e-06 / 3.7e-06 | 24.1 / 48.1 |

**3. Dense forward + backward vs N, d = 64** (ms)

| Kernel | 1024 | 2048 | 4096 | 8192 | 16384 |
|---|---|---|---|---|---|
| K5_CuTe fwd + bwd v4 (attention()) | 0.276 | 1.034 | 3.315 | 13.005 | 51.327 |
| v4 fwd + bwd v4 | 0.315 | 1.143 | 3.688 | 13.728 | 55.374 |
| PyTorch SDPA fwd + bwd | 0.371 | 1.260 | 3.784 | 14.599 | 58.664 |

**3. Dense forward + backward vs N, d = 128** (ms)

| Kernel | 1024 | 2048 | 4096 | 8192 | 16384 |
|---|---|---|---|---|---|
| K5_CuTe fwd + bwd v4 (attention()) | 0.716 | 2.152 | 8.103 | 32.209 | 141.8 |
| v4 fwd + bwd v4 | 0.782 | 2.520 | 9.231 | 37.044 | 161.6 |
| PyTorch SDPA fwd + bwd | 0.583 | 2.182 | 6.542 | 25.925 | 105.8 |

## 4. Block-sparse fwd, N = 4096, d = 64

Dense references (dense-forward section of the same run; its rounds agree to ~1%): K5_CuTe 0.551 ms, v4 1.018 ms. Speedups within ~5% of the ideal are at the ideal within measurement noise.

| Mask | kept | ideal × | sparse K5_CuTe ms | v4 sparse ms | PyTorch SDPA + mask ms | sparse K5 × dense K5 | v4 sparse × dense v4 | rel. L2 err (worst) | extra MiB |
|---|---|---|---|---|---|---|---|---|---|
| all blocks | 100.0% | 1.0× | 0.571 | 1.024 | 1.567 | 0.96× | 0.99× | sparse K5_CuTe: 5.5e-07; v4 sparse: 1.2e-06; PyTorch SDPA + mask: 9.1e-07 | sparse K5_CuTe: 3; v4 sparse: 1; PyTorch SDPA + mask: 65 |
| random 50% | 51.5% | 1.9× | 0.320 | 0.559 | 1.553 | 1.72× | 1.82× | sparse K5_CuTe: 5.2e-07; v4 sparse: 8.3e-07; PyTorch SDPA + mask: 8.7e-07 | sparse K5_CuTe: 3; v4 sparse: 1; PyTorch SDPA + mask: 65 |
| random 25% | 26.0% | 3.8× | 0.172 | 0.286 | 1.553 | 3.20× | 3.56× | sparse K5_CuTe: 5.0e-07; v4 sparse: 6.0e-07; PyTorch SDPA + mask: 8.3e-07 | sparse K5_CuTe: 3; v4 sparse: 1; PyTorch SDPA + mask: 65 |
| random 10% | 11.8% | 8.5× | 0.090 | 0.124 | 1.533 | 6.13× | 8.22× | sparse K5_CuTe: 4.8e-07; v4 sparse: 4.1e-07; PyTorch SDPA + mask: 7.9e-07 | sparse K5_CuTe: 3; v4 sparse: 1; PyTorch SDPA + mask: 65 |
| causal | 50.8% | 2.0× | 0.290 | 0.652 | 1.531 | 1.90× | 1.56× | sparse K5_CuTe: 4.7e-07; v4 sparse: 5.6e-07; PyTorch SDPA + mask: 7.9e-07 | sparse K5_CuTe: 3; v4 sparse: 1; PyTorch SDPA + mask: 65 |
| sliding window 2 | 4.6% | 21.7× | 0.041 | 0.056 | 1.531 | 13.44× | 18.27× | sparse K5_CuTe: 4.5e-07; v4 sparse: 2.9e-07; PyTorch SDPA + mask: 7.5e-07 | sparse K5_CuTe: 3; v4 sparse: 1; PyTorch SDPA + mask: 65 |

## 4. Block-sparse fwd, N = 4096, d = 128

Dense references (dense-forward section of the same run; its rounds agree to ~1%): K5_CuTe 1.212 ms, v4 2.318 ms. Speedups within ~5% of the ideal are at the ideal within measurement noise.

| Mask | kept | ideal × | sparse K5_CuTe ms | v4 sparse ms | PyTorch SDPA + mask ms | sparse K5 × dense K5 | v4 sparse × dense v4 | rel. L2 err (worst) | extra MiB |
|---|---|---|---|---|---|---|---|---|---|
| all blocks | 100.0% | 1.0× | 1.381 | 2.204 | 2.054 | 0.88× | 1.05× | sparse K5_CuTe: 8.5e-07; v4 sparse: 1.2e-06; PyTorch SDPA + mask: 9.5e-07 | sparse K5_CuTe: 2; v4 sparse: 2; PyTorch SDPA + mask: 66 |
| random 50% | 51.5% | 1.9× | 0.756 | 1.212 | 2.016 | 1.60× | 1.91× | sparse K5_CuTe: 8.1e-07; v4 sparse: 8.5e-07; PyTorch SDPA + mask: 8.9e-07 | sparse K5_CuTe: 2; v4 sparse: 2; PyTorch SDPA + mask: 66 |
| random 25% | 26.0% | 3.8× | 0.417 | 0.641 | 2.003 | 2.91× | 3.62× | sparse K5_CuTe: 7.8e-07; v4 sparse: 6.1e-07; PyTorch SDPA + mask: 8.6e-07 | sparse K5_CuTe: 2; v4 sparse: 2; PyTorch SDPA + mask: 66 |
| random 10% | 11.8% | 8.5× | 0.211 | 0.288 | 1.993 | 5.75× | 8.04× | sparse K5_CuTe: 7.5e-07; v4 sparse: 4.3e-07; PyTorch SDPA + mask: 8.2e-07 | sparse K5_CuTe: 2; v4 sparse: 2; PyTorch SDPA + mask: 66 |
| causal | 50.8% | 2.0× | 0.728 | 1.384 | 1.998 | 1.67× | 1.67× | sparse K5_CuTe: 7.4e-07; v4 sparse: 5.8e-07; PyTorch SDPA + mask: 8.5e-07 | sparse K5_CuTe: 2; v4 sparse: 2; PyTorch SDPA + mask: 66 |
| sliding window 2 | 4.6% | 21.7× | 0.076 | 0.108 | 1.995 | 16.04× | 21.37× | sparse K5_CuTe: 7.1e-07; v4 sparse: 3.2e-07; PyTorch SDPA + mask: 8.0e-07 | sparse K5_CuTe: 2; v4 sparse: 2; PyTorch SDPA + mask: 66 |

## 4. Block-sparse fwd, N = 8192, d = 64

Dense references (dense-forward section of the same run; its rounds agree to ~1%): K5_CuTe 2.256 ms, v4 3.195 ms. Speedups within ~5% of the ideal are at the ideal within measurement noise.

| Mask | kept | ideal × | sparse K5_CuTe ms | v4 sparse ms | PyTorch SDPA + mask ms | sparse K5 × dense K5 | v4 sparse × dense v4 | rel. L2 err (worst) | extra MiB |
|---|---|---|---|---|---|---|---|---|---|
| all blocks | 100.0% | 1.0× | 2.332 | 3.323 | 6.164 | 0.97× | 0.96× | sparse K5_CuTe: 6.4e-07; v4 sparse: 1.6e-06; PyTorch SDPA + mask: 9.5e-07 | sparse K5_CuTe: 2; v4 sparse: 2; PyTorch SDPA + mask: 258.0 |
| random 50% | 50.1% | 2.0× | 1.176 | 1.637 | 6.075 | 1.92× | 1.95× | sparse K5_CuTe: 5.8e-07; v4 sparse: 1.2e-06; PyTorch SDPA + mask: 8.9e-07 | sparse K5_CuTe: 2; v4 sparse: 2; PyTorch SDPA + mask: 258.0 |
| random 25% | 25.2% | 4.0× | 0.619 | 0.847 | 6.016 | 3.64× | 3.77× | sparse K5_CuTe: 5.4e-07; v4 sparse: 8.3e-07; PyTorch SDPA + mask: 8.5e-07 | sparse K5_CuTe: 2; v4 sparse: 2; PyTorch SDPA + mask: 258.0 |
| random 10% | 11.0% | 9.1× | 0.279 | 0.395 | 6.036 | 8.10× | 8.09× | sparse K5_CuTe: 5.1e-07; v4 sparse: 5.5e-07; PyTorch SDPA + mask: 8.2e-07 | sparse K5_CuTe: 2; v4 sparse: 2; PyTorch SDPA + mask: 258.0 |
| causal | 50.4% | 2.0× | 1.062 | 2.067 | 5.954 | 2.12× | 1.55× | sparse K5_CuTe: 5.2e-07; v4 sparse: 7.2e-07; PyTorch SDPA + mask: 8.3e-07 | sparse K5_CuTe: 2; v4 sparse: 2; PyTorch SDPA + mask: 258.0 |
| sliding window 2 | 2.3% | 42.9× | 0.062 | 0.084 | 5.950 | 36.15× | 38.04× | sparse K5_CuTe: 4.6e-07; v4 sparse: 3.0e-07; PyTorch SDPA + mask: 7.5e-07 | sparse K5_CuTe: 2; v4 sparse: 2; PyTorch SDPA + mask: 258.0 |

## 4. Block-sparse fwd, N = 8192, d = 128

Dense references (dense-forward section of the same run; its rounds agree to ~1%): K5_CuTe 4.748 ms, v4 9.232 ms. Speedups within ~5% of the ideal are at the ideal within measurement noise.

| Mask | kept | ideal × | sparse K5_CuTe ms | v4 sparse ms | PyTorch SDPA + mask ms | sparse K5 × dense K5 | v4 sparse × dense v4 | rel. L2 err (worst) | extra MiB |
|---|---|---|---|---|---|---|---|---|---|
| all blocks | 100.0% | 1.0× | 5.459 | 8.822 | 8.200 | 0.87× | 1.05× | sparse K5_CuTe: 8.8e-07; v4 sparse: 1.6e-06; PyTorch SDPA + mask: 9.7e-07 | sparse K5_CuTe: 4; v4 sparse: 4; PyTorch SDPA + mask: 260.0 |
| random 50% | 50.1% | 2.0× | 2.792 | 4.517 | 8.089 | 1.70× | 2.04× | sparse K5_CuTe: 8.4e-07; v4 sparse: 1.2e-06; PyTorch SDPA + mask: 9.2e-07 | sparse K5_CuTe: 4; v4 sparse: 4; PyTorch SDPA + mask: 260.0 |
| random 25% | 25.2% | 4.0× | 1.427 | 2.272 | 8.049 | 3.33× | 4.06× | sparse K5_CuTe: 8.1e-07; v4 sparse: 8.4e-07; PyTorch SDPA + mask: 8.8e-07 | sparse K5_CuTe: 4; v4 sparse: 4; PyTorch SDPA + mask: 260.0 |
| random 10% | 11.0% | 9.1× | 0.631 | 0.998 | 8.007 | 7.53× | 9.25× | sparse K5_CuTe: 7.9e-07; v4 sparse: 5.7e-07; PyTorch SDPA + mask: 8.5e-07 | sparse K5_CuTe: 4; v4 sparse: 4; PyTorch SDPA + mask: 260.0 |
| causal | 50.4% | 2.0× | 2.593 | 4.964 | 8.052 | 1.83× | 1.86× | sparse K5_CuTe: 7.7e-07; v4 sparse: 7.3e-07; PyTorch SDPA + mask: 8.4e-07 | sparse K5_CuTe: 4; v4 sparse: 4; PyTorch SDPA + mask: 260.0 |
| sliding window 2 | 2.3% | 42.9× | 0.146 | 0.211 | 7.944 | 32.43× | 43.67× | sparse K5_CuTe: 7.2e-07; v4 sparse: 3.2e-07; PyTorch SDPA + mask: 7.9e-07 | sparse K5_CuTe: 4; v4 sparse: 4; PyTorch SDPA + mask: 260.0 |

## 4. Block-sparse fwd, N = 16384, d = 64

Dense references (dense-forward section of the same run; its rounds agree to ~1%): K5_CuTe 8.980 ms, v4 12.647 ms. Speedups within ~5% of the ideal are at the ideal within measurement noise.

| Mask | kept | ideal × | sparse K5_CuTe ms | v4 sparse ms | PyTorch SDPA + mask ms | sparse K5 × dense K5 | v4 sparse × dense v4 | rel. L2 err (worst) | extra MiB |
|---|---|---|---|---|---|---|---|---|---|
| all blocks | 100.0% | 1.0× | 9.633 | 13.255 | 24.798 | 0.93× | 0.95× | sparse K5_CuTe: 7.4e-07; v4 sparse: 2.3e-06; PyTorch SDPA + mask: 1.0e-06 | sparse K5_CuTe: 4; v4 sparse: 4; PyTorch SDPA + mask: 1028.0 |
| random 50% | 50.2% | 2.0× | 4.559 | 7.454 | 24.503 | 1.97× | 1.70× | sparse K5_CuTe: 6.4e-07; v4 sparse: 1.6e-06; PyTorch SDPA + mask: 9.5e-07 | sparse K5_CuTe: 4; v4 sparse: 4; PyTorch SDPA + mask: 1028.0 |
| random 25% | 25.0% | 4.0× | 2.234 | 3.716 | 24.367 | 4.02× | 3.40× | sparse K5_CuTe: 5.8e-07; v4 sparse: 1.2e-06; PyTorch SDPA + mask: 8.9e-07 | sparse K5_CuTe: 4; v4 sparse: 4; PyTorch SDPA + mask: 1028.0 |
| random 10% | 10.3% | 9.7× | 0.944 | 1.295 | 24.370 | 9.52× | 9.76× | sparse K5_CuTe: 5.3e-07; v4 sparse: 7.5e-07; PyTorch SDPA + mask: 8.4e-07 | sparse K5_CuTe: 4; v4 sparse: 4; PyTorch SDPA + mask: 1028.0 |
| causal | 50.2% | 2.0× | 4.233 | 8.145 | 24.379 | 2.12× | 1.55× | sparse K5_CuTe: 5.2e-07; v4 sparse: 9.4e-07; PyTorch SDPA + mask: 8.2e-07 | sparse K5_CuTe: 4; v4 sparse: 4; PyTorch SDPA + mask: 1028.0 |
| sliding window 2 | 1.2% | 85.5× | 0.115 | 0.161 | 24.135 | 78.29× | 78.65× | sparse K5_CuTe: 4.6e-07; v4 sparse: 3.0e-07; PyTorch SDPA + mask: 7.5e-07 | sparse K5_CuTe: 4; v4 sparse: 4; PyTorch SDPA + mask: 1028.0 |

## 4. Block-sparse fwd, N = 16384, d = 128

Dense references (dense-forward section of the same run; its rounds agree to ~1%): K5_CuTe 18.549 ms, v4 37.045 ms. Speedups within ~5% of the ideal are at the ideal within measurement noise.

| Mask | kept | ideal × | sparse K5_CuTe ms | v4 sparse ms | PyTorch SDPA + mask ms | sparse K5 × dense K5 | v4 sparse × dense v4 | rel. L2 err (worst) | extra MiB |
|---|---|---|---|---|---|---|---|---|---|
| all blocks | 100.0% | 1.0× | 22.250 | 35.707 | 32.631 | 0.83× | 1.04× | sparse K5_CuTe: 9.6e-07; v4 sparse: 2.3e-06; PyTorch SDPA + mask: 1.1e-06 | sparse K5_CuTe: 8; v4 sparse: 8; PyTorch SDPA + mask: 1032.0 |
| random 50% | 50.2% | 2.0× | 12.270 | 18.006 | 32.265 | 1.51× | 2.06× | sparse K5_CuTe: 8.8e-07; v4 sparse: 1.6e-06; PyTorch SDPA + mask: 9.7e-07 | sparse K5_CuTe: 8; v4 sparse: 8; PyTorch SDPA + mask: 1032.0 |
| random 25% | 25.0% | 4.0× | 6.120 | 9.323 | 31.966 | 3.03× | 3.97× | sparse K5_CuTe: 8.4e-07; v4 sparse: 1.2e-06; PyTorch SDPA + mask: 9.1e-07 | sparse K5_CuTe: 8; v4 sparse: 8; PyTorch SDPA + mask: 1032.0 |
| random 10% | 10.3% | 9.7× | 2.255 | 4.019 | 31.927 | 8.23× | 9.22× | sparse K5_CuTe: 8.0e-07; v4 sparse: 7.6e-07; PyTorch SDPA + mask: 8.7e-07 | sparse K5_CuTe: 8; v4 sparse: 8; PyTorch SDPA + mask: 1032.0 |
| causal | 50.2% | 2.0× | 11.954 | 18.488 | 32.202 | 1.55× | 2.00× | sparse K5_CuTe: 7.8e-07; v4 sparse: 9.6e-07; PyTorch SDPA + mask: 8.7e-07 | sparse K5_CuTe: 8; v4 sparse: 8; PyTorch SDPA + mask: 1032.0 |
| sliding window 2 | 1.2% | 85.5× | 0.312 | 0.465 | 31.849 | 59.49× | 79.60× | sparse K5_CuTe: 7.0e-07; v4 sparse: 3.2e-07; PyTorch SDPA + mask: 7.9e-07 | sparse K5_CuTe: 8; v4 sparse: 8; PyTorch SDPA + mask: 1032.0 |

## 5. Block-sparse bwd, N = 4096, d = 64

| Mask | kept | ideal × | v4 sparse bwd ms | PyTorch SDPA + mask ms | explicit masked autograd ms | rel. L2 err (worst) | extra MiB |
|---|---|---|---|---|---|---|---|
| all blocks | 100.0% | 1.0× | 2.813 | 3.318 | 5.669 | v4 sparse bwd: 1.3e-06; PyTorch SDPA + mask: 1.2e-06; explicit masked autograd: 5.8e-07 | v4 sparse bwd: 3; PyTorch SDPA + mask: 6; explicit masked autograd: 193.0 |
| random 50% | 51.5% | 1.9× | 1.629 | 3.310 | 5.659 | v4 sparse bwd: 1.0e-06; PyTorch SDPA + mask: 1.2e-06; explicit masked autograd: 4.8e-07 | v4 sparse bwd: 3; PyTorch SDPA + mask: 6; explicit masked autograd: 193.0 |
| random 25% | 26.0% | 3.8× | 0.826 | 3.325 | 5.654 | v4 sparse bwd: 8.0e-07; PyTorch SDPA + mask: 1.1e-06; explicit masked autograd: 4.2e-07 | v4 sparse bwd: 3; PyTorch SDPA + mask: 6; explicit masked autograd: 193.0 |
| random 10% | 11.8% | 8.5× | 0.402 | 3.322 | 5.654 | v4 sparse bwd: 6.5e-07; PyTorch SDPA + mask: 1.1e-06; explicit masked autograd: 3.7e-07 | v4 sparse bwd: 3; PyTorch SDPA + mask: 6; explicit masked autograd: 193.0 |
| causal | 50.8% | 2.0× | 1.516 | 3.312 | 5.663 | v4 sparse bwd: 1.5e-06; PyTorch SDPA + mask: 1.1e-06; explicit masked autograd: 4.6e-07 | v4 sparse bwd: 3; PyTorch SDPA + mask: 6; explicit masked autograd: 193.0 |
| sliding window 2 | 4.6% | 21.7× | 0.147 | 3.314 | 5.657 | v4 sparse bwd: 5.4e-07; PyTorch SDPA + mask: 1.0e-06; explicit masked autograd: 3.8e-07 | v4 sparse bwd: 3; PyTorch SDPA + mask: 6; explicit masked autograd: 193.0 |

## 5. Block-sparse bwd, N = 4096, d = 128

| Mask | kept | ideal × | v4 sparse bwd ms | PyTorch SDPA + mask ms | explicit masked autograd ms | rel. L2 err (worst) | extra MiB |
|---|---|---|---|---|---|---|---|
| all blocks | 100.0% | 1.0× | 7.532 | 5.705 | 6.658 | v4 sparse bwd: 1.3e-06; PyTorch SDPA + mask: 1.2e-06; explicit masked autograd: 8.1e-07 | v4 sparse bwd: 6; PyTorch SDPA + mask: 10; explicit masked autograd: 194.0 |
| random 50% | 51.5% | 1.9× | 3.950 | 5.692 | 6.600 | v4 sparse bwd: 1.1e-06; PyTorch SDPA + mask: 1.2e-06; explicit masked autograd: 6.6e-07 | v4 sparse bwd: 6; PyTorch SDPA + mask: 10; explicit masked autograd: 194.0 |
| random 25% | 26.0% | 3.8× | 2.081 | 5.704 | 6.559 | v4 sparse bwd: 8.4e-07; PyTorch SDPA + mask: 1.2e-06; explicit masked autograd: 5.7e-07 | v4 sparse bwd: 6; PyTorch SDPA + mask: 10; explicit masked autograd: 194.0 |
| random 10% | 11.8% | 8.5× | 0.995 | 5.703 | 6.522 | v4 sparse bwd: 7.3e-07; PyTorch SDPA + mask: 1.1e-06; explicit masked autograd: 5.0e-07 | v4 sparse bwd: 6; PyTorch SDPA + mask: 10; explicit masked autograd: 194.0 |
| causal | 50.8% | 2.0× | 3.748 | 5.703 | 6.578 | v4 sparse bwd: 1.6e-06; PyTorch SDPA + mask: 1.2e-06; explicit masked autograd: 6.1e-07 | v4 sparse bwd: 6; PyTorch SDPA + mask: 10; explicit masked autograd: 194.0 |
| sliding window 2 | 4.6% | 21.7× | 0.384 | 5.685 | 6.482 | v4 sparse bwd: 6.4e-07; PyTorch SDPA + mask: 1.1e-06; explicit masked autograd: 4.7e-07 | v4 sparse bwd: 6; PyTorch SDPA + mask: 10; explicit masked autograd: 194.0 |

## 5. Block-sparse bwd, N = 8192, d = 64

| Mask | kept | ideal × | v4 sparse bwd ms | PyTorch SDPA + mask ms | explicit masked autograd ms | rel. L2 err (worst) | extra MiB |
|---|---|---|---|---|---|---|---|
| all blocks | 100.0% | 1.0× | 10.925 | 12.157 | 22.052 | v4 sparse bwd: 1.7e-06; PyTorch SDPA + mask: 1.2e-06; explicit masked autograd: 9.0e-07 | v4 sparse bwd: 6; PyTorch SDPA + mask: 10; explicit masked autograd: 770.0 |
| random 50% | 50.1% | 2.0× | 5.822 | 12.153 | 22.024 | v4 sparse bwd: 1.3e-06; PyTorch SDPA + mask: 1.2e-06; explicit masked autograd: 6.8e-07 | v4 sparse bwd: 6; PyTorch SDPA + mask: 10; explicit masked autograd: 770.0 |
| random 25% | 25.2% | 4.0× | 3.013 | 12.154 | 22.018 | v4 sparse bwd: 1.0e-06; PyTorch SDPA + mask: 1.2e-06; explicit masked autograd: 5.4e-07 | v4 sparse bwd: 6; PyTorch SDPA + mask: 10; explicit masked autograd: 770.0 |
| random 10% | 11.0% | 9.1× | 1.404 | 12.150 | 22.026 | v4 sparse bwd: 7.4e-07; PyTorch SDPA + mask: 1.1e-06; explicit masked autograd: 4.4e-07 | v4 sparse bwd: 6; PyTorch SDPA + mask: 10; explicit masked autograd: 770.0 |
| causal | 50.4% | 2.0× | 5.550 | 12.158 | 22.031 | v4 sparse bwd: 2.1e-06; PyTorch SDPA + mask: 1.2e-06; explicit masked autograd: 6.2e-07 | v4 sparse bwd: 6; PyTorch SDPA + mask: 10; explicit masked autograd: 770.0 |
| sliding window 2 | 2.3% | 42.9× | 0.292 | 12.165 | 22.017 | v4 sparse bwd: 5.3e-07; PyTorch SDPA + mask: 1.0e-06; explicit masked autograd: 3.8e-07 | v4 sparse bwd: 6; PyTorch SDPA + mask: 10; explicit masked autograd: 770.0 |

## 5. Block-sparse bwd, N = 8192, d = 128

| Mask | kept | ideal × | v4 sparse bwd ms | PyTorch SDPA + mask ms | explicit masked autograd ms | rel. L2 err (worst) | extra MiB |
|---|---|---|---|---|---|---|---|
| all blocks | 100.0% | 1.0× | 30.183 | 21.861 | 26.208 | v4 sparse bwd: 1.8e-06; PyTorch SDPA + mask: 1.3e-06; explicit masked autograd: 9.4e-07 | v4 sparse bwd: 12; PyTorch SDPA + mask: 20; explicit masked autograd: 772.0 |
| random 50% | 50.1% | 2.0× | 15.240 | 21.653 | 25.767 | v4 sparse bwd: 1.3e-06; PyTorch SDPA + mask: 1.2e-06; explicit masked autograd: 7.5e-07 | v4 sparse bwd: 12; PyTorch SDPA + mask: 20; explicit masked autograd: 772.0 |
| random 25% | 25.2% | 4.0× | 7.813 | 21.670 | 25.536 | v4 sparse bwd: 1.1e-06; PyTorch SDPA + mask: 1.2e-06; explicit masked autograd: 6.2e-07 | v4 sparse bwd: 12; PyTorch SDPA + mask: 20; explicit masked autograd: 772.0 |
| random 10% | 11.0% | 9.1× | 3.517 | 21.698 | 25.377 | v4 sparse bwd: 8.1e-07; PyTorch SDPA + mask: 1.2e-06; explicit masked autograd: 5.3e-07 | v4 sparse bwd: 12; PyTorch SDPA + mask: 20; explicit masked autograd: 772.0 |
| causal | 50.4% | 2.0× | 14.809 | 21.673 | 25.703 | v4 sparse bwd: 2.2e-06; PyTorch SDPA + mask: 1.2e-06; explicit masked autograd: 9.5e-07 | v4 sparse bwd: 12; PyTorch SDPA + mask: 20; explicit masked autograd: 772.0 |
| sliding window 2 | 2.3% | 42.9× | 0.849 | 21.674 | 25.209 | v4 sparse bwd: 6.3e-07; PyTorch SDPA + mask: 1.1e-06; explicit masked autograd: 4.8e-07 | v4 sparse bwd: 12; PyTorch SDPA + mask: 20; explicit masked autograd: 772.0 |

## 5. Block-sparse bwd, N = 16384, d = 64

| Mask | kept | ideal × | v4 sparse bwd ms | PyTorch SDPA + mask ms | explicit masked autograd ms | rel. L2 err (worst) | extra MiB |
|---|---|---|---|---|---|---|---|
| all blocks | 100.0% | 1.0× | 43.363 | 47.496 | 87.302 | v4 sparse bwd: 2.4e-06; PyTorch SDPA + mask: 1.3e-06; explicit masked autograd: 1.1e-06 | v4 sparse bwd: 12; PyTorch SDPA + mask: 20; explicit masked autograd: 3076.0 |
| random 50% | 50.2% | 2.0× | 22.056 | 47.469 | 87.208 | v4 sparse bwd: 1.8e-06; PyTorch SDPA + mask: 1.2e-06; explicit masked autograd: 8.1e-07 | v4 sparse bwd: 12; PyTorch SDPA + mask: 20; explicit masked autograd: 3076.0 |
| random 25% | 25.0% | 4.0× | 11.286 | 47.527 | 87.141 | v4 sparse bwd: 1.3e-06; PyTorch SDPA + mask: 1.2e-06; explicit masked autograd: 6.3e-07 | v4 sparse bwd: 12; PyTorch SDPA + mask: 20; explicit masked autograd: 3076.0 |
| random 10% | 10.3% | 9.7× | 4.787 | 47.519 | 87.276 | v4 sparse bwd: 9.3e-07; PyTorch SDPA + mask: 1.1e-06; explicit masked autograd: 4.9e-07 | v4 sparse bwd: 12; PyTorch SDPA + mask: 20; explicit masked autograd: 3076.0 |
| causal | 50.2% | 2.0× | 21.300 | 47.535 | 87.231 | v4 sparse bwd: 3.0e-06; PyTorch SDPA + mask: 1.2e-06; explicit masked autograd: 1.3e-06 | v4 sparse bwd: 12; PyTorch SDPA + mask: 20; explicit masked autograd: 3076.0 |
| sliding window 2 | 1.2% | 85.5× | 0.642 | 47.515 | 87.211 | v4 sparse bwd: 5.4e-07; PyTorch SDPA + mask: 1.0e-06; explicit masked autograd: 3.9e-07 | v4 sparse bwd: 12; PyTorch SDPA + mask: 20; explicit masked autograd: 3076.0 |

## 5. Block-sparse bwd, N = 16384, d = 128

| Mask | kept | ideal × | v4 sparse bwd ms | PyTorch SDPA + mask ms | explicit masked autograd ms | rel. L2 err (worst) | extra MiB |
|---|---|---|---|---|---|---|---|
| all blocks | 100.0% | 1.0× | 138.3 | 86.769 | 105.2 | v4 sparse bwd: 2.4e-06; PyTorch SDPA + mask: 1.4e-06; explicit masked autograd: 1.1e-06 | v4 sparse bwd: 24; PyTorch SDPA + mask: 40; explicit masked autograd: 3080.0 |
| random 50% | 50.2% | 2.0× | 60.489 | 86.172 | 105.3 | v4 sparse bwd: 1.8e-06; PyTorch SDPA + mask: 1.3e-06; explicit masked autograd: 8.7e-07 | v4 sparse bwd: 24; PyTorch SDPA + mask: 40; explicit masked autograd: 3080.0 |
| random 25% | 25.0% | 4.0× | 30.147 | 85.972 | 103.9 | v4 sparse bwd: 1.3e-06; PyTorch SDPA + mask: 1.2e-06; explicit masked autograd: 7.0e-07 | v4 sparse bwd: 24; PyTorch SDPA + mask: 40; explicit masked autograd: 3080.0 |
| random 10% | 10.3% | 9.7× | 12.796 | 85.920 | 102.5 | v4 sparse bwd: 9.8e-07; PyTorch SDPA + mask: 1.2e-06; explicit masked autograd: 5.8e-07 | v4 sparse bwd: 24; PyTorch SDPA + mask: 40; explicit masked autograd: 3080.0 |
| causal | 50.2% | 2.0× | 59.416 | 85.969 | 104.6 | v4 sparse bwd: 3.0e-06; PyTorch SDPA + mask: 1.2e-06; explicit masked autograd: 1.3e-06 | v4 sparse bwd: 24; PyTorch SDPA + mask: 40; explicit masked autograd: 3080.0 |
| sliding window 2 | 1.2% | 85.5× | 1.814 | 85.593 | 100.9 | v4 sparse bwd: 6.4e-07; PyTorch SDPA + mask: 1.1e-06; explicit masked autograd: 4.8e-07 | v4 sparse bwd: 24; PyTorch SDPA + mask: 40; explicit masked autograd: 3080.0 |

## 6. Block-sparse e2e, N = 4096, d = 64

| Mask | kept | ideal × | sparse K5_CuTe fwd + v4 sparse bwd (attention()) ms | v4 sparse fwd + bwd ms | PyTorch SDPA + mask fwd + bwd ms | rel. L2 err (worst) | extra MiB |
|---|---|---|---|---|---|---|---|
| all blocks | 100.0% | 1.0× | 3.370 | 3.773 | 4.589 | sparse K5_CuTe fwd + v4 sparse bwd: 1.3e-06; v4 sparse fwd + bwd: 1.3e-06; PyTorch SDPA + mask fwd + bwd: 1.2e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 4; v4 sparse fwd + bwd: 4; PyTorch SDPA + mask fwd + bwd: 71 |
| random 50% | 51.5% | 1.9× | 1.897 | 2.116 | 4.557 | sparse K5_CuTe fwd + v4 sparse bwd: 1.0e-06; v4 sparse fwd + bwd: 9.5e-07; PyTorch SDPA + mask fwd + bwd: 1.2e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 4; v4 sparse fwd + bwd: 4; PyTorch SDPA + mask fwd + bwd: 71 |
| random 25% | 26.0% | 3.8× | 0.950 | 1.064 | 4.554 | sparse K5_CuTe fwd + v4 sparse bwd: 8.0e-07; v4 sparse fwd + bwd: 6.9e-07; PyTorch SDPA + mask fwd + bwd: 1.1e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 4; v4 sparse fwd + bwd: 4; PyTorch SDPA + mask fwd + bwd: 71 |
| random 10% | 11.8% | 8.5× | 0.471 | 0.506 | 4.554 | sparse K5_CuTe fwd + v4 sparse bwd: 6.5e-07; v4 sparse fwd + bwd: 5.3e-07; PyTorch SDPA + mask fwd + bwd: 1.1e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 4; v4 sparse fwd + bwd: 4; PyTorch SDPA + mask fwd + bwd: 71 |
| causal | 50.8% | 2.0× | 1.764 | 2.126 | 4.557 | sparse K5_CuTe fwd + v4 sparse bwd: 1.5e-06; v4 sparse fwd + bwd: 1.5e-06; PyTorch SDPA + mask fwd + bwd: 1.1e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 4; v4 sparse fwd + bwd: 4; PyTorch SDPA + mask fwd + bwd: 71 |
| sliding window 2 | 4.6% | 21.7× | 0.178 | 0.194 | 4.552 | sparse K5_CuTe fwd + v4 sparse bwd: 5.4e-07; v4 sparse fwd + bwd: 3.8e-07; PyTorch SDPA + mask fwd + bwd: 1.0e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 4; v4 sparse fwd + bwd: 4; PyTorch SDPA + mask fwd + bwd: 71 |

## 6. Block-sparse e2e, N = 4096, d = 128

| Mask | kept | ideal × | sparse K5_CuTe fwd + v4 sparse bwd (attention()) ms | v4 sparse fwd + bwd ms | PyTorch SDPA + mask fwd + bwd ms | rel. L2 err (worst) | extra MiB |
|---|---|---|---|---|---|---|---|
| all blocks | 100.0% | 1.0× | 8.938 | 9.661 | 7.428 | sparse K5_CuTe fwd + v4 sparse bwd: 1.3e-06; v4 sparse fwd + bwd: 1.3e-06; PyTorch SDPA + mask fwd + bwd: 1.2e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 8; v4 sparse fwd + bwd: 8; PyTorch SDPA + mask fwd + bwd: 76 |
| random 50% | 51.5% | 1.9× | 4.789 | 5.125 | 7.411 | sparse K5_CuTe fwd + v4 sparse bwd: 1.1e-06; v4 sparse fwd + bwd: 9.5e-07; PyTorch SDPA + mask fwd + bwd: 1.2e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 8; v4 sparse fwd + bwd: 8; PyTorch SDPA + mask fwd + bwd: 76 |
| random 25% | 26.0% | 3.8× | 2.607 | 2.692 | 7.410 | sparse K5_CuTe fwd + v4 sparse bwd: 8.4e-07; v4 sparse fwd + bwd: 7.1e-07; PyTorch SDPA + mask fwd + bwd: 1.2e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 8; v4 sparse fwd + bwd: 8; PyTorch SDPA + mask fwd + bwd: 76 |
| random 10% | 11.8% | 8.5× | 1.249 | 1.275 | 7.409 | sparse K5_CuTe fwd + v4 sparse bwd: 7.3e-07; v4 sparse fwd + bwd: 5.5e-07; PyTorch SDPA + mask fwd + bwd: 1.1e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 8; v4 sparse fwd + bwd: 8; PyTorch SDPA + mask fwd + bwd: 76 |
| causal | 50.8% | 2.0× | 4.577 | 5.097 | 7.407 | sparse K5_CuTe fwd + v4 sparse bwd: 1.6e-06; v4 sparse fwd + bwd: 1.5e-06; PyTorch SDPA + mask fwd + bwd: 1.2e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 8; v4 sparse fwd + bwd: 8; PyTorch SDPA + mask fwd + bwd: 76 |
| sliding window 2 | 4.6% | 21.7× | 0.469 | 0.503 | 7.415 | sparse K5_CuTe fwd + v4 sparse bwd: 6.4e-07; v4 sparse fwd + bwd: 4.2e-07; PyTorch SDPA + mask fwd + bwd: 1.1e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 8; v4 sparse fwd + bwd: 8; PyTorch SDPA + mask fwd + bwd: 76 |

## 6. Block-sparse e2e, N = 8192, d = 64

| Mask | kept | ideal × | sparse K5_CuTe fwd + v4 sparse bwd (attention()) ms | v4 sparse fwd + bwd ms | PyTorch SDPA + mask fwd + bwd ms | rel. L2 err (worst) | extra MiB |
|---|---|---|---|---|---|---|---|
| all blocks | 100.0% | 1.0× | 13.269 | 14.024 | 18.157 | sparse K5_CuTe fwd + v4 sparse bwd: 1.7e-06; v4 sparse fwd + bwd: 1.7e-06; PyTorch SDPA + mask fwd + bwd: 1.2e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 8; v4 sparse fwd + bwd: 8; PyTorch SDPA + mask fwd + bwd: 268.1 |
| random 50% | 50.1% | 2.0× | 6.818 | 7.289 | 17.710 | sparse K5_CuTe fwd + v4 sparse bwd: 1.3e-06; v4 sparse fwd + bwd: 1.2e-06; PyTorch SDPA + mask fwd + bwd: 1.2e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 8; v4 sparse fwd + bwd: 8; PyTorch SDPA + mask fwd + bwd: 268.1 |
| random 25% | 25.2% | 4.0× | 3.464 | 3.727 | 17.652 | sparse K5_CuTe fwd + v4 sparse bwd: 1.0e-06; v4 sparse fwd + bwd: 9.3e-07; PyTorch SDPA + mask fwd + bwd: 1.2e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 8; v4 sparse fwd + bwd: 8; PyTorch SDPA + mask fwd + bwd: 268.1 |
| random 10% | 11.0% | 9.1× | 1.565 | 1.691 | 17.649 | sparse K5_CuTe fwd + v4 sparse bwd: 7.4e-07; v4 sparse fwd + bwd: 6.4e-07; PyTorch SDPA + mask fwd + bwd: 1.1e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 8; v4 sparse fwd + bwd: 8; PyTorch SDPA + mask fwd + bwd: 268.1 |
| causal | 50.4% | 2.0× | 6.521 | 7.384 | 17.710 | sparse K5_CuTe fwd + v4 sparse bwd: 2.1e-06; v4 sparse fwd + bwd: 2.1e-06; PyTorch SDPA + mask fwd + bwd: 1.2e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 8; v4 sparse fwd + bwd: 8; PyTorch SDPA + mask fwd + bwd: 268.1 |
| sliding window 2 | 2.3% | 42.9× | 0.331 | 0.352 | 17.613 | sparse K5_CuTe fwd + v4 sparse bwd: 5.3e-07; v4 sparse fwd + bwd: 3.8e-07; PyTorch SDPA + mask fwd + bwd: 1.0e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 8; v4 sparse fwd + bwd: 8; PyTorch SDPA + mask fwd + bwd: 268.1 |

## 6. Block-sparse e2e, N = 8192, d = 128

| Mask | kept | ideal × | sparse K5_CuTe fwd + v4 sparse bwd (attention()) ms | v4 sparse fwd + bwd ms | PyTorch SDPA + mask fwd + bwd ms | rel. L2 err (worst) | extra MiB |
|---|---|---|---|---|---|---|---|
| all blocks | 100.0% | 1.0× | 35.606 | 39.090 | 29.912 | sparse K5_CuTe fwd + v4 sparse bwd: 1.8e-06; v4 sparse fwd + bwd: 1.7e-06; PyTorch SDPA + mask fwd + bwd: 1.3e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 16; v4 sparse fwd + bwd: 16; PyTorch SDPA + mask fwd + bwd: 280.1 |
| random 50% | 50.1% | 2.0× | 18.033 | 19.641 | 29.528 | sparse K5_CuTe fwd + v4 sparse bwd: 1.3e-06; v4 sparse fwd + bwd: 1.3e-06; PyTorch SDPA + mask fwd + bwd: 1.2e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 16; v4 sparse fwd + bwd: 16; PyTorch SDPA + mask fwd + bwd: 280.1 |
| random 25% | 25.2% | 4.0× | 9.315 | 9.999 | 29.367 | sparse K5_CuTe fwd + v4 sparse bwd: 1.1e-06; v4 sparse fwd + bwd: 9.4e-07; PyTorch SDPA + mask fwd + bwd: 1.2e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 16; v4 sparse fwd + bwd: 16; PyTorch SDPA + mask fwd + bwd: 280.1 |
| random 10% | 11.0% | 9.1× | 4.234 | 4.446 | 29.326 | sparse K5_CuTe fwd + v4 sparse bwd: 8.1e-07; v4 sparse fwd + bwd: 6.6e-07; PyTorch SDPA + mask fwd + bwd: 1.2e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 16; v4 sparse fwd + bwd: 16; PyTorch SDPA + mask fwd + bwd: 280.1 |
| causal | 50.4% | 2.0× | 17.660 | 19.624 | 29.711 | sparse K5_CuTe fwd + v4 sparse bwd: 2.2e-06; v4 sparse fwd + bwd: 2.1e-06; PyTorch SDPA + mask fwd + bwd: 1.2e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 16; v4 sparse fwd + bwd: 16; PyTorch SDPA + mask fwd + bwd: 280.1 |
| sliding window 2 | 2.3% | 42.9× | 1.008 | 1.076 | 29.348 | sparse K5_CuTe fwd + v4 sparse bwd: 6.3e-07; v4 sparse fwd + bwd: 4.2e-07; PyTorch SDPA + mask fwd + bwd: 1.1e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 16; v4 sparse fwd + bwd: 16; PyTorch SDPA + mask fwd + bwd: 280.1 |

## 6. Block-sparse e2e, N = 16384, d = 64

| Mask | kept | ideal × | sparse K5_CuTe fwd + v4 sparse bwd (attention()) ms | v4 sparse fwd + bwd ms | PyTorch SDPA + mask fwd + bwd ms | rel. L2 err (worst) | extra MiB |
|---|---|---|---|---|---|---|---|
| all blocks | 100.0% | 1.0× | 53.203 | 56.865 | 73.261 | sparse K5_CuTe fwd + v4 sparse bwd: 2.4e-06; v4 sparse fwd + bwd: 2.4e-06; PyTorch SDPA + mask fwd + bwd: 1.3e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 16; v4 sparse fwd + bwd: 16; PyTorch SDPA + mask fwd + bwd: 1048.1 |
| random 50% | 50.2% | 2.0× | 26.869 | 28.749 | 72.454 | sparse K5_CuTe fwd + v4 sparse bwd: 1.8e-06; v4 sparse fwd + bwd: 1.7e-06; PyTorch SDPA + mask fwd + bwd: 1.2e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 16; v4 sparse fwd + bwd: 16; PyTorch SDPA + mask fwd + bwd: 1048.1 |
| random 25% | 25.0% | 4.0× | 13.546 | 14.426 | 72.001 | sparse K5_CuTe fwd + v4 sparse bwd: 1.3e-06; v4 sparse fwd + bwd: 1.2e-06; PyTorch SDPA + mask fwd + bwd: 1.2e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 16; v4 sparse fwd + bwd: 16; PyTorch SDPA + mask fwd + bwd: 1048.1 |
| random 10% | 10.3% | 9.7× | 5.673 | 6.014 | 71.501 | sparse K5_CuTe fwd + v4 sparse bwd: 9.3e-07; v4 sparse fwd + bwd: 8.5e-07; PyTorch SDPA + mask fwd + bwd: 1.1e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 16; v4 sparse fwd + bwd: 16; PyTorch SDPA + mask fwd + bwd: 1048.1 |
| causal | 50.2% | 2.0× | 26.108 | 28.762 | 72.876 | sparse K5_CuTe fwd + v4 sparse bwd: 3.0e-06; v4 sparse fwd + bwd: 3.0e-06; PyTorch SDPA + mask fwd + bwd: 1.2e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 16; v4 sparse fwd + bwd: 16; PyTorch SDPA + mask fwd + bwd: 1048.1 |
| sliding window 2 | 1.2% | 85.5× | 0.686 | 0.746 | 71.140 | sparse K5_CuTe fwd + v4 sparse bwd: 5.4e-07; v4 sparse fwd + bwd: 3.8e-07; PyTorch SDPA + mask fwd + bwd: 1.0e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 16; v4 sparse fwd + bwd: 16; PyTorch SDPA + mask fwd + bwd: 1048.1 |

## 6. Block-sparse e2e, N = 16384, d = 128

| Mask | kept | ideal × | sparse K5_CuTe fwd + v4 sparse bwd (attention()) ms | v4 sparse fwd + bwd ms | PyTorch SDPA + mask fwd + bwd ms | rel. L2 err (worst) | extra MiB |
|---|---|---|---|---|---|---|---|
| all blocks | 100.0% | 1.0× | 156.3 | 170.5 | 119.6 | sparse K5_CuTe fwd + v4 sparse bwd: 2.4e-06; v4 sparse fwd + bwd: 2.4e-06; PyTorch SDPA + mask fwd + bwd: 1.4e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 32; v4 sparse fwd + bwd: 32; PyTorch SDPA + mask fwd + bwd: 1072.1 |
| random 50% | 50.2% | 2.0× | 71.940 | 78.884 | 118.9 | sparse K5_CuTe fwd + v4 sparse bwd: 1.8e-06; v4 sparse fwd + bwd: 1.7e-06; PyTorch SDPA + mask fwd + bwd: 1.3e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 32; v4 sparse fwd + bwd: 32; PyTorch SDPA + mask fwd + bwd: 1072.1 |
| random 25% | 25.0% | 4.0× | 35.833 | 39.185 | 118.6 | sparse K5_CuTe fwd + v4 sparse bwd: 1.3e-06; v4 sparse fwd + bwd: 1.3e-06; PyTorch SDPA + mask fwd + bwd: 1.2e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 32; v4 sparse fwd + bwd: 32; PyTorch SDPA + mask fwd + bwd: 1072.1 |
| random 10% | 10.3% | 9.7× | 15.179 | 16.320 | 118.9 | sparse K5_CuTe fwd + v4 sparse bwd: 9.8e-07; v4 sparse fwd + bwd: 8.6e-07; PyTorch SDPA + mask fwd + bwd: 1.2e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 32; v4 sparse fwd + bwd: 32; PyTorch SDPA + mask fwd + bwd: 1072.1 |
| causal | 50.2% | 2.0× | 70.270 | 78.056 | 119.2 | sparse K5_CuTe fwd + v4 sparse bwd: 3.0e-06; v4 sparse fwd + bwd: 3.0e-06; PyTorch SDPA + mask fwd + bwd: 1.2e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 32; v4 sparse fwd + bwd: 32; PyTorch SDPA + mask fwd + bwd: 1072.1 |
| sliding window 2 | 1.2% | 85.5× | 2.066 | 2.250 | 118.1 | sparse K5_CuTe fwd + v4 sparse bwd: 6.4e-07; v4 sparse fwd + bwd: 4.2e-07; PyTorch SDPA + mask fwd + bwd: 1.1e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 32; v4 sparse fwd + bwd: 32; PyTorch SDPA + mask fwd + bwd: 1072.1 |

**Input range, sparse forward, V × 1e6 (N = 4096, random 25%)**

| d | Kernel | rel. L2 | non-finite |
|---|---|---|---|
| 64 | sparse K5_CuTe | 5.033e-07 | 0 |
| 64 | v4 sparse | 5.994e-07 | 0 |
| 64 | PyTorch SDPA + mask | 8.319e-07 | 0 |
| 128 | sparse K5_CuTe | 7.764e-07 | 0 |
| 128 | v4 sparse | 6.148e-07 | 0 |
| 128 | PyTorch SDPA + mask | 8.570e-07 | 0 |

**Block-list build time (excluded above)**: N=4096 all blocks block_lists 0.109 ms; N=4096 random 10% block_lists 0.102 ms; N=8192 all blocks block_lists 0.115 ms; N=8192 random 10% block_lists 0.103 ms; N=16384 all blocks block_lists 0.128 ms; N=16384 random 10% block_lists 0.118 ms; N=4096 all blocks block_lists 0.112 ms; N=4096 random 10% block_lists 0.108 ms; N=8192 all blocks block_lists 0.108 ms; N=8192 random 10% block_lists 0.108 ms; N=16384 all blocks block_lists 0.122 ms; N=16384 random 10% block_lists 0.119 ms

## 7. Sparse K5_CuTe launch order: heaviest first vs natural

Same kernel, same blocks; only the order the query blocks are launched in changes (outputs bit-identical).

| d | N | mask | heaviest first ms | natural ms | natural / heaviest first |
|---|---|---|---|---|---|
| 64 | 4096 | causal | 0.322 | 0.384 | 1.193× |
| 64 | 8192 | causal | 1.159 | 1.411 | 1.217× |
| 64 | 16384 | causal | 4.737 | 5.163 | 1.090× |
| 64 | 4096 | random 10% | 0.096 | 0.098 | 1.021× |
| 64 | 8192 | random 10% | 0.311 | 0.299 | 0.962× |
| 64 | 16384 | random 10% | 1.024 | 1.028 | 1.004× |
| 64 | 4096 | random 50% | 0.350 | 0.350 | 0.999× |
| 64 | 8192 | random 50% | 1.253 | 1.251 | 0.998× |
| 64 | 16384 | random 50% | 4.888 | 4.896 | 1.002× |
| 128 | 4096 | causal | 0.747 | 0.899 | 1.203× |
| 128 | 8192 | causal | 2.723 | 3.177 | 1.167× |
| 128 | 16384 | causal | 11.022 | 11.748 | 1.066× |
| 128 | 4096 | random 10% | 0.215 | 0.201 | 0.933× |
| 128 | 8192 | random 10% | 0.658 | 0.666 | 1.011× |
| 128 | 16384 | random 10% | 2.360 | 2.380 | 1.008× |
| 128 | 4096 | random 50% | 0.752 | 0.774 | 1.030× |
| 128 | 8192 | random 50% | 2.843 | 2.884 | 1.014× |
| 128 | 16384 | random 50% | 11.287 | 11.357 | 1.006× |

## 8. Sparse K5_CuTe key-tile size (Bc) sweep

| d | N | mask | Bc a ms | Bc b ms | b / a |
|---|---|---|---|---|---|
| 64 | 4096 | all blocks | Bc=32: 0.599 | Bc=64: 0.646 | 1.078× |
| 64 | 4096 | causal | Bc=32: 0.309 | Bc=64: 0.356 | 1.153× |
| 64 | 4096 | random 10% | Bc=32: 0.095 | Bc=64: 0.107 | 1.120× |
| 64 | 4096 | random 25% | Bc=32: 0.181 | Bc=64: 0.207 | 1.141× |
| 64 | 4096 | random 50% | Bc=32: 0.338 | Bc=64: 0.367 | 1.085× |
| 64 | 4096 | sliding window 2 | Bc=32: 0.043 | Bc=64: 0.041 | 0.953× |
| 64 | 16384 | all blocks | Bc=32: 9.672 | Bc=64: 10.362 | 1.071× |
| 64 | 16384 | causal | Bc=32: 4.678 | Bc=64: 5.172 | 1.106× |
| 64 | 16384 | random 10% | Bc=32: 1.018 | Bc=64: 1.116 | 1.095× |
| 64 | 16384 | random 25% | Bc=32: 2.411 | Bc=64: 2.684 | 1.113× |
| 64 | 16384 | random 50% | Bc=32: 4.876 | Bc=64: 5.295 | 1.086× |
| 64 | 16384 | sliding window 2 | Bc=32: 0.123 | Bc=64: 0.153 | 1.242× |
| 128 | 4096 | all blocks | Bc=16: 1.475 | Bc=32: 1.568 | 1.063× |
| 128 | 4096 | causal | Bc=16: 0.727 | Bc=32: 0.816 | 1.123× |
| 128 | 4096 | random 10% | Bc=16: 0.216 | Bc=32: 0.230 | 1.066× |
| 128 | 4096 | random 25% | Bc=16: 0.443 | Bc=32: 0.456 | 1.029× |
| 128 | 4096 | random 50% | Bc=16: 0.817 | Bc=32: 0.844 | 1.033× |
| 128 | 4096 | sliding window 2 | Bc=16: 0.089 | Bc=32: 0.082 | 0.919× |
| 128 | 16384 | all blocks | Bc=16: 24.300 | Bc=32: 22.393 | 0.921× |
| 128 | 16384 | causal | Bc=16: 11.951 | Bc=32: 11.355 | 0.950× |
| 128 | 16384 | random 10% | Bc=16: 2.364 | Bc=32: 2.695 | 1.140× |
| 128 | 16384 | random 25% | Bc=16: 6.150 | Bc=32: 6.056 | 0.985× |
| 128 | 16384 | random 50% | Bc=16: 12.317 | Bc=32: 11.550 | 0.938× |
| 128 | 16384 | sliding window 2 | Bc=16: 0.298 | Bc=32: 0.326 | 1.091× |
