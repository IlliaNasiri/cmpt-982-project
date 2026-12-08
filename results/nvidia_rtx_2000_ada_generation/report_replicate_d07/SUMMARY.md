# Report tables (report_replicate_d07)

`env_start.txt`: secb1013u-d07.csil.sfu.ca · Mon Dec  7 07:35:42 PM MST 2026 · NVIDIA RTX 2000 Ada Generation, 595.112.07, 3105 MHz, 28

`env_end.txt`: Mon Dec  7 07:44:13 PM MST 2026

Times: median over 3 rounds of the median of 8 (N = 16384), 20 (N ≤ 4096) or 50 (N = 1024) launches, after 3 warm-up launches. Memory: peak extra allocation of one call. Error: against a float64 reference (row chunks). Masks and block lists are built outside every timed region.

## 1. Dense forward, N = 16384

| Kernel | d=64 ms | × SDPA | d=128 ms | × SDPA | rel. L2 err (64 / 128) | max abs err (64 / 128) | V×1e6 rel. L2 (64 / 128) | extra MiB (64 / 128) | round spread (64 / 128) |
|---|---|---|---|---|---|---|---|---|---|
| K1 (fwd_v1) | 43.88 | 0.33× | 89.39 | 0.24× | 2.330e-06 / 2.347e-06 | 4.063e-07 / 3.809e-07 | 1.196e-06 / 1.244e-06 | 4.0 / 8.0 | 0.5% / 0.0% |
| K2 (fwd_v2) | 18.24 | 0.80× | 52.09 | 0.41× | 2.294e-06 / 2.298e-06 | 3.858e-07 / 3.797e-07 | 1.163e-06 / 1.184e-06 | 4.0 / 8.0 | 1.1% / 0.9% |
| K3 (fwd_v3) | 12.41 | 1.18× | – | – | 2.297e-06 / – | 3.784e-07 / – | 1.164e-06 / – | 4.0 / – | 1.2% / – |
| v4 (fwd_v4) | 12.42 | 1.18× | 36.55 | 0.59× | 2.297e-06 / 2.300e-06 | 3.784e-07 / 3.872e-07 | 1.164e-06 / 1.185e-06 | 4.1 / 8.1 | 0.7% / 1.3% |
| K4 (CuTe base) | 10.30 | 1.42× | 20.99 | 1.02× | 7.418e-07 / 9.584e-07 | 1.515e-07 / 1.256e-07 | 6.398e-07 / 8.479e-07 | 4.1 / 8.1 | 0.6% / 1.5% |
| K4 +padding | 10.35 | 1.41× | 21.33 | 1.01× | 7.418e-07 / 9.584e-07 | 1.515e-07 / 1.256e-07 | 6.398e-07 / 8.479e-07 | 4.1 / 8.1 | 0.4% / 1.7% |
| K4 +overlap | 9.46 | 1.54× | 18.11 | 1.19× | 7.418e-07 / 9.584e-07 | 1.515e-07 / 1.256e-07 | 6.398e-07 / 8.479e-07 | 4.1 / 8.1 | 1.2% / 1.0% |
| K4 +Q in registers | 8.81 | 1.66× | – | – | 7.418e-07 / – | 1.515e-07 / – | 6.398e-07 / – | 4.1 / – | 0.6% / – |
| K5_CuTe (ablation build) | 8.75 | 1.67× | 18.12 | 1.19× | 7.418e-07 / 9.584e-07 | 1.515e-07 / 1.256e-07 | 6.104e-07 / 8.200e-07 | 4.1 / 8.1 | 0.6% / 0.3% |
| K5_CuTe 1 product | 3.69 | 3.96× | 10.79 | 1.99× | 4.247e-04 / 4.202e-04 | 3.833e-05 / 3.608e-05 | 4.361e-04 / 4.177e-04 | 4.1 / 8.1 | 0.7% / 0.6% |
| K5_CuTe (library fwd_cute) | 8.83 | 1.65× | 18.22 | 1.18× | 7.418e-07 / 9.584e-07 | 1.515e-07 / 1.256e-07 | 6.104e-07 / 8.200e-07 | 4.1 / 8.1 | 0.9% / 2.4% |
| PyTorch SDPA | 14.61 | 1.00× | 21.51 | 1.00× | 1.038e-06 / 1.061e-06 | 1.601e-07 / 1.734e-07 | 9.165e-07 / 9.475e-07 | 4.0 / 8.0 | 0.8% / 0.6% |
| naive (materialized CUDA) | 71.43 | 0.20× | 130.2 | 0.17× | 2.300e-06 / 2.322e-06 | 4.298e-07 / 4.057e-07 | 1.192e-06 / 1.232e-06 | 1028.1 / 1032.1 | 0.6% / 0.7% |
| explicit PyTorch | 33.06 | 0.44× | 43.79 | 0.49× | 5.250e-07 / 5.991e-07 | 7.495e-08 / 8.550e-08 | 5.662e-07 / 7.843e-07 | 2052.0 / 2056.0 | 0.4% / 0.9% |
| K3 (fwd_v3, BR_ROWS=64) | – | – | 29.31 | 0.73× | – / 2.300e-06 | – / 3.872e-07 | – / 1.185e-06 | – / 8.0 | – / 1.1% |
| K3 32 rows (fwd_v3 default) | – | – | 36.60 | 0.59× | – / 2.300e-06 | – / 3.872e-07 | – / 1.185e-06 | – / 8.0 | – / 1.1% |

**Dense forward vs N, d = 64** (ms)

| Kernel | 1024 | 2048 | 4096 | 8192 | 16384 |
|---|---|---|---|---|---|
| K1 (fwd_v1) | 0.301 | 0.723 | 2.830 | 11.100 | 43.880 |
| K2 (fwd_v2) | 0.118 | 0.279 | 1.089 | 4.355 | 18.239 |
| K3 (fwd_v3) | 0.093 | 0.255 | 1.038 | 3.184 | 12.410 |
| v4 (fwd_v4) | 0.089 | 0.255 | 1.015 | 3.181 | 12.419 |
| K4 (CuTe base) | 0.110 | 0.213 | 0.829 | 2.583 | 10.304 |
| K4 +padding | 0.106 | 0.209 | 0.826 | 2.582 | 10.353 |
| K4 +overlap | 0.099 | 0.193 | 0.750 | 2.319 | 9.461 |
| K4 +Q in registers | 0.094 | 0.182 | 0.709 | 2.210 | 8.806 |
| K5_CuTe (ablation build) | 0.049 | 0.147 | 0.539 | 2.197 | 8.753 |
| K5_CuTe 1 product | 0.030 | 0.071 | 0.232 | 0.907 | 3.688 |
| K5_CuTe (library fwd_cute) | 0.050 | 0.148 | 0.542 | 2.228 | 8.832 |
| PyTorch SDPA | 0.114 | 0.304 | 0.962 | 3.593 | 14.605 |
| naive (materialized CUDA) | 0.279 | 1.042 | 4.494 | 17.943 | 71.428 |
| explicit PyTorch | 0.070 | 0.395 | 2.057 | 8.128 | 33.062 |
| K3 (fwd_v3, BR_ROWS=64) | – | – | – | – | – |
| K3 32 rows (fwd_v3 default) | – | – | – | – | – |

**Dense forward vs N, d = 128** (ms)

| Kernel | 1024 | 2048 | 4096 | 8192 | 16384 |
|---|---|---|---|---|---|
| K1 (fwd_v1) | 0.523 | 1.472 | 5.792 | 22.888 | 89.392 |
| K2 (fwd_v2) | 0.302 | 0.826 | 3.282 | 13.194 | 52.089 |
| K3 (fwd_v3) | – | – | – | – | – |
| v4 (fwd_v4) | 0.197 | 0.763 | 2.286 | 9.102 | 36.553 |
| K4 (CuTe base) | 0.208 | 0.415 | 1.643 | 5.119 | 20.992 |
| K4 +padding | 0.208 | 0.416 | 1.674 | 5.328 | 21.330 |
| K4 +overlap | 0.186 | 0.367 | 1.440 | 4.551 | 18.110 |
| K4 +Q in registers | – | – | – | – | – |
| K5_CuTe (ablation build) | 0.090 | 0.290 | 1.086 | 4.549 | 18.115 |
| K5_CuTe 1 product | 0.056 | 0.169 | 0.627 | 2.517 | 10.786 |
| K5_CuTe (library fwd_cute) | 0.092 | 0.293 | 1.185 | 4.699 | 18.218 |
| PyTorch SDPA | 0.128 | 0.454 | 1.410 | 5.457 | 21.508 |
| naive (materialized CUDA) | 0.515 | 1.969 | 8.160 | 32.513 | 130.2 |
| explicit PyTorch | 0.107 | 0.527 | 2.510 | 10.129 | 43.794 |
| K3 (fwd_v3, BR_ROWS=64) | 0.164 | 0.614 | 1.853 | 7.372 | 29.307 |
| K3 32 rows (fwd_v3 default) | 0.199 | 0.764 | 2.290 | 9.127 | 36.600 |

## 2. Dense backward (forward outside the timer; O, L from K5_CuTe), N = 16384

| Kernel | d=64 ms | × SDPA | d=128 ms | × SDPA | worst rel. L2 of dQ,dK,dV (64 / 128) | worst max-rel (64 / 128) | extra MiB (64 / 128) |
|---|---|---|---|---|---|---|---|
| bwd v1 | 143.7 | 0.31× | 344.3 | 0.24× | 2.4e-06 / 2.5e-06 | 5.6e-06 / 5.6e-06 | 12.1 / 24.1 |
| bwd v2 | 90.15 | 0.49× | 357.2 | 0.23× | 2.4e-06 / 2.4e-06 | 6.5e-06 / 6.1e-06 | 12.1 / 24.1 |
| bwd v3 | 60.30 | 0.73× | 153.0 | 0.54× | 2.4e-06 / 2.4e-06 | 6.5e-06 / 6.1e-06 | 12.1 / 24.1 |
| bwd v4 (library) | 41.51 | 1.06× | 121.3 | 0.68× | 2.4e-06 / 2.4e-06 | 4.9e-06 / 5.2e-06 | 12.1 / 24.1 |
| PyTorch SDPA | 44.16 | 1.00× | 82.27 | 1.00× | 1.3e-06 / 1.4e-06 | 3.2e-06 / 3.7e-06 | 20.1 / 40.1 |
| explicit autograd | 65.10 | 0.68× | 85.34 | 0.96× | 1.1e-06 / 1.1e-06 | 1.6e-06 / 1.6e-06 | 3076.0 / 3080.0 |

**2. Dense backward (forward outside the timer; O, L from K5_CuTe) vs N, d = 64** (ms)

| Kernel | 1024 | 2048 | 4096 | 8192 | 16384 |
|---|---|---|---|---|---|
| bwd v1 | 0.793 | 2.332 | 9.123 | 36.111 | 143.7 |
| bwd v2 | 0.482 | 1.889 | 5.654 | 22.544 | 90.154 |
| bwd v3 | 0.322 | 1.238 | 3.753 | 14.998 | 60.304 |
| bwd v4 (library) | 0.227 | 0.875 | 2.630 | 10.387 | 41.514 |
| PyTorch SDPA | 0.309 | 1.034 | 3.112 | 11.367 | 44.155 |
| explicit autograd | 0.147 | 0.979 | 4.272 | 16.492 | 65.101 |

**2. Dense backward (forward outside the timer; O, L from K5_CuTe) vs N, d = 128** (ms)

| Kernel | 1024 | 2048 | 4096 | 8192 | 16384 |
|---|---|---|---|---|---|
| bwd v1 | 1.475 | 5.608 | 22.171 | 88.128 | 344.3 |
| bwd v2 | 1.443 | 5.718 | 22.805 | 90.965 | 357.2 |
| bwd v3 | 0.809 | 2.410 | 9.552 | 38.277 | 153.0 |
| bwd v4 (library) | 0.581 | 1.712 | 6.777 | 27.216 | 121.3 |
| PyTorch SDPA | 0.502 | 1.997 | 5.459 | 20.659 | 82.274 |
| explicit autograd | 0.232 | 1.332 | 5.258 | 20.533 | 85.344 |

## 3. Dense forward + backward, N = 16384

| Kernel | d=64 ms | × SDPA | d=128 ms | × SDPA | worst rel. L2 of dQ,dK,dV (64 / 128) | worst max-rel (64 / 128) | extra MiB (64 / 128) |
|---|---|---|---|---|---|---|---|
| K5_CuTe fwd + bwd v4 (attention()) | 50.72 | 1.14× | 139.9 | 0.75× | 2.4e-06 / 2.4e-06 | 4.9e-06 / 5.2e-06 | 16.1 / 32.1 |
| v4 fwd + bwd v4 | 54.77 | 1.06× | 159.1 | 0.66× | 2.4e-06 / 2.4e-06 | 5.6e-06 / 5.3e-06 | 16.1 / 32.1 |
| PyTorch SDPA fwd + bwd | 57.80 | 1.00× | 104.2 | 1.00× | 1.3e-06 / 1.4e-06 | 3.2e-06 / 3.6e-06 | 24.1 / 48.1 |

**3. Dense forward + backward vs N, d = 64** (ms)

| Kernel | 1024 | 2048 | 4096 | 8192 | 16384 |
|---|---|---|---|---|---|
| K5_CuTe fwd + bwd v4 (attention()) | 0.271 | 1.041 | 3.256 | 12.767 | 50.720 |
| v4 fwd + bwd v4 | 0.310 | 1.125 | 3.626 | 13.562 | 54.770 |
| PyTorch SDPA fwd + bwd | 0.368 | 1.246 | 3.767 | 14.542 | 57.799 |

**3. Dense forward + backward vs N, d = 128** (ms)

| Kernel | 1024 | 2048 | 4096 | 8192 | 16384 |
|---|---|---|---|---|---|
| K5_CuTe fwd + bwd v4 (attention()) | 0.665 | 2.103 | 8.039 | 31.815 | 139.9 |
| v4 fwd + bwd v4 | 0.771 | 2.485 | 9.124 | 36.608 | 159.1 |
| PyTorch SDPA fwd + bwd | 0.579 | 2.169 | 6.513 | 25.663 | 104.2 |

## 4. Block-sparse fwd, N = 4096, d = 64

Dense references (dense-forward section of the same run; its rounds agree to ~1%): K5_CuTe 0.542 ms, v4 1.015 ms. Speedups within ~5% of the ideal are at the ideal within measurement noise.

| Mask | kept | ideal × | sparse K5_CuTe ms | v4 sparse ms | PyTorch SDPA + mask ms | sparse K5 × dense K5 | v4 sparse × dense v4 | rel. L2 err (worst) | extra MiB |
|---|---|---|---|---|---|---|---|---|---|
| all blocks | 100.0% | 1.0× | 0.560 | 1.048 | 1.558 | 0.97× | 0.97× | sparse K5_CuTe: 5.5e-07; v4 sparse: 1.2e-06; PyTorch SDPA + mask: 9.1e-07 | sparse K5_CuTe: 3; v4 sparse: 1; PyTorch SDPA + mask: 65 |
| random 50% | 51.5% | 1.9× | 0.315 | 0.556 | 1.534 | 1.72× | 1.82× | sparse K5_CuTe: 5.2e-07; v4 sparse: 8.3e-07; PyTorch SDPA + mask: 8.7e-07 | sparse K5_CuTe: 3; v4 sparse: 1; PyTorch SDPA + mask: 65 |
| random 25% | 26.0% | 3.8× | 0.167 | 0.279 | 1.536 | 3.25× | 3.64× | sparse K5_CuTe: 5.0e-07; v4 sparse: 6.0e-07; PyTorch SDPA + mask: 8.3e-07 | sparse K5_CuTe: 3; v4 sparse: 1; PyTorch SDPA + mask: 65 |
| random 10% | 11.8% | 8.5× | 0.087 | 0.124 | 1.516 | 6.23× | 8.19× | sparse K5_CuTe: 4.8e-07; v4 sparse: 4.1e-07; PyTorch SDPA + mask: 7.9e-07 | sparse K5_CuTe: 3; v4 sparse: 1; PyTorch SDPA + mask: 65 |
| causal | 50.8% | 2.0× | 0.285 | 0.649 | 1.520 | 1.90× | 1.56× | sparse K5_CuTe: 4.7e-07; v4 sparse: 5.6e-07; PyTorch SDPA + mask: 7.9e-07 | sparse K5_CuTe: 3; v4 sparse: 1; PyTorch SDPA + mask: 65 |
| sliding window 2 | 4.6% | 21.7× | 0.041 | 0.055 | 1.518 | 13.24× | 18.35× | sparse K5_CuTe: 4.5e-07; v4 sparse: 2.9e-07; PyTorch SDPA + mask: 7.5e-07 | sparse K5_CuTe: 3; v4 sparse: 1; PyTorch SDPA + mask: 65 |

## 4. Block-sparse fwd, N = 4096, d = 128

Dense references (dense-forward section of the same run; its rounds agree to ~1%): K5_CuTe 1.185 ms, v4 2.286 ms. Speedups within ~5% of the ideal are at the ideal within measurement noise.

| Mask | kept | ideal × | sparse K5_CuTe ms | v4 sparse ms | PyTorch SDPA + mask ms | sparse K5 × dense K5 | v4 sparse × dense v4 | rel. L2 err (worst) | extra MiB |
|---|---|---|---|---|---|---|---|---|---|
| all blocks | 100.0% | 1.0× | 1.338 | 2.166 | 2.037 | 0.89× | 1.06× | sparse K5_CuTe: 8.5e-07; v4 sparse: 1.2e-06; PyTorch SDPA + mask: 9.5e-07 | sparse K5_CuTe: 2; v4 sparse: 2; PyTorch SDPA + mask: 66 |
| random 50% | 51.5% | 1.9× | 0.742 | 1.195 | 2.002 | 1.60× | 1.91× | sparse K5_CuTe: 8.1e-07; v4 sparse: 8.5e-07; PyTorch SDPA + mask: 8.9e-07 | sparse K5_CuTe: 2; v4 sparse: 2; PyTorch SDPA + mask: 66 |
| random 25% | 26.0% | 3.8× | 0.410 | 0.633 | 1.974 | 2.89× | 3.61× | sparse K5_CuTe: 7.8e-07; v4 sparse: 6.1e-07; PyTorch SDPA + mask: 8.6e-07 | sparse K5_CuTe: 2; v4 sparse: 2; PyTorch SDPA + mask: 66 |
| random 10% | 11.8% | 8.5× | 0.208 | 0.283 | 1.971 | 5.70× | 8.08× | sparse K5_CuTe: 7.5e-07; v4 sparse: 4.3e-07; PyTorch SDPA + mask: 8.2e-07 | sparse K5_CuTe: 2; v4 sparse: 2; PyTorch SDPA + mask: 66 |
| causal | 50.8% | 2.0× | 0.719 | 1.365 | 1.974 | 1.65× | 1.67× | sparse K5_CuTe: 7.4e-07; v4 sparse: 5.8e-07; PyTorch SDPA + mask: 8.5e-07 | sparse K5_CuTe: 2; v4 sparse: 2; PyTorch SDPA + mask: 66 |
| sliding window 2 | 4.6% | 21.7× | 0.074 | 0.106 | 1.969 | 16.08× | 21.46× | sparse K5_CuTe: 7.1e-07; v4 sparse: 3.2e-07; PyTorch SDPA + mask: 8.0e-07 | sparse K5_CuTe: 2; v4 sparse: 2; PyTorch SDPA + mask: 66 |

## 4. Block-sparse fwd, N = 8192, d = 64

Dense references (dense-forward section of the same run; its rounds agree to ~1%): K5_CuTe 2.228 ms, v4 3.181 ms. Speedups within ~5% of the ideal are at the ideal within measurement noise.

| Mask | kept | ideal × | sparse K5_CuTe ms | v4 sparse ms | PyTorch SDPA + mask ms | sparse K5 × dense K5 | v4 sparse × dense v4 | rel. L2 err (worst) | extra MiB |
|---|---|---|---|---|---|---|---|---|---|
| all blocks | 100.0% | 1.0× | 2.302 | 3.268 | 6.058 | 0.97× | 0.97× | sparse K5_CuTe: 6.4e-07; v4 sparse: 1.6e-06; PyTorch SDPA + mask: 9.5e-07 | sparse K5_CuTe: 2; v4 sparse: 2; PyTorch SDPA + mask: 258.0 |
| random 50% | 50.1% | 2.0× | 1.169 | 1.645 | 6.035 | 1.91× | 1.93× | sparse K5_CuTe: 5.8e-07; v4 sparse: 1.2e-06; PyTorch SDPA + mask: 8.9e-07 | sparse K5_CuTe: 2; v4 sparse: 2; PyTorch SDPA + mask: 258.0 |
| random 25% | 25.2% | 4.0× | 0.612 | 0.836 | 5.965 | 3.64× | 3.81× | sparse K5_CuTe: 5.4e-07; v4 sparse: 8.3e-07; PyTorch SDPA + mask: 8.5e-07 | sparse K5_CuTe: 2; v4 sparse: 2; PyTorch SDPA + mask: 258.0 |
| random 10% | 11.0% | 9.1× | 0.278 | 0.383 | 5.910 | 8.03× | 8.32× | sparse K5_CuTe: 5.1e-07; v4 sparse: 5.5e-07; PyTorch SDPA + mask: 8.2e-07 | sparse K5_CuTe: 2; v4 sparse: 2; PyTorch SDPA + mask: 258.0 |
| causal | 50.4% | 2.0× | 1.049 | 2.060 | 5.982 | 2.12× | 1.54× | sparse K5_CuTe: 5.2e-07; v4 sparse: 7.2e-07; PyTorch SDPA + mask: 8.3e-07 | sparse K5_CuTe: 2; v4 sparse: 2; PyTorch SDPA + mask: 258.0 |
| sliding window 2 | 2.3% | 42.9× | 0.060 | 0.082 | 5.902 | 37.19× | 38.89× | sparse K5_CuTe: 4.6e-07; v4 sparse: 3.0e-07; PyTorch SDPA + mask: 7.5e-07 | sparse K5_CuTe: 2; v4 sparse: 2; PyTorch SDPA + mask: 258.0 |

## 4. Block-sparse fwd, N = 8192, d = 128

Dense references (dense-forward section of the same run; its rounds agree to ~1%): K5_CuTe 4.699 ms, v4 9.102 ms. Speedups within ~5% of the ideal are at the ideal within measurement noise.

| Mask | kept | ideal × | sparse K5_CuTe ms | v4 sparse ms | PyTorch SDPA + mask ms | sparse K5 × dense K5 | v4 sparse × dense v4 | rel. L2 err (worst) | extra MiB |
|---|---|---|---|---|---|---|---|---|---|
| all blocks | 100.0% | 1.0× | 5.430 | 8.689 | 8.104 | 0.87× | 1.05× | sparse K5_CuTe: 8.8e-07; v4 sparse: 1.6e-06; PyTorch SDPA + mask: 9.7e-07 | sparse K5_CuTe: 4; v4 sparse: 4; PyTorch SDPA + mask: 260.0 |
| random 50% | 50.1% | 2.0× | 2.745 | 4.472 | 8.006 | 1.71× | 2.04× | sparse K5_CuTe: 8.4e-07; v4 sparse: 1.2e-06; PyTorch SDPA + mask: 9.2e-07 | sparse K5_CuTe: 4; v4 sparse: 4; PyTorch SDPA + mask: 260.0 |
| random 25% | 25.2% | 4.0× | 1.400 | 2.293 | 7.951 | 3.36× | 3.97× | sparse K5_CuTe: 8.1e-07; v4 sparse: 8.4e-07; PyTorch SDPA + mask: 8.8e-07 | sparse K5_CuTe: 4; v4 sparse: 4; PyTorch SDPA + mask: 260.0 |
| random 10% | 11.0% | 9.1× | 0.620 | 0.980 | 7.939 | 7.59× | 9.29× | sparse K5_CuTe: 7.9e-07; v4 sparse: 5.7e-07; PyTorch SDPA + mask: 8.5e-07 | sparse K5_CuTe: 4; v4 sparse: 4; PyTorch SDPA + mask: 260.0 |
| causal | 50.4% | 2.0× | 2.561 | 4.941 | 7.945 | 1.83× | 1.84× | sparse K5_CuTe: 7.7e-07; v4 sparse: 7.3e-07; PyTorch SDPA + mask: 8.4e-07 | sparse K5_CuTe: 4; v4 sparse: 4; PyTorch SDPA + mask: 260.0 |
| sliding window 2 | 2.3% | 42.9× | 0.143 | 0.207 | 7.855 | 32.88× | 44.01× | sparse K5_CuTe: 7.2e-07; v4 sparse: 3.2e-07; PyTorch SDPA + mask: 7.9e-07 | sparse K5_CuTe: 4; v4 sparse: 4; PyTorch SDPA + mask: 260.0 |

## 4. Block-sparse fwd, N = 16384, d = 64

Dense references (dense-forward section of the same run; its rounds agree to ~1%): K5_CuTe 8.832 ms, v4 12.419 ms. Speedups within ~5% of the ideal are at the ideal within measurement noise.

| Mask | kept | ideal × | sparse K5_CuTe ms | v4 sparse ms | PyTorch SDPA + mask ms | sparse K5 × dense K5 | v4 sparse × dense v4 | rel. L2 err (worst) | extra MiB |
|---|---|---|---|---|---|---|---|---|---|
| all blocks | 100.0% | 1.0× | 9.504 | 13.079 | 24.376 | 0.93× | 0.95× | sparse K5_CuTe: 7.4e-07; v4 sparse: 2.3e-06; PyTorch SDPA + mask: 1.0e-06 | sparse K5_CuTe: 4; v4 sparse: 4; PyTorch SDPA + mask: 1028.0 |
| random 50% | 50.2% | 2.0× | 4.819 | 7.262 | 24.249 | 1.83× | 1.71× | sparse K5_CuTe: 6.4e-07; v4 sparse: 1.6e-06; PyTorch SDPA + mask: 9.5e-07 | sparse K5_CuTe: 4; v4 sparse: 4; PyTorch SDPA + mask: 1028.0 |
| random 25% | 25.0% | 4.0× | 2.195 | 3.652 | 24.096 | 4.02× | 3.40× | sparse K5_CuTe: 5.8e-07; v4 sparse: 1.2e-06; PyTorch SDPA + mask: 8.9e-07 | sparse K5_CuTe: 4; v4 sparse: 4; PyTorch SDPA + mask: 1028.0 |
| random 10% | 10.3% | 9.7× | 0.938 | 1.296 | 24.061 | 9.42× | 9.58× | sparse K5_CuTe: 5.3e-07; v4 sparse: 7.5e-07; PyTorch SDPA + mask: 8.4e-07 | sparse K5_CuTe: 4; v4 sparse: 4; PyTorch SDPA + mask: 1028.0 |
| causal | 50.2% | 2.0× | 4.437 | 7.975 | 24.249 | 1.99× | 1.56× | sparse K5_CuTe: 5.2e-07; v4 sparse: 9.4e-07; PyTorch SDPA + mask: 8.2e-07 | sparse K5_CuTe: 4; v4 sparse: 4; PyTorch SDPA + mask: 1028.0 |
| sliding window 2 | 1.2% | 85.5× | 0.112 | 0.157 | 23.795 | 79.14× | 79.25× | sparse K5_CuTe: 4.6e-07; v4 sparse: 3.0e-07; PyTorch SDPA + mask: 7.5e-07 | sparse K5_CuTe: 4; v4 sparse: 4; PyTorch SDPA + mask: 1028.0 |

## 4. Block-sparse fwd, N = 16384, d = 128

Dense references (dense-forward section of the same run; its rounds agree to ~1%): K5_CuTe 18.218 ms, v4 36.553 ms. Speedups within ~5% of the ideal are at the ideal within measurement noise.

| Mask | kept | ideal × | sparse K5_CuTe ms | v4 sparse ms | PyTorch SDPA + mask ms | sparse K5 × dense K5 | v4 sparse × dense v4 | rel. L2 err (worst) | extra MiB |
|---|---|---|---|---|---|---|---|---|---|
| all blocks | 100.0% | 1.0× | 22.032 | 35.157 | 32.230 | 0.83× | 1.04× | sparse K5_CuTe: 9.6e-07; v4 sparse: 2.3e-06; PyTorch SDPA + mask: 1.1e-06 | sparse K5_CuTe: 8; v4 sparse: 8; PyTorch SDPA + mask: 1032.0 |
| random 50% | 50.2% | 2.0× | 12.017 | 17.780 | 31.907 | 1.52× | 2.06× | sparse K5_CuTe: 8.8e-07; v4 sparse: 1.6e-06; PyTorch SDPA + mask: 9.7e-07 | sparse K5_CuTe: 8; v4 sparse: 8; PyTorch SDPA + mask: 1032.0 |
| random 25% | 25.0% | 4.0× | 6.016 | 9.157 | 31.664 | 3.03× | 3.99× | sparse K5_CuTe: 8.4e-07; v4 sparse: 1.2e-06; PyTorch SDPA + mask: 9.1e-07 | sparse K5_CuTe: 8; v4 sparse: 8; PyTorch SDPA + mask: 1032.0 |
| random 10% | 10.3% | 9.7× | 2.221 | 3.938 | 31.539 | 8.20× | 9.28× | sparse K5_CuTe: 8.0e-07; v4 sparse: 7.6e-07; PyTorch SDPA + mask: 8.7e-07 | sparse K5_CuTe: 8; v4 sparse: 8; PyTorch SDPA + mask: 1032.0 |
| causal | 50.2% | 2.0× | 11.765 | 18.281 | 31.905 | 1.55× | 2.00× | sparse K5_CuTe: 7.8e-07; v4 sparse: 9.6e-07; PyTorch SDPA + mask: 8.7e-07 | sparse K5_CuTe: 8; v4 sparse: 8; PyTorch SDPA + mask: 1032.0 |
| sliding window 2 | 1.2% | 85.5× | 0.308 | 0.461 | 31.500 | 59.21× | 79.24× | sparse K5_CuTe: 7.0e-07; v4 sparse: 3.2e-07; PyTorch SDPA + mask: 7.9e-07 | sparse K5_CuTe: 8; v4 sparse: 8; PyTorch SDPA + mask: 1032.0 |

## 5. Block-sparse bwd, N = 4096, d = 64

| Mask | kept | ideal × | v4 sparse bwd ms | PyTorch SDPA + mask ms | explicit masked autograd ms | rel. L2 err (worst) | extra MiB |
|---|---|---|---|---|---|---|---|
| all blocks | 100.0% | 1.0× | 2.739 | 3.227 | 5.663 | v4 sparse bwd: 1.3e-06; PyTorch SDPA + mask: 1.2e-06; explicit masked autograd: 5.8e-07 | v4 sparse bwd: 3; PyTorch SDPA + mask: 6; explicit masked autograd: 193.0 |
| random 50% | 51.5% | 1.9× | 1.603 | 3.203 | 5.653 | v4 sparse bwd: 1.0e-06; PyTorch SDPA + mask: 1.2e-06; explicit masked autograd: 4.8e-07 | v4 sparse bwd: 3; PyTorch SDPA + mask: 6; explicit masked autograd: 193.0 |
| random 25% | 26.0% | 3.8× | 0.810 | 3.233 | 5.645 | v4 sparse bwd: 8.0e-07; PyTorch SDPA + mask: 1.1e-06; explicit masked autograd: 4.2e-07 | v4 sparse bwd: 3; PyTorch SDPA + mask: 6; explicit masked autograd: 193.0 |
| random 10% | 11.8% | 8.5× | 0.396 | 3.193 | 5.652 | v4 sparse bwd: 6.5e-07; PyTorch SDPA + mask: 1.1e-06; explicit masked autograd: 3.7e-07 | v4 sparse bwd: 3; PyTorch SDPA + mask: 6; explicit masked autograd: 193.0 |
| causal | 50.8% | 2.0× | 1.498 | 3.216 | 5.660 | v4 sparse bwd: 1.5e-06; PyTorch SDPA + mask: 1.1e-06; explicit masked autograd: 4.6e-07 | v4 sparse bwd: 3; PyTorch SDPA + mask: 6; explicit masked autograd: 193.0 |
| sliding window 2 | 4.6% | 21.7× | 0.144 | 3.220 | 5.654 | v4 sparse bwd: 5.4e-07; PyTorch SDPA + mask: 1.0e-06; explicit masked autograd: 3.8e-07 | v4 sparse bwd: 3; PyTorch SDPA + mask: 6; explicit masked autograd: 193.0 |

## 5. Block-sparse bwd, N = 4096, d = 128

| Mask | kept | ideal × | v4 sparse bwd ms | PyTorch SDPA + mask ms | explicit masked autograd ms | rel. L2 err (worst) | extra MiB |
|---|---|---|---|---|---|---|---|
| all blocks | 100.0% | 1.0× | 7.452 | 5.558 | 6.598 | v4 sparse bwd: 1.3e-06; PyTorch SDPA + mask: 1.2e-06; explicit masked autograd: 8.1e-07 | v4 sparse bwd: 6; PyTorch SDPA + mask: 10; explicit masked autograd: 194.0 |
| random 50% | 51.5% | 1.9× | 3.895 | 5.567 | 6.546 | v4 sparse bwd: 1.1e-06; PyTorch SDPA + mask: 1.2e-06; explicit masked autograd: 6.6e-07 | v4 sparse bwd: 6; PyTorch SDPA + mask: 10; explicit masked autograd: 194.0 |
| random 25% | 26.0% | 3.8× | 2.039 | 5.561 | 6.505 | v4 sparse bwd: 8.4e-07; PyTorch SDPA + mask: 1.2e-06; explicit masked autograd: 5.7e-07 | v4 sparse bwd: 6; PyTorch SDPA + mask: 10; explicit masked autograd: 194.0 |
| random 10% | 11.8% | 8.5× | 0.979 | 5.571 | 6.465 | v4 sparse bwd: 7.3e-07; PyTorch SDPA + mask: 1.1e-06; explicit masked autograd: 5.0e-07 | v4 sparse bwd: 6; PyTorch SDPA + mask: 10; explicit masked autograd: 194.0 |
| causal | 50.8% | 2.0× | 3.694 | 5.573 | 6.536 | v4 sparse bwd: 1.6e-06; PyTorch SDPA + mask: 1.2e-06; explicit masked autograd: 6.1e-07 | v4 sparse bwd: 6; PyTorch SDPA + mask: 10; explicit masked autograd: 194.0 |
| sliding window 2 | 4.6% | 21.7× | 0.379 | 5.578 | 6.427 | v4 sparse bwd: 6.4e-07; PyTorch SDPA + mask: 1.1e-06; explicit masked autograd: 4.7e-07 | v4 sparse bwd: 6; PyTorch SDPA + mask: 10; explicit masked autograd: 194.0 |

## 5. Block-sparse bwd, N = 8192, d = 64

| Mask | kept | ideal × | v4 sparse bwd ms | PyTorch SDPA + mask ms | explicit masked autograd ms | rel. L2 err (worst) | extra MiB |
|---|---|---|---|---|---|---|---|
| all blocks | 100.0% | 1.0× | 10.861 | 12.123 | 22.043 | v4 sparse bwd: 1.7e-06; PyTorch SDPA + mask: 1.2e-06; explicit masked autograd: 9.0e-07 | v4 sparse bwd: 6; PyTorch SDPA + mask: 10; explicit masked autograd: 770.0 |
| random 50% | 50.1% | 2.0× | 5.882 | 12.123 | 21.998 | v4 sparse bwd: 1.3e-06; PyTorch SDPA + mask: 1.2e-06; explicit masked autograd: 6.8e-07 | v4 sparse bwd: 6; PyTorch SDPA + mask: 10; explicit masked autograd: 770.0 |
| random 25% | 25.2% | 4.0× | 2.969 | 12.100 | 21.994 | v4 sparse bwd: 1.0e-06; PyTorch SDPA + mask: 1.2e-06; explicit masked autograd: 5.4e-07 | v4 sparse bwd: 6; PyTorch SDPA + mask: 10; explicit masked autograd: 770.0 |
| random 10% | 11.0% | 9.1× | 1.385 | 12.119 | 21.993 | v4 sparse bwd: 7.4e-07; PyTorch SDPA + mask: 1.1e-06; explicit masked autograd: 4.4e-07 | v4 sparse bwd: 6; PyTorch SDPA + mask: 10; explicit masked autograd: 770.0 |
| causal | 50.4% | 2.0× | 5.431 | 12.108 | 22.002 | v4 sparse bwd: 2.1e-06; PyTorch SDPA + mask: 1.2e-06; explicit masked autograd: 6.2e-07 | v4 sparse bwd: 6; PyTorch SDPA + mask: 10; explicit masked autograd: 770.0 |
| sliding window 2 | 2.3% | 42.9× | 0.292 | 12.104 | 21.979 | v4 sparse bwd: 5.3e-07; PyTorch SDPA + mask: 1.0e-06; explicit masked autograd: 3.8e-07 | v4 sparse bwd: 6; PyTorch SDPA + mask: 10; explicit masked autograd: 770.0 |

## 5. Block-sparse bwd, N = 8192, d = 128

| Mask | kept | ideal × | v4 sparse bwd ms | PyTorch SDPA + mask ms | explicit masked autograd ms | rel. L2 err (worst) | extra MiB |
|---|---|---|---|---|---|---|---|
| all blocks | 100.0% | 1.0× | 29.725 | 21.709 | 25.940 | v4 sparse bwd: 1.8e-06; PyTorch SDPA + mask: 1.3e-06; explicit masked autograd: 9.4e-07 | v4 sparse bwd: 12; PyTorch SDPA + mask: 20; explicit masked autograd: 772.0 |
| random 50% | 50.1% | 2.0× | 15.024 | 21.547 | 25.584 | v4 sparse bwd: 1.3e-06; PyTorch SDPA + mask: 1.2e-06; explicit masked autograd: 7.5e-07 | v4 sparse bwd: 12; PyTorch SDPA + mask: 20; explicit masked autograd: 772.0 |
| random 25% | 25.2% | 4.0× | 7.699 | 21.579 | 25.389 | v4 sparse bwd: 1.1e-06; PyTorch SDPA + mask: 1.2e-06; explicit masked autograd: 6.2e-07 | v4 sparse bwd: 12; PyTorch SDPA + mask: 20; explicit masked autograd: 772.0 |
| random 10% | 11.0% | 9.1× | 3.433 | 21.577 | 25.312 | v4 sparse bwd: 8.1e-07; PyTorch SDPA + mask: 1.2e-06; explicit masked autograd: 5.3e-07 | v4 sparse bwd: 12; PyTorch SDPA + mask: 20; explicit masked autograd: 772.0 |
| causal | 50.4% | 2.0× | 14.614 | 21.576 | 25.451 | v4 sparse bwd: 2.2e-06; PyTorch SDPA + mask: 1.2e-06; explicit masked autograd: 9.5e-07 | v4 sparse bwd: 12; PyTorch SDPA + mask: 20; explicit masked autograd: 772.0 |
| sliding window 2 | 2.3% | 42.9× | 0.822 | 21.575 | 24.983 | v4 sparse bwd: 6.3e-07; PyTorch SDPA + mask: 1.1e-06; explicit masked autograd: 4.8e-07 | v4 sparse bwd: 12; PyTorch SDPA + mask: 20; explicit masked autograd: 772.0 |

## 5. Block-sparse bwd, N = 16384, d = 64

| Mask | kept | ideal × | v4 sparse bwd ms | PyTorch SDPA + mask ms | explicit masked autograd ms | rel. L2 err (worst) | extra MiB |
|---|---|---|---|---|---|---|---|
| all blocks | 100.0% | 1.0× | 42.873 | 47.042 | 87.215 | v4 sparse bwd: 2.4e-06; PyTorch SDPA + mask: 1.3e-06; explicit masked autograd: 1.1e-06 | v4 sparse bwd: 12; PyTorch SDPA + mask: 20; explicit masked autograd: 3076.0 |
| random 50% | 50.2% | 2.0× | 21.665 | 47.034 | 87.178 | v4 sparse bwd: 1.8e-06; PyTorch SDPA + mask: 1.2e-06; explicit masked autograd: 8.1e-07 | v4 sparse bwd: 12; PyTorch SDPA + mask: 20; explicit masked autograd: 3076.0 |
| random 25% | 25.0% | 4.0× | 11.047 | 47.119 | 87.210 | v4 sparse bwd: 1.3e-06; PyTorch SDPA + mask: 1.2e-06; explicit masked autograd: 6.3e-07 | v4 sparse bwd: 12; PyTorch SDPA + mask: 20; explicit masked autograd: 3076.0 |
| random 10% | 10.3% | 9.7× | 4.684 | 47.226 | 87.150 | v4 sparse bwd: 9.3e-07; PyTorch SDPA + mask: 1.1e-06; explicit masked autograd: 4.9e-07 | v4 sparse bwd: 12; PyTorch SDPA + mask: 20; explicit masked autograd: 3076.0 |
| causal | 50.2% | 2.0× | 21.040 | 47.141 | 87.207 | v4 sparse bwd: 3.0e-06; PyTorch SDPA + mask: 1.2e-06; explicit masked autograd: 1.3e-06 | v4 sparse bwd: 12; PyTorch SDPA + mask: 20; explicit masked autograd: 3076.0 |
| sliding window 2 | 1.2% | 85.5× | 0.624 | 47.199 | 87.108 | v4 sparse bwd: 5.4e-07; PyTorch SDPA + mask: 1.0e-06; explicit masked autograd: 3.9e-07 | v4 sparse bwd: 12; PyTorch SDPA + mask: 20; explicit masked autograd: 3076.0 |

## 5. Block-sparse bwd, N = 16384, d = 128

| Mask | kept | ideal × | v4 sparse bwd ms | PyTorch SDPA + mask ms | explicit masked autograd ms | rel. L2 err (worst) | extra MiB |
|---|---|---|---|---|---|---|---|
| all blocks | 100.0% | 1.0× | 136.0 | 86.033 | 105.1 | v4 sparse bwd: 2.4e-06; PyTorch SDPA + mask: 1.4e-06; explicit masked autograd: 1.1e-06 | v4 sparse bwd: 24; PyTorch SDPA + mask: 40; explicit masked autograd: 3080.0 |
| random 50% | 50.2% | 2.0× | 59.685 | 85.311 | 102.6 | v4 sparse bwd: 1.8e-06; PyTorch SDPA + mask: 1.3e-06; explicit masked autograd: 8.7e-07 | v4 sparse bwd: 24; PyTorch SDPA + mask: 40; explicit masked autograd: 3080.0 |
| random 25% | 25.0% | 4.0× | 29.689 | 85.285 | 102.0 | v4 sparse bwd: 1.3e-06; PyTorch SDPA + mask: 1.2e-06; explicit masked autograd: 7.0e-07 | v4 sparse bwd: 24; PyTorch SDPA + mask: 40; explicit masked autograd: 3080.0 |
| random 10% | 10.3% | 9.7× | 12.557 | 85.339 | 101.7 | v4 sparse bwd: 9.8e-07; PyTorch SDPA + mask: 1.2e-06; explicit masked autograd: 5.8e-07 | v4 sparse bwd: 24; PyTorch SDPA + mask: 40; explicit masked autograd: 3080.0 |
| causal | 50.2% | 2.0× | 58.501 | 85.303 | 102.7 | v4 sparse bwd: 3.0e-06; PyTorch SDPA + mask: 1.2e-06; explicit masked autograd: 1.3e-06 | v4 sparse bwd: 24; PyTorch SDPA + mask: 40; explicit masked autograd: 3080.0 |
| sliding window 2 | 1.2% | 85.5× | 1.747 | 85.308 | 100.1 | v4 sparse bwd: 6.4e-07; PyTorch SDPA + mask: 1.1e-06; explicit masked autograd: 4.8e-07 | v4 sparse bwd: 24; PyTorch SDPA + mask: 40; explicit masked autograd: 3080.0 |

## 6. Block-sparse e2e, N = 4096, d = 64

| Mask | kept | ideal × | sparse K5_CuTe fwd + v4 sparse bwd (attention()) ms | v4 sparse fwd + bwd ms | PyTorch SDPA + mask fwd + bwd ms | rel. L2 err (worst) | extra MiB |
|---|---|---|---|---|---|---|---|
| all blocks | 100.0% | 1.0× | 3.295 | 3.693 | 4.570 | sparse K5_CuTe fwd + v4 sparse bwd: 1.3e-06; v4 sparse fwd + bwd: 1.3e-06; PyTorch SDPA + mask fwd + bwd: 1.2e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 4; v4 sparse fwd + bwd: 4; PyTorch SDPA + mask fwd + bwd: 71 |
| random 50% | 51.5% | 1.9× | 1.864 | 2.080 | 4.425 | sparse K5_CuTe fwd + v4 sparse bwd: 1.0e-06; v4 sparse fwd + bwd: 9.5e-07; PyTorch SDPA + mask fwd + bwd: 1.2e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 4; v4 sparse fwd + bwd: 4; PyTorch SDPA + mask fwd + bwd: 71 |
| random 25% | 26.0% | 3.8× | 0.934 | 1.049 | 4.419 | sparse K5_CuTe fwd + v4 sparse bwd: 8.0e-07; v4 sparse fwd + bwd: 6.9e-07; PyTorch SDPA + mask fwd + bwd: 1.1e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 4; v4 sparse fwd + bwd: 4; PyTorch SDPA + mask fwd + bwd: 71 |
| random 10% | 11.8% | 8.5× | 0.465 | 0.508 | 4.423 | sparse K5_CuTe fwd + v4 sparse bwd: 6.5e-07; v4 sparse fwd + bwd: 5.3e-07; PyTorch SDPA + mask fwd + bwd: 1.1e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 4; v4 sparse fwd + bwd: 4; PyTorch SDPA + mask fwd + bwd: 71 |
| causal | 50.8% | 2.0× | 1.728 | 2.103 | 4.475 | sparse K5_CuTe fwd + v4 sparse bwd: 1.5e-06; v4 sparse fwd + bwd: 1.5e-06; PyTorch SDPA + mask fwd + bwd: 1.1e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 4; v4 sparse fwd + bwd: 4; PyTorch SDPA + mask fwd + bwd: 71 |
| sliding window 2 | 4.6% | 21.7× | 0.176 | 0.191 | 4.420 | sparse K5_CuTe fwd + v4 sparse bwd: 5.4e-07; v4 sparse fwd + bwd: 3.8e-07; PyTorch SDPA + mask fwd + bwd: 1.0e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 4; v4 sparse fwd + bwd: 4; PyTorch SDPA + mask fwd + bwd: 71 |

## 6. Block-sparse e2e, N = 4096, d = 128

| Mask | kept | ideal × | sparse K5_CuTe fwd + v4 sparse bwd (attention()) ms | v4 sparse fwd + bwd ms | PyTorch SDPA + mask fwd + bwd ms | rel. L2 err (worst) | extra MiB |
|---|---|---|---|---|---|---|---|
| all blocks | 100.0% | 1.0× | 8.792 | 9.519 | 7.402 | sparse K5_CuTe fwd + v4 sparse bwd: 1.3e-06; v4 sparse fwd + bwd: 1.3e-06; PyTorch SDPA + mask fwd + bwd: 1.2e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 8; v4 sparse fwd + bwd: 8; PyTorch SDPA + mask fwd + bwd: 76 |
| random 50% | 51.5% | 1.9× | 4.729 | 5.062 | 7.271 | sparse K5_CuTe fwd + v4 sparse bwd: 1.1e-06; v4 sparse fwd + bwd: 9.5e-07; PyTorch SDPA + mask fwd + bwd: 1.2e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 8; v4 sparse fwd + bwd: 8; PyTorch SDPA + mask fwd + bwd: 76 |
| random 25% | 26.0% | 3.8× | 2.545 | 2.655 | 7.271 | sparse K5_CuTe fwd + v4 sparse bwd: 8.4e-07; v4 sparse fwd + bwd: 7.1e-07; PyTorch SDPA + mask fwd + bwd: 1.2e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 8; v4 sparse fwd + bwd: 8; PyTorch SDPA + mask fwd + bwd: 76 |
| random 10% | 11.8% | 8.5× | 1.223 | 1.253 | 7.276 | sparse K5_CuTe fwd + v4 sparse bwd: 7.3e-07; v4 sparse fwd + bwd: 5.5e-07; PyTorch SDPA + mask fwd + bwd: 1.1e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 8; v4 sparse fwd + bwd: 8; PyTorch SDPA + mask fwd + bwd: 76 |
| causal | 50.8% | 2.0× | 4.473 | 5.041 | 7.281 | sparse K5_CuTe fwd + v4 sparse bwd: 1.6e-06; v4 sparse fwd + bwd: 1.5e-06; PyTorch SDPA + mask fwd + bwd: 1.2e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 8; v4 sparse fwd + bwd: 8; PyTorch SDPA + mask fwd + bwd: 76 |
| sliding window 2 | 4.6% | 21.7× | 0.462 | 0.493 | 7.271 | sparse K5_CuTe fwd + v4 sparse bwd: 6.4e-07; v4 sparse fwd + bwd: 4.2e-07; PyTorch SDPA + mask fwd + bwd: 1.1e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 8; v4 sparse fwd + bwd: 8; PyTorch SDPA + mask fwd + bwd: 76 |

## 6. Block-sparse e2e, N = 8192, d = 64

| Mask | kept | ideal × | sparse K5_CuTe fwd + v4 sparse bwd (attention()) ms | v4 sparse fwd + bwd ms | PyTorch SDPA + mask fwd + bwd ms | rel. L2 err (worst) | extra MiB |
|---|---|---|---|---|---|---|---|
| all blocks | 100.0% | 1.0× | 13.148 | 13.946 | 17.744 | sparse K5_CuTe fwd + v4 sparse bwd: 1.7e-06; v4 sparse fwd + bwd: 1.7e-06; PyTorch SDPA + mask fwd + bwd: 1.2e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 8; v4 sparse fwd + bwd: 8; PyTorch SDPA + mask fwd + bwd: 268.1 |
| random 50% | 50.1% | 2.0× | 6.713 | 7.224 | 17.631 | sparse K5_CuTe fwd + v4 sparse bwd: 1.3e-06; v4 sparse fwd + bwd: 1.2e-06; PyTorch SDPA + mask fwd + bwd: 1.2e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 8; v4 sparse fwd + bwd: 8; PyTorch SDPA + mask fwd + bwd: 268.1 |
| random 25% | 25.2% | 4.0× | 3.372 | 3.608 | 17.581 | sparse K5_CuTe fwd + v4 sparse bwd: 1.0e-06; v4 sparse fwd + bwd: 9.3e-07; PyTorch SDPA + mask fwd + bwd: 1.2e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 8; v4 sparse fwd + bwd: 8; PyTorch SDPA + mask fwd + bwd: 268.1 |
| random 10% | 11.0% | 9.1× | 1.556 | 1.667 | 17.536 | sparse K5_CuTe fwd + v4 sparse bwd: 7.4e-07; v4 sparse fwd + bwd: 6.4e-07; PyTorch SDPA + mask fwd + bwd: 1.1e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 8; v4 sparse fwd + bwd: 8; PyTorch SDPA + mask fwd + bwd: 268.1 |
| causal | 50.4% | 2.0× | 6.252 | 7.316 | 17.643 | sparse K5_CuTe fwd + v4 sparse bwd: 2.1e-06; v4 sparse fwd + bwd: 2.1e-06; PyTorch SDPA + mask fwd + bwd: 1.2e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 8; v4 sparse fwd + bwd: 8; PyTorch SDPA + mask fwd + bwd: 268.1 |
| sliding window 2 | 2.3% | 42.9× | 0.327 | 0.349 | 17.532 | sparse K5_CuTe fwd + v4 sparse bwd: 5.3e-07; v4 sparse fwd + bwd: 3.8e-07; PyTorch SDPA + mask fwd + bwd: 1.0e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 8; v4 sparse fwd + bwd: 8; PyTorch SDPA + mask fwd + bwd: 268.1 |

## 6. Block-sparse e2e, N = 8192, d = 128

| Mask | kept | ideal × | sparse K5_CuTe fwd + v4 sparse bwd (attention()) ms | v4 sparse fwd + bwd ms | PyTorch SDPA + mask fwd + bwd ms | rel. L2 err (worst) | extra MiB |
|---|---|---|---|---|---|---|---|
| all blocks | 100.0% | 1.0× | 35.051 | 38.469 | 29.649 | sparse K5_CuTe fwd + v4 sparse bwd: 1.8e-06; v4 sparse fwd + bwd: 1.7e-06; PyTorch SDPA + mask fwd + bwd: 1.3e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 16; v4 sparse fwd + bwd: 16; PyTorch SDPA + mask fwd + bwd: 280.1 |
| random 50% | 50.1% | 2.0× | 17.872 | 19.407 | 29.211 | sparse K5_CuTe fwd + v4 sparse bwd: 1.3e-06; v4 sparse fwd + bwd: 1.3e-06; PyTorch SDPA + mask fwd + bwd: 1.2e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 16; v4 sparse fwd + bwd: 16; PyTorch SDPA + mask fwd + bwd: 280.1 |
| random 25% | 25.2% | 4.0× | 9.190 | 9.885 | 29.192 | sparse K5_CuTe fwd + v4 sparse bwd: 1.1e-06; v4 sparse fwd + bwd: 9.4e-07; PyTorch SDPA + mask fwd + bwd: 1.2e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 16; v4 sparse fwd + bwd: 16; PyTorch SDPA + mask fwd + bwd: 280.1 |
| random 10% | 11.0% | 9.1× | 4.145 | 4.380 | 29.194 | sparse K5_CuTe fwd + v4 sparse bwd: 8.1e-07; v4 sparse fwd + bwd: 6.6e-07; PyTorch SDPA + mask fwd + bwd: 1.2e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 16; v4 sparse fwd + bwd: 16; PyTorch SDPA + mask fwd + bwd: 280.1 |
| causal | 50.4% | 2.0× | 17.305 | 19.382 | 29.237 | sparse K5_CuTe fwd + v4 sparse bwd: 2.2e-06; v4 sparse fwd + bwd: 2.1e-06; PyTorch SDPA + mask fwd + bwd: 1.2e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 16; v4 sparse fwd + bwd: 16; PyTorch SDPA + mask fwd + bwd: 280.1 |
| sliding window 2 | 2.3% | 42.9× | 0.984 | 1.056 | 29.204 | sparse K5_CuTe fwd + v4 sparse bwd: 6.3e-07; v4 sparse fwd + bwd: 4.2e-07; PyTorch SDPA + mask fwd + bwd: 1.1e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 16; v4 sparse fwd + bwd: 16; PyTorch SDPA + mask fwd + bwd: 280.1 |

## 6. Block-sparse e2e, N = 16384, d = 64

| Mask | kept | ideal × | sparse K5_CuTe fwd + v4 sparse bwd (attention()) ms | v4 sparse fwd + bwd ms | PyTorch SDPA + mask fwd + bwd ms | rel. L2 err (worst) | extra MiB |
|---|---|---|---|---|---|---|---|
| all blocks | 100.0% | 1.0× | 52.397 | 56.097 | 72.009 | sparse K5_CuTe fwd + v4 sparse bwd: 2.4e-06; v4 sparse fwd + bwd: 2.4e-06; PyTorch SDPA + mask fwd + bwd: 1.3e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 16; v4 sparse fwd + bwd: 16; PyTorch SDPA + mask fwd + bwd: 1048.1 |
| random 50% | 50.2% | 2.0× | 26.470 | 28.360 | 71.331 | sparse K5_CuTe fwd + v4 sparse bwd: 1.8e-06; v4 sparse fwd + bwd: 1.7e-06; PyTorch SDPA + mask fwd + bwd: 1.2e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 16; v4 sparse fwd + bwd: 16; PyTorch SDPA + mask fwd + bwd: 1048.1 |
| random 25% | 25.0% | 4.0× | 13.337 | 14.249 | 71.202 | sparse K5_CuTe fwd + v4 sparse bwd: 1.3e-06; v4 sparse fwd + bwd: 1.2e-06; PyTorch SDPA + mask fwd + bwd: 1.2e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 16; v4 sparse fwd + bwd: 16; PyTorch SDPA + mask fwd + bwd: 1048.1 |
| random 10% | 10.3% | 9.7× | 5.323 | 5.953 | 70.686 | sparse K5_CuTe fwd + v4 sparse bwd: 9.3e-07; v4 sparse fwd + bwd: 8.5e-07; PyTorch SDPA + mask fwd + bwd: 1.1e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 16; v4 sparse fwd + bwd: 16; PyTorch SDPA + mask fwd + bwd: 1048.1 |
| causal | 50.2% | 2.0× | 25.768 | 28.349 | 71.452 | sparse K5_CuTe fwd + v4 sparse bwd: 3.0e-06; v4 sparse fwd + bwd: 3.0e-06; PyTorch SDPA + mask fwd + bwd: 1.2e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 16; v4 sparse fwd + bwd: 16; PyTorch SDPA + mask fwd + bwd: 1048.1 |
| sliding window 2 | 1.2% | 85.5× | 0.679 | 0.739 | 70.038 | sparse K5_CuTe fwd + v4 sparse bwd: 5.4e-07; v4 sparse fwd + bwd: 3.8e-07; PyTorch SDPA + mask fwd + bwd: 1.0e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 16; v4 sparse fwd + bwd: 16; PyTorch SDPA + mask fwd + bwd: 1048.1 |

## 6. Block-sparse e2e, N = 16384, d = 128

| Mask | kept | ideal × | sparse K5_CuTe fwd + v4 sparse bwd (attention()) ms | v4 sparse fwd + bwd ms | PyTorch SDPA + mask fwd + bwd ms | rel. L2 err (worst) | extra MiB |
|---|---|---|---|---|---|---|---|
| all blocks | 100.0% | 1.0× | 153.8 | 167.7 | 118.2 | sparse K5_CuTe fwd + v4 sparse bwd: 2.4e-06; v4 sparse fwd + bwd: 2.4e-06; PyTorch SDPA + mask fwd + bwd: 1.4e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 32; v4 sparse fwd + bwd: 32; PyTorch SDPA + mask fwd + bwd: 1072.1 |
| random 50% | 50.2% | 2.0× | 70.917 | 77.847 | 116.4 | sparse K5_CuTe fwd + v4 sparse bwd: 1.8e-06; v4 sparse fwd + bwd: 1.7e-06; PyTorch SDPA + mask fwd + bwd: 1.3e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 32; v4 sparse fwd + bwd: 32; PyTorch SDPA + mask fwd + bwd: 1072.1 |
| random 25% | 25.0% | 4.0× | 35.384 | 38.622 | 116.2 | sparse K5_CuTe fwd + v4 sparse bwd: 1.3e-06; v4 sparse fwd + bwd: 1.3e-06; PyTorch SDPA + mask fwd + bwd: 1.2e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 32; v4 sparse fwd + bwd: 32; PyTorch SDPA + mask fwd + bwd: 1072.1 |
| random 10% | 10.3% | 9.7× | 15.023 | 16.122 | 116.2 | sparse K5_CuTe fwd + v4 sparse bwd: 9.8e-07; v4 sparse fwd + bwd: 8.6e-07; PyTorch SDPA + mask fwd + bwd: 1.2e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 32; v4 sparse fwd + bwd: 32; PyTorch SDPA + mask fwd + bwd: 1072.1 |
| causal | 50.2% | 2.0× | 69.528 | 76.939 | 116.9 | sparse K5_CuTe fwd + v4 sparse bwd: 3.0e-06; v4 sparse fwd + bwd: 3.0e-06; PyTorch SDPA + mask fwd + bwd: 1.2e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 32; v4 sparse fwd + bwd: 32; PyTorch SDPA + mask fwd + bwd: 1072.1 |
| sliding window 2 | 1.2% | 85.5× | 1.929 | 2.226 | 115.6 | sparse K5_CuTe fwd + v4 sparse bwd: 6.4e-07; v4 sparse fwd + bwd: 4.2e-07; PyTorch SDPA + mask fwd + bwd: 1.1e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 32; v4 sparse fwd + bwd: 32; PyTorch SDPA + mask fwd + bwd: 1072.1 |

**Input range, sparse forward, V × 1e6 (N = 4096, random 25%)**

| d | Kernel | rel. L2 | non-finite |
|---|---|---|---|
| 64 | sparse K5_CuTe | 5.033e-07 | 0 |
| 64 | v4 sparse | 5.994e-07 | 0 |
| 64 | PyTorch SDPA + mask | 8.319e-07 | 0 |
| 128 | sparse K5_CuTe | 7.764e-07 | 0 |
| 128 | v4 sparse | 6.148e-07 | 0 |
| 128 | PyTorch SDPA + mask | 8.570e-07 | 0 |

**Block-list build time (excluded above)**: N=4096 all blocks block_lists 0.169 ms; N=4096 random 10% block_lists 0.114 ms; N=8192 all blocks block_lists 0.118 ms; N=8192 random 10% block_lists 0.115 ms; N=16384 all blocks block_lists 0.124 ms; N=16384 random 10% block_lists 0.120 ms; N=4096 all blocks block_lists 0.100 ms; N=4096 random 10% block_lists 0.097 ms; N=8192 all blocks block_lists 0.117 ms; N=8192 random 10% block_lists 0.112 ms; N=16384 all blocks block_lists 0.125 ms; N=16384 random 10% block_lists 0.121 ms

## 7. Sparse K5_CuTe launch order: heaviest first vs natural

Same kernel, same blocks; only the order the query blocks are launched in changes (outputs bit-identical).

| d | N | mask | heaviest first ms | natural ms | natural / heaviest first |
|---|---|---|---|---|---|
| 64 | 4096 | causal | 0.328 | 0.390 | 1.190× |
| 64 | 8192 | causal | 1.151 | 1.400 | 1.216× |
| 64 | 16384 | causal | 4.648 | 5.090 | 1.095× |
| 64 | 4096 | random 10% | 0.100 | 0.097 | 0.970× |
| 64 | 8192 | random 10% | 0.299 | 0.294 | 0.983× |
| 64 | 16384 | random 10% | 1.018 | 1.012 | 0.994× |
| 64 | 4096 | random 50% | 0.352 | 0.350 | 0.994× |
| 64 | 8192 | random 50% | 1.236 | 1.246 | 1.008× |
| 64 | 16384 | random 50% | 4.826 | 4.829 | 1.001× |
| 128 | 4096 | causal | 0.736 | 0.883 | 1.199× |
| 128 | 8192 | causal | 2.689 | 3.119 | 1.160× |
| 128 | 16384 | causal | 10.880 | 11.601 | 1.066× |
| 128 | 4096 | random 10% | 0.213 | 0.199 | 0.933× |
| 128 | 8192 | random 10% | 0.643 | 0.657 | 1.022× |
| 128 | 16384 | random 10% | 2.331 | 2.351 | 1.009× |
| 128 | 4096 | random 50% | 0.738 | 0.756 | 1.024× |
| 128 | 8192 | random 50% | 2.774 | 2.847 | 1.026× |
| 128 | 16384 | random 50% | 11.145 | 11.212 | 1.006× |

## 8. Sparse K5_CuTe key-tile size (Bc) sweep

| d | N | mask | Bc a ms | Bc b ms | b / a |
|---|---|---|---|---|---|
| 64 | 4096 | all blocks | Bc=32: 0.592 | Bc=64: 0.634 | 1.071× |
| 64 | 4096 | causal | Bc=32: 0.305 | Bc=64: 0.352 | 1.154× |
| 64 | 4096 | random 10% | Bc=32: 0.093 | Bc=64: 0.105 | 1.132× |
| 64 | 4096 | random 25% | Bc=32: 0.179 | Bc=64: 0.205 | 1.143× |
| 64 | 4096 | random 50% | Bc=32: 0.332 | Bc=64: 0.364 | 1.097× |
| 64 | 4096 | sliding window 2 | Bc=32: 0.043 | Bc=64: 0.041 | 0.953× |
| 64 | 16384 | all blocks | Bc=32: 9.505 | Bc=64: 10.211 | 1.074× |
| 64 | 16384 | causal | Bc=32: 4.586 | Bc=64: 5.136 | 1.120× |
| 64 | 16384 | random 10% | Bc=32: 1.012 | Bc=64: 1.101 | 1.088× |
| 64 | 16384 | random 25% | Bc=32: 2.381 | Bc=64: 2.631 | 1.105× |
| 64 | 16384 | random 50% | Bc=32: 4.793 | Bc=64: 5.225 | 1.090× |
| 64 | 16384 | sliding window 2 | Bc=32: 0.122 | Bc=64: 0.151 | 1.239× |
| 128 | 4096 | all blocks | Bc=16: 1.437 | Bc=32: 1.514 | 1.054× |
| 128 | 4096 | causal | Bc=16: 0.721 | Bc=32: 0.779 | 1.080× |
| 128 | 4096 | random 10% | Bc=16: 0.214 | Bc=32: 0.226 | 1.057× |
| 128 | 4096 | random 25% | Bc=16: 0.421 | Bc=32: 0.449 | 1.067× |
| 128 | 4096 | random 50% | Bc=16: 0.808 | Bc=32: 0.827 | 1.024× |
| 128 | 4096 | sliding window 2 | Bc=16: 0.088 | Bc=32: 0.083 | 0.941× |
| 128 | 16384 | all blocks | Bc=16: 23.961 | Bc=32: 22.248 | 0.929× |
| 128 | 16384 | causal | Bc=16: 11.690 | Bc=32: 11.118 | 0.951× |
| 128 | 16384 | random 10% | Bc=16: 2.326 | Bc=32: 2.682 | 1.153× |
| 128 | 16384 | random 25% | Bc=16: 5.985 | Bc=32: 5.935 | 0.992× |
| 128 | 16384 | random 50% | Bc=16: 12.095 | Bc=32: 11.409 | 0.943× |
| 128 | 16384 | sliding window 2 | Bc=16: 0.296 | Bc=32: 0.321 | 1.083× |
