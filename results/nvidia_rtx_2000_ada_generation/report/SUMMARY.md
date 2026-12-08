# Report tables (report)

`env_start.txt`: secb1013u-d10 · Mon Dec  7 09:18:07 PM MST 2026 · NVIDIA RTX 2000 Ada Generation, 595.112.07, 3105 MHz, 30

`env_end.txt`: Mon Dec  7 09:26:37 PM MST 2026

Times: median over 3 rounds of the median of 8 (N = 16384), 20 (N ≤ 4096) or 50 (N = 1024) launches, after 3 warm-up launches. Memory: peak extra allocation of one call. Error: against a float64 reference (row chunks). Masks and block lists are built outside every timed region.

## 1. Dense forward, N = 16384

| Kernel | d=64 ms | × SDPA | d=128 ms | × SDPA | rel. L2 err (64 / 128) | max abs err (64 / 128) | V×1e6 rel. L2 (64 / 128) | extra MiB (64 / 128) | round spread (64 / 128) |
|---|---|---|---|---|---|---|---|---|---|
| K1 (fwd_v1) | 44.67 | 0.33× | 90.66 | 0.24× | 2.330e-06 / 2.347e-06 | 4.063e-07 / 3.809e-07 | 1.196e-06 / 1.244e-06 | 4.0 / 8.0 | 0.0% / 0.6% |
| K2 (fwd_v2) | 18.51 | 0.80× | 52.83 | 0.41× | 2.294e-06 / 2.298e-06 | 3.858e-07 / 3.797e-07 | 1.163e-06 / 1.184e-06 | 4.0 / 8.0 | 1.3% / 1.1% |
| K3 (fwd_v3) | 12.66 | 1.17× | – | – | 2.297e-06 / – | 3.784e-07 / – | 1.164e-06 / – | 4.0 / – | 1.1% / – |
| v4 (fwd_v4) | 12.65 | 1.17× | 37.00 | 0.59× | 2.297e-06 / 2.300e-06 | 3.784e-07 / 3.872e-07 | 1.164e-06 / 1.185e-06 | 4.1 / 8.1 | 0.8% / 0.6% |
| K4 (CuTe base) | 10.43 | 1.42× | 21.25 | 1.02× | 7.418e-07 / 9.584e-07 | 1.515e-07 / 1.256e-07 | 6.398e-07 / 8.479e-07 | 4.1 / 8.1 | 0.1% / 0.7% |
| K4 +padding | 10.49 | 1.41× | 21.66 | 1.00× | 7.418e-07 / 9.584e-07 | 1.515e-07 / 1.256e-07 | 6.398e-07 / 8.479e-07 | 4.1 / 8.1 | 0.1% / 1.6% |
| K4 +overlap | 9.59 | 1.55× | 18.51 | 1.18× | 7.418e-07 / 9.584e-07 | 1.515e-07 / 1.256e-07 | 6.398e-07 / 8.479e-07 | 4.1 / 8.1 | 1.4% / 1.3% |
| K4 +Q in registers | 8.96 | 1.65× | – | – | 7.418e-07 / – | 1.515e-07 / – | 6.398e-07 / – | 4.1 / – | 0.8% / – |
| K5_CuTe (ablation build) | 8.86 | 1.67× | 18.46 | 1.18× | 7.418e-07 / 9.584e-07 | 1.515e-07 / 1.256e-07 | 6.104e-07 / 8.200e-07 | 4.1 / 8.1 | 0.7% / 0.7% |
| K5_CuTe 1 product | 3.76 | 3.95× | 10.91 | 2.00× | 4.247e-04 / 4.202e-04 | 3.833e-05 / 3.608e-05 | 4.361e-04 / 4.177e-04 | 4.1 / 8.1 | 3.2% / 0.9% |
| K5_CuTe (library fwd_cute) | 8.96 | 1.66× | 18.42 | 1.18× | 7.418e-07 / 9.584e-07 | 1.515e-07 / 1.256e-07 | 6.104e-07 / 8.200e-07 | 4.1 / 8.1 | 0.8% / 0.9% |
| PyTorch SDPA | 14.83 | 1.00× | 21.77 | 1.00× | 1.038e-06 / 1.061e-06 | 1.601e-07 / 1.734e-07 | 9.165e-07 / 9.475e-07 | 4.0 / 8.0 | 0.7% / 0.6% |
| naive (materialized CUDA) | 72.72 | 0.20× | 132.0 | 0.16× | 2.300e-06 / 2.322e-06 | 4.298e-07 / 4.057e-07 | 1.192e-06 / 1.232e-06 | 1028.1 / 1032.1 | 0.8% / 0.5% |
| explicit PyTorch | 33.10 | 0.45× | 44.34 | 0.49× | 5.250e-07 / 5.991e-07 | 7.495e-08 / 8.550e-08 | 5.662e-07 / 7.843e-07 | 2052.0 / 2056.0 | 0.3% / 0.4% |
| K3 (fwd_v3, BR_ROWS=64) | – | – | 29.79 | 0.73× | – / 2.300e-06 | – / 3.872e-07 | – / 1.185e-06 | – / 8.0 | – / 0.8% |
| K3 32 rows (fwd_v3 default) | – | – | 37.08 | 0.59× | – / 2.300e-06 | – / 3.872e-07 | – / 1.185e-06 | – / 8.0 | – / 0.9% |

**Dense forward vs N, d = 64** (ms)

| Kernel | 1024 | 2048 | 4096 | 8192 | 16384 |
|---|---|---|---|---|---|
| K1 (fwd_v1) | 0.297 | 0.736 | 2.883 | 11.311 | 44.666 |
| K2 (fwd_v2) | 0.121 | 0.285 | 1.109 | 4.563 | 18.508 |
| K3 (fwd_v3) | 0.092 | 0.259 | 1.072 | 3.247 | 12.664 |
| v4 (fwd_v4) | 0.093 | 0.260 | 1.022 | 3.192 | 12.649 |
| K4 (CuTe base) | 0.111 | 0.216 | 0.846 | 2.631 | 10.434 |
| K4 +padding | 0.107 | 0.212 | 0.842 | 2.625 | 10.490 |
| K4 +overlap | 0.100 | 0.196 | 0.764 | 2.341 | 9.589 |
| K4 +Q in registers | 0.095 | 0.185 | 0.722 | 2.253 | 8.965 |
| K5_CuTe (ablation build) | 0.050 | 0.150 | 0.549 | 2.242 | 8.863 |
| K5_CuTe 1 product | 0.031 | 0.072 | 0.238 | 0.924 | 3.756 |
| K5_CuTe (library fwd_cute) | 0.051 | 0.152 | 0.560 | 2.236 | 8.955 |
| PyTorch SDPA | 0.116 | 0.309 | 0.987 | 3.700 | 14.828 |
| naive (materialized CUDA) | 0.284 | 1.061 | 4.587 | 18.201 | 72.722 |
| explicit PyTorch | 0.071 | 0.397 | 2.061 | 8.155 | 33.102 |
| K3 (fwd_v3, BR_ROWS=64) | – | – | – | – | – |
| K3 32 rows (fwd_v3 default) | – | – | – | – | – |

**Dense forward vs N, d = 128** (ms)

| Kernel | 1024 | 2048 | 4096 | 8192 | 16384 |
|---|---|---|---|---|---|
| K1 (fwd_v1) | 0.563 | 1.494 | 5.878 | 23.189 | 90.657 |
| K2 (fwd_v2) | 0.322 | 0.839 | 3.354 | 13.434 | 52.830 |
| K3 (fwd_v3) | – | – | – | – | – |
| v4 (fwd_v4) | 0.200 | 0.773 | 2.322 | 9.251 | 36.996 |
| K4 (CuTe base) | 0.211 | 0.420 | 1.669 | 5.195 | 21.246 |
| K4 +padding | 0.210 | 0.422 | 1.702 | 5.418 | 21.663 |
| K4 +overlap | 0.188 | 0.372 | 1.460 | 4.626 | 18.506 |
| K4 +Q in registers | – | – | – | – | – |
| K5_CuTe (ablation build) | 0.092 | 0.294 | 1.104 | 4.626 | 18.460 |
| K5_CuTe 1 product | 0.056 | 0.171 | 0.654 | 2.585 | 10.907 |
| K5_CuTe (library fwd_cute) | 0.091 | 0.292 | 1.177 | 4.700 | 18.422 |
| PyTorch SDPA | 0.129 | 0.472 | 1.429 | 5.564 | 21.770 |
| naive (materialized CUDA) | 0.523 | 2.005 | 8.267 | 32.961 | 132.0 |
| explicit PyTorch | 0.108 | 0.531 | 2.525 | 10.237 | 44.345 |
| K3 (fwd_v3, BR_ROWS=64) | 0.168 | 0.623 | 1.874 | 7.458 | 29.791 |
| K3 32 rows (fwd_v3 default) | 0.201 | 0.774 | 2.326 | 9.268 | 37.078 |

## 2. Dense backward (forward outside the timer; O, L from K5_CuTe), N = 16384

| Kernel | d=64 ms | × SDPA | d=128 ms | × SDPA | worst rel. L2 of dQ,dK,dV (64 / 128) | worst max-rel (64 / 128) | extra MiB (64 / 128) |
|---|---|---|---|---|---|---|---|
| bwd v1 | 145.5 | 0.31× | 348.9 | 0.24× | 2.4e-06 / 2.5e-06 | 5.6e-06 / 5.6e-06 | 12.1 / 24.1 |
| bwd v2 | 91.18 | 0.49× | 361.8 | 0.23× | 2.4e-06 / 2.4e-06 | 6.5e-06 / 6.1e-06 | 12.1 / 24.1 |
| bwd v3 | 61.13 | 0.73× | 154.9 | 0.54× | 2.4e-06 / 2.4e-06 | 6.5e-06 / 6.1e-06 | 12.1 / 24.1 |
| bwd v4 (library) | 42.05 | 1.06× | 123.2 | 0.68× | 2.4e-06 / 2.4e-06 | 4.9e-06 / 5.2e-06 | 12.1 / 24.1 |
| bwd_cute (tensor cores) | 26.25 | 1.69× | 65.56 | 1.27× | 8.6e-07 / 1.1e-06 | 3.1e-06 / 3.6e-06 | 12.1 / 24.1 |
| PyTorch SDPA | 44.41 | 1.00× | 83.35 | 1.00× | 1.3e-06 / 1.4e-06 | 3.2e-06 / 3.7e-06 | 20.1 / 40.1 |
| explicit autograd | 65.22 | 0.68× | 86.51 | 0.96× | 1.1e-06 / 1.1e-06 | 1.6e-06 / 1.6e-06 | 3076.0 / 3080.0 |

**2. Dense backward (forward outside the timer; O, L from K5_CuTe) vs N, d = 64** (ms)

| Kernel | 1024 | 2048 | 4096 | 8192 | 16384 |
|---|---|---|---|---|---|
| bwd v1 | 0.804 | 2.364 | 9.249 | 36.598 | 145.5 |
| bwd v2 | 0.489 | 1.914 | 5.733 | 22.855 | 91.177 |
| bwd v3 | 0.326 | 1.254 | 3.817 | 15.263 | 61.133 |
| bwd v4 (library) | 0.231 | 0.888 | 2.653 | 10.568 | 42.054 |
| bwd_cute (tensor cores) | 0.181 | 0.524 | 1.673 | 6.533 | 26.250 |
| PyTorch SDPA | 0.320 | 1.243 | 3.114 | 11.367 | 44.414 |
| explicit autograd | 0.149 | 0.982 | 4.282 | 16.494 | 65.215 |

**2. Dense backward (forward outside the timer; O, L from K5_CuTe) vs N, d = 128** (ms)

| Kernel | 1024 | 2048 | 4096 | 8192 | 16384 |
|---|---|---|---|---|---|
| bwd v1 | 1.496 | 5.688 | 22.471 | 89.220 | 348.9 |
| bwd v2 | 1.463 | 5.794 | 23.103 | 92.172 | 361.8 |
| bwd v3 | 0.821 | 2.446 | 9.699 | 38.786 | 154.9 |
| bwd v4 (library) | 0.588 | 1.736 | 6.871 | 27.548 | 123.2 |
| bwd_cute (tensor cores) | 0.330 | 1.264 | 3.832 | 15.311 | 65.562 |
| PyTorch SDPA | 0.517 | 2.014 | 5.475 | 20.827 | 83.354 |
| explicit autograd | 0.235 | 1.300 | 5.251 | 20.736 | 86.513 |

## 3. Dense forward + backward, N = 16384

| Kernel | d=64 ms | × SDPA | d=128 ms | × SDPA | worst rel. L2 of dQ,dK,dV (64 / 128) | worst max-rel (64 / 128) | extra MiB (64 / 128) |
|---|---|---|---|---|---|---|---|
| K5_CuTe fwd + bwd v4 (attention()) | 51.40 | 1.15× | 142.4 | 0.74× | 2.4e-06 / 2.4e-06 | 4.9e-06 / 5.2e-06 | 16.1 / 32.1 |
| K5_CuTe fwd + bwd_cute | 35.33 | 1.67× | 84.75 | 1.25× | 8.6e-07 / 1.1e-06 | 3.3e-06 / 3.7e-06 | 16.1 / 32.1 |
| v4 fwd + bwd v4 | 55.42 | 1.07× | 162.3 | 0.65× | 2.4e-06 / 2.4e-06 | 5.6e-06 / 5.3e-06 | 16.1 / 32.1 |
| PyTorch SDPA fwd + bwd | 59.16 | 1.00× | 106.0 | 1.00× | 1.3e-06 / 1.4e-06 | 3.2e-06 / 3.7e-06 | 24.1 / 48.1 |

**3. Dense forward + backward vs N, d = 64** (ms)

| Kernel | 1024 | 2048 | 4096 | 8192 | 16384 |
|---|---|---|---|---|---|
| K5_CuTe fwd + bwd v4 (attention()) | 0.277 | 1.065 | 3.296 | 12.977 | 51.397 |
| K5_CuTe fwd + bwd_cute | 0.227 | 0.672 | 2.229 | 8.770 | 35.335 |
| v4 fwd + bwd v4 | 0.315 | 1.142 | 3.712 | 13.883 | 55.425 |
| PyTorch SDPA fwd + bwd | 0.372 | 1.265 | 3.785 | 14.605 | 59.164 |

**3. Dense forward + backward vs N, d = 128** (ms)

| Kernel | 1024 | 2048 | 4096 | 8192 | 16384 |
|---|---|---|---|---|---|
| K5_CuTe fwd + bwd v4 (attention()) | 0.706 | 2.164 | 8.161 | 32.316 | 142.4 |
| K5_CuTe fwd + bwd_cute | 0.416 | 1.586 | 5.005 | 19.978 | 84.746 |
| v4 fwd + bwd v4 | 0.782 | 2.511 | 9.242 | 37.156 | 162.3 |
| PyTorch SDPA fwd + bwd | 0.586 | 2.193 | 6.544 | 25.959 | 106.0 |

## 4. Block-sparse fwd, N = 4096, d = 64

Dense references (dense-forward section of the same run; its rounds agree to ~1%): K5_CuTe 0.560 ms, v4 1.022 ms. Speedups within ~5% of the ideal are at the ideal within measurement noise.

| Mask | kept | ideal × | sparse K5_CuTe ms | v4 sparse ms | PyTorch SDPA + mask ms | sparse K5 × dense K5 | v4 sparse × dense v4 | rel. L2 err (worst) | extra MiB |
|---|---|---|---|---|---|---|---|---|---|
| all blocks | 100.0% | 1.0× | 0.562 | 1.023 | 1.561 | 1.00× | 1.00× | sparse K5_CuTe: 5.5e-07; v4 sparse: 1.2e-06; PyTorch SDPA + mask: 9.1e-07 | sparse K5_CuTe: 3; v4 sparse: 1; PyTorch SDPA + mask: 65 |
| random 50% | 51.5% | 1.9× | 0.320 | 0.566 | 1.560 | 1.75× | 1.81× | sparse K5_CuTe: 5.2e-07; v4 sparse: 8.3e-07; PyTorch SDPA + mask: 8.7e-07 | sparse K5_CuTe: 3; v4 sparse: 1; PyTorch SDPA + mask: 65 |
| random 25% | 26.0% | 3.8× | 0.171 | 0.284 | 1.545 | 3.28× | 3.59× | sparse K5_CuTe: 5.0e-07; v4 sparse: 6.0e-07; PyTorch SDPA + mask: 8.3e-07 | sparse K5_CuTe: 3; v4 sparse: 1; PyTorch SDPA + mask: 65 |
| random 10% | 11.8% | 8.5× | 0.089 | 0.124 | 1.541 | 6.32× | 8.25× | sparse K5_CuTe: 4.8e-07; v4 sparse: 4.1e-07; PyTorch SDPA + mask: 7.9e-07 | sparse K5_CuTe: 3; v4 sparse: 1; PyTorch SDPA + mask: 65 |
| causal | 50.8% | 2.0× | 0.289 | 0.660 | 1.541 | 1.94× | 1.55× | sparse K5_CuTe: 4.7e-07; v4 sparse: 5.6e-07; PyTorch SDPA + mask: 7.9e-07 | sparse K5_CuTe: 3; v4 sparse: 1; PyTorch SDPA + mask: 65 |
| sliding window 2 | 4.6% | 21.7× | 0.041 | 0.056 | 1.536 | 13.66× | 18.15× | sparse K5_CuTe: 4.5e-07; v4 sparse: 2.9e-07; PyTorch SDPA + mask: 7.5e-07 | sparse K5_CuTe: 3; v4 sparse: 1; PyTorch SDPA + mask: 65 |

## 4. Block-sparse fwd, N = 4096, d = 128

Dense references (dense-forward section of the same run; its rounds agree to ~1%): K5_CuTe 1.177 ms, v4 2.322 ms. Speedups within ~5% of the ideal are at the ideal within measurement noise.

| Mask | kept | ideal × | sparse K5_CuTe ms | v4 sparse ms | PyTorch SDPA + mask ms | sparse K5 × dense K5 | v4 sparse × dense v4 | rel. L2 err (worst) | extra MiB |
|---|---|---|---|---|---|---|---|---|---|
| all blocks | 100.0% | 1.0× | 1.359 | 2.426 | 2.078 | 0.87× | 0.96× | sparse K5_CuTe: 8.0e-07; v4 sparse: 1.2e-06; PyTorch SDPA + mask: 9.5e-07 | sparse K5_CuTe: 6; v4 sparse: 2; PyTorch SDPA + mask: 66 |
| random 50% | 51.5% | 1.9× | 0.742 | 1.326 | 2.061 | 1.58× | 1.75× | sparse K5_CuTe: 7.7e-07; v4 sparse: 8.5e-07; PyTorch SDPA + mask: 8.9e-07 | sparse K5_CuTe: 6; v4 sparse: 2; PyTorch SDPA + mask: 66 |
| random 25% | 26.0% | 3.8× | 0.388 | 0.651 | 2.034 | 3.04× | 3.57× | sparse K5_CuTe: 7.4e-07; v4 sparse: 6.1e-07; PyTorch SDPA + mask: 8.6e-07 | sparse K5_CuTe: 6; v4 sparse: 2; PyTorch SDPA + mask: 66 |
| random 10% | 11.8% | 8.5× | 0.196 | 0.288 | 2.008 | 6.00× | 8.08× | sparse K5_CuTe: 7.1e-07; v4 sparse: 4.3e-07; PyTorch SDPA + mask: 8.2e-07 | sparse K5_CuTe: 6; v4 sparse: 2; PyTorch SDPA + mask: 66 |
| causal | 50.8% | 2.0× | 0.680 | 1.551 | 2.035 | 1.73× | 1.50× | sparse K5_CuTe: 7.1e-07; v4 sparse: 5.8e-07; PyTorch SDPA + mask: 8.5e-07 | sparse K5_CuTe: 6; v4 sparse: 2; PyTorch SDPA + mask: 66 |
| sliding window 2 | 4.6% | 21.7× | 0.081 | 0.108 | 1.996 | 14.56× | 21.40× | sparse K5_CuTe: 6.7e-07; v4 sparse: 3.2e-07; PyTorch SDPA + mask: 8.0e-07 | sparse K5_CuTe: 6; v4 sparse: 2; PyTorch SDPA + mask: 66 |

## 4. Block-sparse fwd, N = 8192, d = 64

Dense references (dense-forward section of the same run; its rounds agree to ~1%): K5_CuTe 2.236 ms, v4 3.192 ms. Speedups within ~5% of the ideal are at the ideal within measurement noise.

| Mask | kept | ideal × | sparse K5_CuTe ms | v4 sparse ms | PyTorch SDPA + mask ms | sparse K5 × dense K5 | v4 sparse × dense v4 | rel. L2 err (worst) | extra MiB |
|---|---|---|---|---|---|---|---|---|---|
| all blocks | 100.0% | 1.0× | 2.350 | 3.346 | 6.131 | 0.95× | 0.95× | sparse K5_CuTe: 6.4e-07; v4 sparse: 1.6e-06; PyTorch SDPA + mask: 9.5e-07 | sparse K5_CuTe: 2; v4 sparse: 2; PyTorch SDPA + mask: 258.0 |
| random 50% | 50.1% | 2.0× | 1.187 | 1.693 | 6.103 | 1.88× | 1.89× | sparse K5_CuTe: 5.8e-07; v4 sparse: 1.2e-06; PyTorch SDPA + mask: 8.9e-07 | sparse K5_CuTe: 2; v4 sparse: 2; PyTorch SDPA + mask: 258.0 |
| random 25% | 25.2% | 4.0× | 0.624 | 0.852 | 6.059 | 3.58× | 3.75× | sparse K5_CuTe: 5.4e-07; v4 sparse: 8.3e-07; PyTorch SDPA + mask: 8.5e-07 | sparse K5_CuTe: 2; v4 sparse: 2; PyTorch SDPA + mask: 258.0 |
| random 10% | 11.0% | 9.1× | 0.280 | 0.392 | 6.033 | 7.99× | 8.14× | sparse K5_CuTe: 5.1e-07; v4 sparse: 5.5e-07; PyTorch SDPA + mask: 8.2e-07 | sparse K5_CuTe: 2; v4 sparse: 2; PyTorch SDPA + mask: 258.0 |
| causal | 50.4% | 2.0× | 1.067 | 2.061 | 6.011 | 2.10× | 1.55× | sparse K5_CuTe: 5.2e-07; v4 sparse: 7.2e-07; PyTorch SDPA + mask: 8.3e-07 | sparse K5_CuTe: 2; v4 sparse: 2; PyTorch SDPA + mask: 258.0 |
| sliding window 2 | 2.3% | 42.9× | 0.061 | 0.084 | 5.961 | 36.42× | 38.04× | sparse K5_CuTe: 4.6e-07; v4 sparse: 3.0e-07; PyTorch SDPA + mask: 7.5e-07 | sparse K5_CuTe: 2; v4 sparse: 2; PyTorch SDPA + mask: 258.0 |

## 4. Block-sparse fwd, N = 8192, d = 128

Dense references (dense-forward section of the same run; its rounds agree to ~1%): K5_CuTe 4.700 ms, v4 9.251 ms. Speedups within ~5% of the ideal are at the ideal within measurement noise.

| Mask | kept | ideal × | sparse K5_CuTe ms | v4 sparse ms | PyTorch SDPA + mask ms | sparse K5 × dense K5 | v4 sparse × dense v4 | rel. L2 err (worst) | extra MiB |
|---|---|---|---|---|---|---|---|---|---|
| all blocks | 100.0% | 1.0× | 5.148 | 9.032 | 8.181 | 0.91× | 1.02× | sparse K5_CuTe: 8.8e-07; v4 sparse: 1.6e-06; PyTorch SDPA + mask: 9.7e-07 | sparse K5_CuTe: 4; v4 sparse: 4; PyTorch SDPA + mask: 260.0 |
| random 50% | 50.1% | 2.0× | 2.815 | 4.884 | 8.137 | 1.67× | 1.89× | sparse K5_CuTe: 8.4e-07; v4 sparse: 1.2e-06; PyTorch SDPA + mask: 9.2e-07 | sparse K5_CuTe: 4; v4 sparse: 4; PyTorch SDPA + mask: 260.0 |
| random 25% | 25.2% | 4.0× | 1.396 | 2.670 | 8.191 | 3.37× | 3.46× | sparse K5_CuTe: 8.0e-07; v4 sparse: 8.4e-07; PyTorch SDPA + mask: 8.8e-07 | sparse K5_CuTe: 4; v4 sparse: 4; PyTorch SDPA + mask: 260.0 |
| random 10% | 11.0% | 9.1× | 0.644 | 1.002 | 8.067 | 7.30× | 9.23× | sparse K5_CuTe: 7.6e-07; v4 sparse: 5.7e-07; PyTorch SDPA + mask: 8.5e-07 | sparse K5_CuTe: 4; v4 sparse: 4; PyTorch SDPA + mask: 260.0 |
| causal | 50.4% | 2.0× | 2.645 | 5.269 | 8.067 | 1.78× | 1.76× | sparse K5_CuTe: 7.5e-07; v4 sparse: 7.3e-07; PyTorch SDPA + mask: 8.4e-07 | sparse K5_CuTe: 4; v4 sparse: 4; PyTorch SDPA + mask: 260.0 |
| sliding window 2 | 2.3% | 42.9× | 0.133 | 0.210 | 7.958 | 35.31× | 44.07× | sparse K5_CuTe: 6.9e-07; v4 sparse: 3.2e-07; PyTorch SDPA + mask: 7.9e-07 | sparse K5_CuTe: 4; v4 sparse: 4; PyTorch SDPA + mask: 260.0 |

## 4. Block-sparse fwd, N = 16384, d = 64

Dense references (dense-forward section of the same run; its rounds agree to ~1%): K5_CuTe 8.955 ms, v4 12.649 ms. Speedups within ~5% of the ideal are at the ideal within measurement noise.

| Mask | kept | ideal × | sparse K5_CuTe ms | v4 sparse ms | PyTorch SDPA + mask ms | sparse K5 × dense K5 | v4 sparse × dense v4 | rel. L2 err (worst) | extra MiB |
|---|---|---|---|---|---|---|---|---|---|
| all blocks | 100.0% | 1.0× | 9.649 | 13.236 | 24.691 | 0.93× | 0.96× | sparse K5_CuTe: 7.4e-07; v4 sparse: 2.3e-06; PyTorch SDPA + mask: 1.0e-06 | sparse K5_CuTe: 4; v4 sparse: 4; PyTorch SDPA + mask: 1028.0 |
| random 50% | 50.2% | 2.0× | 4.598 | 7.419 | 24.512 | 1.95× | 1.70× | sparse K5_CuTe: 6.4e-07; v4 sparse: 1.6e-06; PyTorch SDPA + mask: 9.5e-07 | sparse K5_CuTe: 4; v4 sparse: 4; PyTorch SDPA + mask: 1028.0 |
| random 25% | 25.0% | 4.0× | 2.230 | 3.732 | 24.497 | 4.02× | 3.39× | sparse K5_CuTe: 5.8e-07; v4 sparse: 1.2e-06; PyTorch SDPA + mask: 8.9e-07 | sparse K5_CuTe: 4; v4 sparse: 4; PyTorch SDPA + mask: 1028.0 |
| random 10% | 10.3% | 9.7× | 0.936 | 1.313 | 24.391 | 9.56× | 9.64× | sparse K5_CuTe: 5.3e-07; v4 sparse: 7.5e-07; PyTorch SDPA + mask: 8.4e-07 | sparse K5_CuTe: 4; v4 sparse: 4; PyTorch SDPA + mask: 1028.0 |
| causal | 50.2% | 2.0× | 4.609 | 8.208 | 24.463 | 1.94× | 1.54× | sparse K5_CuTe: 5.2e-07; v4 sparse: 9.4e-07; PyTorch SDPA + mask: 8.2e-07 | sparse K5_CuTe: 4; v4 sparse: 4; PyTorch SDPA + mask: 1028.0 |
| sliding window 2 | 1.2% | 85.5× | 0.116 | 0.161 | 24.090 | 77.40× | 78.47× | sparse K5_CuTe: 4.6e-07; v4 sparse: 3.0e-07; PyTorch SDPA + mask: 7.5e-07 | sparse K5_CuTe: 4; v4 sparse: 4; PyTorch SDPA + mask: 1028.0 |

## 4. Block-sparse fwd, N = 16384, d = 128

Dense references (dense-forward section of the same run; its rounds agree to ~1%): K5_CuTe 18.422 ms, v4 36.996 ms. Speedups within ~5% of the ideal are at the ideal within measurement noise.

| Mask | kept | ideal × | sparse K5_CuTe ms | v4 sparse ms | PyTorch SDPA + mask ms | sparse K5 × dense K5 | v4 sparse × dense v4 | rel. L2 err (worst) | extra MiB |
|---|---|---|---|---|---|---|---|---|---|
| all blocks | 100.0% | 1.0× | 21.192 | 35.771 | 32.540 | 0.87× | 1.03× | sparse K5_CuTe: 9.6e-07; v4 sparse: 2.3e-06; PyTorch SDPA + mask: 1.1e-06 | sparse K5_CuTe: 8; v4 sparse: 8; PyTorch SDPA + mask: 1032.0 |
| random 50% | 50.2% | 2.0× | 12.189 | 17.988 | 32.236 | 1.51× | 2.06× | sparse K5_CuTe: 8.8e-07; v4 sparse: 1.6e-06; PyTorch SDPA + mask: 9.7e-07 | sparse K5_CuTe: 8; v4 sparse: 8; PyTorch SDPA + mask: 1032.0 |
| random 25% | 25.0% | 4.0× | 6.736 | 9.775 | 32.052 | 2.73× | 3.78× | sparse K5_CuTe: 8.3e-07; v4 sparse: 1.2e-06; PyTorch SDPA + mask: 9.1e-07 | sparse K5_CuTe: 8; v4 sparse: 8; PyTorch SDPA + mask: 1032.0 |
| random 10% | 10.3% | 9.7× | 2.315 | 4.367 | 31.943 | 7.96× | 8.47× | sparse K5_CuTe: 7.8e-07; v4 sparse: 7.6e-07; PyTorch SDPA + mask: 8.7e-07 | sparse K5_CuTe: 8; v4 sparse: 8; PyTorch SDPA + mask: 1032.0 |
| causal | 50.2% | 2.0× | 11.868 | 18.695 | 32.181 | 1.55× | 1.98× | sparse K5_CuTe: 7.8e-07; v4 sparse: 9.6e-07; PyTorch SDPA + mask: 8.7e-07 | sparse K5_CuTe: 8; v4 sparse: 8; PyTorch SDPA + mask: 1032.0 |
| sliding window 2 | 1.2% | 85.5× | 0.304 | 0.460 | 31.901 | 60.68× | 80.46× | sparse K5_CuTe: 6.7e-07; v4 sparse: 3.2e-07; PyTorch SDPA + mask: 7.9e-07 | sparse K5_CuTe: 8; v4 sparse: 8; PyTorch SDPA + mask: 1032.0 |

## 5. Block-sparse bwd, N = 4096, d = 64

| Mask | kept | ideal × | v4 sparse bwd ms | bwd_cute sparse ms | PyTorch SDPA + mask ms | explicit masked autograd ms | rel. L2 err (worst) | extra MiB |
|---|---|---|---|---|---|---|---|---|
| all blocks | 100.0% | 1.0× | 2.761 | 1.625 | 3.337 | 5.662 | v4 sparse bwd: 1.3e-06; bwd_cute sparse: 7.3e-07; PyTorch SDPA + mask: 1.2e-06; explicit masked autograd: 5.8e-07 | v4 sparse bwd: 3; bwd_cute sparse: 3; PyTorch SDPA + mask: 6; explicit masked autograd: 193.0 |
| random 50% | 51.5% | 1.9× | 1.632 | 0.969 | 3.313 | 5.659 | v4 sparse bwd: 1.0e-06; bwd_cute sparse: 7.1e-07; PyTorch SDPA + mask: 1.2e-06; explicit masked autograd: 4.8e-07 | v4 sparse bwd: 3; bwd_cute sparse: 3; PyTorch SDPA + mask: 6; explicit masked autograd: 193.0 |
| random 25% | 26.0% | 3.8× | 0.827 | 0.540 | 3.321 | 5.654 | v4 sparse bwd: 8.0e-07; bwd_cute sparse: 6.8e-07; PyTorch SDPA + mask: 1.1e-06; explicit masked autograd: 4.2e-07 | v4 sparse bwd: 3; bwd_cute sparse: 3; PyTorch SDPA + mask: 6; explicit masked autograd: 193.0 |
| random 10% | 11.8% | 8.5× | 0.403 | 0.253 | 3.307 | 5.651 | v4 sparse bwd: 6.5e-07; bwd_cute sparse: 6.4e-07; PyTorch SDPA + mask: 1.1e-06; explicit masked autograd: 3.7e-07 | v4 sparse bwd: 3; bwd_cute sparse: 3; PyTorch SDPA + mask: 6; explicit masked autograd: 193.0 |
| causal | 50.8% | 2.0× | 1.518 | 1.035 | 3.311 | 5.661 | v4 sparse bwd: 1.5e-06; bwd_cute sparse: 6.2e-07; PyTorch SDPA + mask: 1.1e-06; explicit masked autograd: 4.6e-07 | v4 sparse bwd: 3; bwd_cute sparse: 3; PyTorch SDPA + mask: 6; explicit masked autograd: 193.0 |
| sliding window 2 | 4.6% | 21.7× | 0.147 | 0.100 | 3.310 | 5.647 | v4 sparse bwd: 5.4e-07; bwd_cute sparse: 6.1e-07; PyTorch SDPA + mask: 1.0e-06; explicit masked autograd: 3.8e-07 | v4 sparse bwd: 3; bwd_cute sparse: 3; PyTorch SDPA + mask: 6; explicit masked autograd: 193.0 |

## 5. Block-sparse bwd, N = 4096, d = 128

| Mask | kept | ideal × | v4 sparse bwd ms | bwd_cute sparse ms | PyTorch SDPA + mask ms | explicit masked autograd ms | rel. L2 err (worst) | extra MiB |
|---|---|---|---|---|---|---|---|---|
| all blocks | 100.0% | 1.0× | 7.561 | 3.935 | 5.680 | 6.635 | v4 sparse bwd: 1.4e-06; bwd_cute sparse: 9.5e-07; PyTorch SDPA + mask: 1.2e-06; explicit masked autograd: 8.1e-07 | v4 sparse bwd: 6; bwd_cute sparse: 6; PyTorch SDPA + mask: 10; explicit masked autograd: 194.0 |
| random 50% | 51.5% | 1.9× | 3.976 | 2.290 | 5.679 | 6.578 | v4 sparse bwd: 1.1e-06; bwd_cute sparse: 9.4e-07; PyTorch SDPA + mask: 1.2e-06; explicit masked autograd: 6.6e-07 | v4 sparse bwd: 6; bwd_cute sparse: 6; PyTorch SDPA + mask: 10; explicit masked autograd: 194.0 |
| random 25% | 26.0% | 3.8× | 2.095 | 1.162 | 5.678 | 6.527 | v4 sparse bwd: 8.5e-07; bwd_cute sparse: 9.1e-07; PyTorch SDPA + mask: 1.2e-06; explicit masked autograd: 5.7e-07 | v4 sparse bwd: 6; bwd_cute sparse: 6; PyTorch SDPA + mask: 10; explicit masked autograd: 194.0 |
| random 10% | 11.8% | 8.5× | 1.000 | 0.576 | 5.678 | 6.508 | v4 sparse bwd: 7.4e-07; bwd_cute sparse: 8.8e-07; PyTorch SDPA + mask: 1.1e-06; explicit masked autograd: 5.0e-07 | v4 sparse bwd: 6; bwd_cute sparse: 6; PyTorch SDPA + mask: 10; explicit masked autograd: 194.0 |
| causal | 50.8% | 2.0× | 3.771 | 2.159 | 5.688 | 6.559 | v4 sparse bwd: 1.6e-06; bwd_cute sparse: 8.5e-07; PyTorch SDPA + mask: 1.2e-06; explicit masked autograd: 6.1e-07 | v4 sparse bwd: 6; bwd_cute sparse: 6; PyTorch SDPA + mask: 10; explicit masked autograd: 194.0 |
| sliding window 2 | 4.6% | 21.7× | 0.384 | 0.225 | 5.681 | 6.475 | v4 sparse bwd: 6.5e-07; bwd_cute sparse: 8.0e-07; PyTorch SDPA + mask: 1.1e-06; explicit masked autograd: 4.7e-07 | v4 sparse bwd: 6; bwd_cute sparse: 6; PyTorch SDPA + mask: 10; explicit masked autograd: 194.0 |

## 5. Block-sparse bwd, N = 8192, d = 64

| Mask | kept | ideal × | v4 sparse bwd ms | bwd_cute sparse ms | PyTorch SDPA + mask ms | explicit masked autograd ms | rel. L2 err (worst) | extra MiB |
|---|---|---|---|---|---|---|---|---|
| all blocks | 100.0% | 1.0× | 10.980 | 6.341 | 12.374 | 22.061 | v4 sparse bwd: 1.7e-06; bwd_cute sparse: 7.8e-07; PyTorch SDPA + mask: 1.2e-06; explicit masked autograd: 9.0e-07 | v4 sparse bwd: 6; bwd_cute sparse: 6; PyTorch SDPA + mask: 10; explicit masked autograd: 770.0 |
| random 50% | 50.1% | 2.0× | 5.799 | 3.231 | 12.154 | 22.026 | v4 sparse bwd: 1.3e-06; bwd_cute sparse: 7.4e-07; PyTorch SDPA + mask: 1.2e-06; explicit masked autograd: 6.8e-07 | v4 sparse bwd: 6; bwd_cute sparse: 6; PyTorch SDPA + mask: 10; explicit masked autograd: 770.0 |
| random 25% | 25.2% | 4.0× | 3.020 | 1.669 | 12.155 | 22.031 | v4 sparse bwd: 1.0e-06; bwd_cute sparse: 7.2e-07; PyTorch SDPA + mask: 1.2e-06; explicit masked autograd: 5.4e-07 | v4 sparse bwd: 6; bwd_cute sparse: 6; PyTorch SDPA + mask: 10; explicit masked autograd: 770.0 |
| random 10% | 11.0% | 9.1× | 1.399 | 0.790 | 12.168 | 22.017 | v4 sparse bwd: 7.4e-07; bwd_cute sparse: 6.9e-07; PyTorch SDPA + mask: 1.1e-06; explicit masked autograd: 4.4e-07 | v4 sparse bwd: 6; bwd_cute sparse: 6; PyTorch SDPA + mask: 10; explicit masked autograd: 770.0 |
| causal | 50.4% | 2.0× | 5.494 | 3.015 | 12.149 | 22.009 | v4 sparse bwd: 2.1e-06; bwd_cute sparse: 7.0e-07; PyTorch SDPA + mask: 1.2e-06; explicit masked autograd: 6.2e-07 | v4 sparse bwd: 6; bwd_cute sparse: 6; PyTorch SDPA + mask: 10; explicit masked autograd: 770.0 |
| sliding window 2 | 2.3% | 42.9× | 0.293 | 0.188 | 12.172 | 22.031 | v4 sparse bwd: 5.3e-07; bwd_cute sparse: 6.2e-07; PyTorch SDPA + mask: 1.0e-06; explicit masked autograd: 3.8e-07 | v4 sparse bwd: 6; bwd_cute sparse: 6; PyTorch SDPA + mask: 10; explicit masked autograd: 770.0 |

## 5. Block-sparse bwd, N = 8192, d = 128

| Mask | kept | ideal × | v4 sparse bwd ms | bwd_cute sparse ms | PyTorch SDPA + mask ms | explicit masked autograd ms | rel. L2 err (worst) | extra MiB |
|---|---|---|---|---|---|---|---|---|
| all blocks | 100.0% | 1.0× | 30.143 | 15.984 | 22.068 | 26.163 | v4 sparse bwd: 1.8e-06; bwd_cute sparse: 1.0e-06; PyTorch SDPA + mask: 1.3e-06; explicit masked autograd: 9.4e-07 | v4 sparse bwd: 12; bwd_cute sparse: 12; PyTorch SDPA + mask: 20; explicit masked autograd: 772.0 |
| random 50% | 50.1% | 2.0× | 15.296 | 8.268 | 21.666 | 25.830 | v4 sparse bwd: 1.3e-06; bwd_cute sparse: 9.8e-07; PyTorch SDPA + mask: 1.2e-06; explicit masked autograd: 7.5e-07 | v4 sparse bwd: 12; bwd_cute sparse: 12; PyTorch SDPA + mask: 20; explicit masked autograd: 772.0 |
| random 25% | 25.2% | 4.0× | 7.829 | 4.195 | 21.674 | 25.550 | v4 sparse bwd: 1.1e-06; bwd_cute sparse: 9.5e-07; PyTorch SDPA + mask: 1.2e-06; explicit masked autograd: 6.2e-07 | v4 sparse bwd: 12; bwd_cute sparse: 12; PyTorch SDPA + mask: 20; explicit masked autograd: 772.0 |
| random 10% | 11.0% | 9.1× | 3.524 | 1.979 | 21.668 | 25.391 | v4 sparse bwd: 8.1e-07; bwd_cute sparse: 9.3e-07; PyTorch SDPA + mask: 1.2e-06; explicit masked autograd: 5.3e-07 | v4 sparse bwd: 12; bwd_cute sparse: 12; PyTorch SDPA + mask: 20; explicit masked autograd: 772.0 |
| causal | 50.4% | 2.0× | 14.845 | 7.894 | 21.731 | 25.631 | v4 sparse bwd: 2.2e-06; bwd_cute sparse: 9.5e-07; PyTorch SDPA + mask: 1.2e-06; explicit masked autograd: 9.5e-07 | v4 sparse bwd: 12; bwd_cute sparse: 12; PyTorch SDPA + mask: 20; explicit masked autograd: 772.0 |
| sliding window 2 | 2.3% | 42.9× | 0.860 | 0.512 | 21.664 | 25.109 | v4 sparse bwd: 6.3e-07; bwd_cute sparse: 8.3e-07; PyTorch SDPA + mask: 1.1e-06; explicit masked autograd: 4.8e-07 | v4 sparse bwd: 12; bwd_cute sparse: 12; PyTorch SDPA + mask: 20; explicit masked autograd: 772.0 |

## 5. Block-sparse bwd, N = 16384, d = 64

| Mask | kept | ideal × | v4 sparse bwd ms | bwd_cute sparse ms | PyTorch SDPA + mask ms | explicit masked autograd ms | rel. L2 err (worst) | extra MiB |
|---|---|---|---|---|---|---|---|---|
| all blocks | 100.0% | 1.0× | 43.426 | 26.329 | 47.545 | 87.275 | v4 sparse bwd: 2.4e-06; bwd_cute sparse: 8.6e-07; PyTorch SDPA + mask: 1.3e-06; explicit masked autograd: 1.1e-06 | v4 sparse bwd: 12; bwd_cute sparse: 12; PyTorch SDPA + mask: 20; explicit masked autograd: 3076.0 |
| random 50% | 50.2% | 2.0× | 21.890 | 13.318 | 47.463 | 87.249 | v4 sparse bwd: 1.8e-06; bwd_cute sparse: 8.0e-07; PyTorch SDPA + mask: 1.2e-06; explicit masked autograd: 8.1e-07 | v4 sparse bwd: 12; bwd_cute sparse: 12; PyTorch SDPA + mask: 20; explicit masked autograd: 3076.0 |
| random 25% | 25.0% | 4.0× | 11.175 | 6.567 | 47.465 | 87.261 | v4 sparse bwd: 1.3e-06; bwd_cute sparse: 7.6e-07; PyTorch SDPA + mask: 1.2e-06; explicit masked autograd: 6.3e-07 | v4 sparse bwd: 12; bwd_cute sparse: 12; PyTorch SDPA + mask: 20; explicit masked autograd: 3076.0 |
| random 10% | 10.3% | 9.7× | 4.841 | 2.710 | 47.487 | 87.257 | v4 sparse bwd: 9.3e-07; bwd_cute sparse: 7.2e-07; PyTorch SDPA + mask: 1.1e-06; explicit masked autograd: 4.9e-07 | v4 sparse bwd: 12; bwd_cute sparse: 12; PyTorch SDPA + mask: 20; explicit masked autograd: 3076.0 |
| causal | 50.2% | 2.0× | 21.379 | 12.962 | 47.539 | 87.308 | v4 sparse bwd: 3.0e-06; bwd_cute sparse: 8.0e-07; PyTorch SDPA + mask: 1.2e-06; explicit masked autograd: 1.3e-06 | v4 sparse bwd: 12; bwd_cute sparse: 12; PyTorch SDPA + mask: 20; explicit masked autograd: 3076.0 |
| sliding window 2 | 1.2% | 85.5× | 0.637 | 0.387 | 47.427 | 87.194 | v4 sparse bwd: 5.4e-07; bwd_cute sparse: 6.2e-07; PyTorch SDPA + mask: 1.0e-06; explicit masked autograd: 3.9e-07 | v4 sparse bwd: 12; bwd_cute sparse: 12; PyTorch SDPA + mask: 20; explicit masked autograd: 3076.0 |

## 5. Block-sparse bwd, N = 16384, d = 128

| Mask | kept | ideal × | v4 sparse bwd ms | bwd_cute sparse ms | PyTorch SDPA + mask ms | explicit masked autograd ms | rel. L2 err (worst) | extra MiB |
|---|---|---|---|---|---|---|---|---|
| all blocks | 100.0% | 1.0× | 138.0 | 67.736 | 87.110 | 106.1 | v4 sparse bwd: 2.4e-06; bwd_cute sparse: 1.1e-06; PyTorch SDPA + mask: 1.4e-06; explicit masked autograd: 1.1e-06 | v4 sparse bwd: 24; bwd_cute sparse: 24; PyTorch SDPA + mask: 40; explicit masked autograd: 3080.0 |
| random 50% | 50.2% | 2.0× | 60.606 | 32.824 | 85.821 | 104.7 | v4 sparse bwd: 1.8e-06; bwd_cute sparse: 1.0e-06; PyTorch SDPA + mask: 1.3e-06; explicit masked autograd: 8.7e-07 | v4 sparse bwd: 24; bwd_cute sparse: 24; PyTorch SDPA + mask: 40; explicit masked autograd: 3080.0 |
| random 25% | 25.0% | 4.0× | 30.108 | 16.660 | 85.480 | 101.9 | v4 sparse bwd: 1.3e-06; bwd_cute sparse: 9.6e-07; PyTorch SDPA + mask: 1.2e-06; explicit masked autograd: 7.0e-07 | v4 sparse bwd: 24; bwd_cute sparse: 24; PyTorch SDPA + mask: 40; explicit masked autograd: 3080.0 |
| random 10% | 10.3% | 9.7× | 12.739 | 7.024 | 85.348 | 102.3 | v4 sparse bwd: 9.8e-07; bwd_cute sparse: 9.4e-07; PyTorch SDPA + mask: 1.2e-06; explicit masked autograd: 5.8e-07 | v4 sparse bwd: 24; bwd_cute sparse: 24; PyTorch SDPA + mask: 40; explicit masked autograd: 3080.0 |
| causal | 50.2% | 2.0× | 59.388 | 31.608 | 85.456 | 104.0 | v4 sparse bwd: 3.0e-06; bwd_cute sparse: 1.1e-06; PyTorch SDPA + mask: 1.2e-06; explicit masked autograd: 1.3e-06 | v4 sparse bwd: 24; bwd_cute sparse: 24; PyTorch SDPA + mask: 40; explicit masked autograd: 3080.0 |
| sliding window 2 | 1.2% | 85.5× | 1.810 | 1.072 | 85.297 | 100.9 | v4 sparse bwd: 6.4e-07; bwd_cute sparse: 8.2e-07; PyTorch SDPA + mask: 1.1e-06; explicit masked autograd: 4.8e-07 | v4 sparse bwd: 24; bwd_cute sparse: 24; PyTorch SDPA + mask: 40; explicit masked autograd: 3080.0 |

## 6. Block-sparse e2e, N = 4096, d = 64

| Mask | kept | ideal × | sparse K5_CuTe fwd + v4 sparse bwd (attention()) ms | sparse K5_CuTe fwd + bwd_cute ms | v4 sparse fwd + bwd ms | PyTorch SDPA + mask fwd + bwd ms | rel. L2 err (worst) | extra MiB |
|---|---|---|---|---|---|---|---|---|
| all blocks | 100.0% | 1.0× | 3.356 | 2.207 | 3.814 | 4.593 | sparse K5_CuTe fwd + v4 sparse bwd: 1.3e-06; sparse K5_CuTe fwd + bwd_cute: 7.3e-07; v4 sparse fwd + bwd: 1.3e-06; PyTorch SDPA + mask fwd + bwd: 1.2e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 4; sparse K5_CuTe fwd + bwd_cute: 4; v4 sparse fwd + bwd: 4; PyTorch SDPA + mask fwd + bwd: 71 |
| random 50% | 51.5% | 1.9× | 1.901 | 1.274 | 2.129 | 4.571 | sparse K5_CuTe fwd + v4 sparse bwd: 1.0e-06; sparse K5_CuTe fwd + bwd_cute: 7.1e-07; v4 sparse fwd + bwd: 9.5e-07; PyTorch SDPA + mask fwd + bwd: 1.2e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 4; sparse K5_CuTe fwd + bwd_cute: 4; v4 sparse fwd + bwd: 4; PyTorch SDPA + mask fwd + bwd: 71 |
| random 25% | 26.0% | 3.8× | 0.950 | 0.681 | 1.087 | 4.561 | sparse K5_CuTe fwd + v4 sparse bwd: 8.0e-07; sparse K5_CuTe fwd + bwd_cute: 6.8e-07; v4 sparse fwd + bwd: 6.9e-07; PyTorch SDPA + mask fwd + bwd: 1.1e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 4; sparse K5_CuTe fwd + bwd_cute: 4; v4 sparse fwd + bwd: 4; PyTorch SDPA + mask fwd + bwd: 71 |
| random 10% | 11.8% | 8.5× | 0.471 | 0.332 | 0.506 | 4.557 | sparse K5_CuTe fwd + v4 sparse bwd: 6.5e-07; sparse K5_CuTe fwd + bwd_cute: 6.4e-07; v4 sparse fwd + bwd: 5.3e-07; PyTorch SDPA + mask fwd + bwd: 1.1e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 4; sparse K5_CuTe fwd + bwd_cute: 4; v4 sparse fwd + bwd: 4; PyTorch SDPA + mask fwd + bwd: 71 |
| causal | 50.8% | 2.0× | 1.762 | 1.321 | 2.145 | 4.571 | sparse K5_CuTe fwd + v4 sparse bwd: 1.5e-06; sparse K5_CuTe fwd + bwd_cute: 6.2e-07; v4 sparse fwd + bwd: 1.5e-06; PyTorch SDPA + mask fwd + bwd: 1.1e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 4; sparse K5_CuTe fwd + bwd_cute: 4; v4 sparse fwd + bwd: 4; PyTorch SDPA + mask fwd + bwd: 71 |
| sliding window 2 | 4.6% | 21.7× | 0.178 | 0.133 | 0.194 | 4.556 | sparse K5_CuTe fwd + v4 sparse bwd: 5.4e-07; sparse K5_CuTe fwd + bwd_cute: 6.1e-07; v4 sparse fwd + bwd: 3.8e-07; PyTorch SDPA + mask fwd + bwd: 1.0e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 4; sparse K5_CuTe fwd + bwd_cute: 4; v4 sparse fwd + bwd: 4; PyTorch SDPA + mask fwd + bwd: 71 |

## 6. Block-sparse e2e, N = 4096, d = 128

| Mask | kept | ideal × | sparse K5_CuTe fwd + v4 sparse bwd (attention()) ms | sparse K5_CuTe fwd + bwd_cute ms | v4 sparse fwd + bwd ms | PyTorch SDPA + mask fwd + bwd ms | rel. L2 err (worst) | extra MiB |
|---|---|---|---|---|---|---|---|---|
| all blocks | 100.0% | 1.0× | 9.052 | 5.556 | 9.680 | 7.433 | sparse K5_CuTe fwd + v4 sparse bwd: 1.4e-06; sparse K5_CuTe fwd + bwd_cute: 9.5e-07; v4 sparse fwd + bwd: 1.3e-06; PyTorch SDPA + mask fwd + bwd: 1.2e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 8; sparse K5_CuTe fwd + bwd_cute: 8; v4 sparse fwd + bwd: 8; PyTorch SDPA + mask fwd + bwd: 76 |
| random 50% | 51.5% | 1.9× | 4.857 | 3.089 | 5.162 | 7.409 | sparse K5_CuTe fwd + v4 sparse bwd: 1.1e-06; sparse K5_CuTe fwd + bwd_cute: 9.4e-07; v4 sparse fwd + bwd: 9.5e-07; PyTorch SDPA + mask fwd + bwd: 1.2e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 8; sparse K5_CuTe fwd + bwd_cute: 8; v4 sparse fwd + bwd: 8; PyTorch SDPA + mask fwd + bwd: 76 |
| random 25% | 26.0% | 3.8× | 2.580 | 1.573 | 2.716 | 7.404 | sparse K5_CuTe fwd + v4 sparse bwd: 8.5e-07; sparse K5_CuTe fwd + bwd_cute: 9.1e-07; v4 sparse fwd + bwd: 7.1e-07; PyTorch SDPA + mask fwd + bwd: 1.2e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 8; sparse K5_CuTe fwd + bwd_cute: 8; v4 sparse fwd + bwd: 8; PyTorch SDPA + mask fwd + bwd: 76 |
| random 10% | 11.8% | 8.5× | 1.247 | 0.791 | 1.282 | 7.410 | sparse K5_CuTe fwd + v4 sparse bwd: 7.4e-07; sparse K5_CuTe fwd + bwd_cute: 8.8e-07; v4 sparse fwd + bwd: 5.5e-07; PyTorch SDPA + mask fwd + bwd: 1.1e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 8; sparse K5_CuTe fwd + bwd_cute: 8; v4 sparse fwd + bwd: 8; PyTorch SDPA + mask fwd + bwd: 76 |
| causal | 50.8% | 2.0× | 4.579 | 2.935 | 5.147 | 7.407 | sparse K5_CuTe fwd + v4 sparse bwd: 1.6e-06; sparse K5_CuTe fwd + bwd_cute: 8.5e-07; v4 sparse fwd + bwd: 1.5e-06; PyTorch SDPA + mask fwd + bwd: 1.2e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 8; sparse K5_CuTe fwd + bwd_cute: 8; v4 sparse fwd + bwd: 8; PyTorch SDPA + mask fwd + bwd: 76 |
| sliding window 2 | 4.6% | 21.7× | 0.474 | 0.310 | 0.504 | 7.408 | sparse K5_CuTe fwd + v4 sparse bwd: 6.5e-07; sparse K5_CuTe fwd + bwd_cute: 8.0e-07; v4 sparse fwd + bwd: 4.2e-07; PyTorch SDPA + mask fwd + bwd: 1.1e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 8; sparse K5_CuTe fwd + bwd_cute: 8; v4 sparse fwd + bwd: 8; PyTorch SDPA + mask fwd + bwd: 76 |

## 6. Block-sparse e2e, N = 8192, d = 64

| Mask | kept | ideal × | sparse K5_CuTe fwd + v4 sparse bwd (attention()) ms | sparse K5_CuTe fwd + bwd_cute ms | v4 sparse fwd + bwd ms | PyTorch SDPA + mask fwd + bwd ms | rel. L2 err (worst) | extra MiB |
|---|---|---|---|---|---|---|---|---|
| all blocks | 100.0% | 1.0× | 13.507 | 8.923 | 14.151 | 18.164 | sparse K5_CuTe fwd + v4 sparse bwd: 1.7e-06; sparse K5_CuTe fwd + bwd_cute: 7.8e-07; v4 sparse fwd + bwd: 1.7e-06; PyTorch SDPA + mask fwd + bwd: 1.2e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 8; sparse K5_CuTe fwd + bwd_cute: 8; v4 sparse fwd + bwd: 8; PyTorch SDPA + mask fwd + bwd: 268.1 |
| random 50% | 50.1% | 2.0× | 6.899 | 4.467 | 7.537 | 17.701 | sparse K5_CuTe fwd + v4 sparse bwd: 1.3e-06; sparse K5_CuTe fwd + bwd_cute: 7.4e-07; v4 sparse fwd + bwd: 1.2e-06; PyTorch SDPA + mask fwd + bwd: 1.2e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 8; sparse K5_CuTe fwd + bwd_cute: 8; v4 sparse fwd + bwd: 8; PyTorch SDPA + mask fwd + bwd: 268.1 |
| random 25% | 25.2% | 4.0× | 3.455 | 2.237 | 3.795 | 17.680 | sparse K5_CuTe fwd + v4 sparse bwd: 1.0e-06; sparse K5_CuTe fwd + bwd_cute: 7.2e-07; v4 sparse fwd + bwd: 9.3e-07; PyTorch SDPA + mask fwd + bwd: 1.2e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 8; sparse K5_CuTe fwd + bwd_cute: 8; v4 sparse fwd + bwd: 8; PyTorch SDPA + mask fwd + bwd: 268.1 |
| random 10% | 11.0% | 9.1× | 1.569 | 1.059 | 1.742 | 17.653 | sparse K5_CuTe fwd + v4 sparse bwd: 7.4e-07; sparse K5_CuTe fwd + bwd_cute: 6.9e-07; v4 sparse fwd + bwd: 6.4e-07; PyTorch SDPA + mask fwd + bwd: 1.1e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 8; sparse K5_CuTe fwd + bwd_cute: 8; v4 sparse fwd + bwd: 8; PyTorch SDPA + mask fwd + bwd: 268.1 |
| causal | 50.4% | 2.0× | 6.489 | 4.124 | 7.595 | 17.741 | sparse K5_CuTe fwd + v4 sparse bwd: 2.1e-06; sparse K5_CuTe fwd + bwd_cute: 7.0e-07; v4 sparse fwd + bwd: 2.1e-06; PyTorch SDPA + mask fwd + bwd: 1.2e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 8; sparse K5_CuTe fwd + bwd_cute: 8; v4 sparse fwd + bwd: 8; PyTorch SDPA + mask fwd + bwd: 268.1 |
| sliding window 2 | 2.3% | 42.9× | 0.331 | 0.234 | 0.353 | 17.622 | sparse K5_CuTe fwd + v4 sparse bwd: 5.3e-07; sparse K5_CuTe fwd + bwd_cute: 6.2e-07; v4 sparse fwd + bwd: 3.8e-07; PyTorch SDPA + mask fwd + bwd: 1.0e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 8; sparse K5_CuTe fwd + bwd_cute: 8; v4 sparse fwd + bwd: 8; PyTorch SDPA + mask fwd + bwd: 268.1 |

## 6. Block-sparse e2e, N = 8192, d = 128

| Mask | kept | ideal × | sparse K5_CuTe fwd + v4 sparse bwd (attention()) ms | sparse K5_CuTe fwd + bwd_cute ms | v4 sparse fwd + bwd ms | PyTorch SDPA + mask fwd + bwd ms | rel. L2 err (worst) | extra MiB |
|---|---|---|---|---|---|---|---|---|
| all blocks | 100.0% | 1.0× | 35.277 | 21.382 | 38.983 | 29.960 | sparse K5_CuTe fwd + v4 sparse bwd: 1.8e-06; sparse K5_CuTe fwd + bwd_cute: 1.0e-06; v4 sparse fwd + bwd: 1.7e-06; PyTorch SDPA + mask fwd + bwd: 1.3e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 16; sparse K5_CuTe fwd + bwd_cute: 16; v4 sparse fwd + bwd: 16; PyTorch SDPA + mask fwd + bwd: 280.1 |
| random 50% | 50.1% | 2.0× | 18.304 | 11.491 | 19.703 | 29.599 | sparse K5_CuTe fwd + v4 sparse bwd: 1.3e-06; sparse K5_CuTe fwd + bwd_cute: 9.8e-07; v4 sparse fwd + bwd: 1.3e-06; PyTorch SDPA + mask fwd + bwd: 1.2e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 16; sparse K5_CuTe fwd + bwd_cute: 16; v4 sparse fwd + bwd: 16; PyTorch SDPA + mask fwd + bwd: 280.1 |
| random 25% | 25.2% | 4.0× | 9.439 | 5.817 | 10.069 | 29.301 | sparse K5_CuTe fwd + v4 sparse bwd: 1.1e-06; sparse K5_CuTe fwd + bwd_cute: 9.5e-07; v4 sparse fwd + bwd: 9.4e-07; PyTorch SDPA + mask fwd + bwd: 1.2e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 16; sparse K5_CuTe fwd + bwd_cute: 16; v4 sparse fwd + bwd: 16; PyTorch SDPA + mask fwd + bwd: 280.1 |
| random 10% | 11.0% | 9.1× | 4.293 | 2.669 | 4.522 | 29.319 | sparse K5_CuTe fwd + v4 sparse bwd: 8.1e-07; sparse K5_CuTe fwd + bwd_cute: 9.3e-07; v4 sparse fwd + bwd: 6.6e-07; PyTorch SDPA + mask fwd + bwd: 1.2e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 16; sparse K5_CuTe fwd + bwd_cute: 16; v4 sparse fwd + bwd: 16; PyTorch SDPA + mask fwd + bwd: 280.1 |
| causal | 50.4% | 2.0× | 17.931 | 10.944 | 19.655 | 29.488 | sparse K5_CuTe fwd + v4 sparse bwd: 2.2e-06; sparse K5_CuTe fwd + bwd_cute: 9.5e-07; v4 sparse fwd + bwd: 2.1e-06; PyTorch SDPA + mask fwd + bwd: 1.2e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 16; sparse K5_CuTe fwd + bwd_cute: 16; v4 sparse fwd + bwd: 16; PyTorch SDPA + mask fwd + bwd: 280.1 |
| sliding window 2 | 2.3% | 42.9× | 0.964 | 0.632 | 1.085 | 29.308 | sparse K5_CuTe fwd + v4 sparse bwd: 6.3e-07; sparse K5_CuTe fwd + bwd_cute: 8.3e-07; v4 sparse fwd + bwd: 4.2e-07; PyTorch SDPA + mask fwd + bwd: 1.1e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 16; sparse K5_CuTe fwd + bwd_cute: 16; v4 sparse fwd + bwd: 16; PyTorch SDPA + mask fwd + bwd: 280.1 |

## 6. Block-sparse e2e, N = 16384, d = 64

| Mask | kept | ideal × | sparse K5_CuTe fwd + v4 sparse bwd (attention()) ms | sparse K5_CuTe fwd + bwd_cute ms | v4 sparse fwd + bwd ms | PyTorch SDPA + mask fwd + bwd ms | rel. L2 err (worst) | extra MiB |
|---|---|---|---|---|---|---|---|---|
| all blocks | 100.0% | 1.0× | 53.072 | 35.947 | 56.809 | 73.354 | sparse K5_CuTe fwd + v4 sparse bwd: 2.4e-06; sparse K5_CuTe fwd + bwd_cute: 8.6e-07; v4 sparse fwd + bwd: 2.4e-06; PyTorch SDPA + mask fwd + bwd: 1.3e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 16; sparse K5_CuTe fwd + bwd_cute: 16; v4 sparse fwd + bwd: 16; PyTorch SDPA + mask fwd + bwd: 1048.1 |
| random 50% | 50.2% | 2.0× | 26.852 | 18.229 | 28.760 | 72.097 | sparse K5_CuTe fwd + v4 sparse bwd: 1.8e-06; sparse K5_CuTe fwd + bwd_cute: 8.0e-07; v4 sparse fwd + bwd: 1.7e-06; PyTorch SDPA + mask fwd + bwd: 1.2e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 16; sparse K5_CuTe fwd + bwd_cute: 16; v4 sparse fwd + bwd: 16; PyTorch SDPA + mask fwd + bwd: 1048.1 |
| random 25% | 25.0% | 4.0× | 13.579 | 9.039 | 14.505 | 71.933 | sparse K5_CuTe fwd + v4 sparse bwd: 1.3e-06; sparse K5_CuTe fwd + bwd_cute: 7.6e-07; v4 sparse fwd + bwd: 1.2e-06; PyTorch SDPA + mask fwd + bwd: 1.2e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 16; sparse K5_CuTe fwd + bwd_cute: 16; v4 sparse fwd + bwd: 16; PyTorch SDPA + mask fwd + bwd: 1048.1 |
| random 10% | 10.3% | 9.7× | 5.675 | 3.613 | 6.247 | 71.466 | sparse K5_CuTe fwd + v4 sparse bwd: 9.3e-07; sparse K5_CuTe fwd + bwd_cute: 7.2e-07; v4 sparse fwd + bwd: 8.5e-07; PyTorch SDPA + mask fwd + bwd: 1.1e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 16; sparse K5_CuTe fwd + bwd_cute: 16; v4 sparse fwd + bwd: 16; PyTorch SDPA + mask fwd + bwd: 1048.1 |
| causal | 50.2% | 2.0× | 26.212 | 17.725 | 28.728 | 72.574 | sparse K5_CuTe fwd + v4 sparse bwd: 3.0e-06; sparse K5_CuTe fwd + bwd_cute: 8.0e-07; v4 sparse fwd + bwd: 3.0e-06; PyTorch SDPA + mask fwd + bwd: 1.2e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 16; sparse K5_CuTe fwd + bwd_cute: 16; v4 sparse fwd + bwd: 16; PyTorch SDPA + mask fwd + bwd: 1048.1 |
| sliding window 2 | 1.2% | 85.5× | 0.682 | 0.486 | 0.783 | 70.971 | sparse K5_CuTe fwd + v4 sparse bwd: 5.4e-07; sparse K5_CuTe fwd + bwd_cute: 6.2e-07; v4 sparse fwd + bwd: 3.8e-07; PyTorch SDPA + mask fwd + bwd: 1.0e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 16; sparse K5_CuTe fwd + bwd_cute: 16; v4 sparse fwd + bwd: 16; PyTorch SDPA + mask fwd + bwd: 1048.1 |

## 6. Block-sparse e2e, N = 16384, d = 128

| Mask | kept | ideal × | sparse K5_CuTe fwd + v4 sparse bwd (attention()) ms | sparse K5_CuTe fwd + bwd_cute ms | v4 sparse fwd + bwd ms | PyTorch SDPA + mask fwd + bwd ms | rel. L2 err (worst) | extra MiB |
|---|---|---|---|---|---|---|---|---|
| all blocks | 100.0% | 1.0× | 159.1 | 89.844 | 173.8 | 120.0 | sparse K5_CuTe fwd + v4 sparse bwd: 2.4e-06; sparse K5_CuTe fwd + bwd_cute: 1.1e-06; v4 sparse fwd + bwd: 2.4e-06; PyTorch SDPA + mask fwd + bwd: 1.4e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 32; sparse K5_CuTe fwd + bwd_cute: 32; v4 sparse fwd + bwd: 32; PyTorch SDPA + mask fwd + bwd: 1072.1 |
| random 50% | 50.2% | 2.0× | 71.943 | 44.212 | 79.265 | 119.0 | sparse K5_CuTe fwd + v4 sparse bwd: 1.8e-06; sparse K5_CuTe fwd + bwd_cute: 1.0e-06; v4 sparse fwd + bwd: 1.7e-06; PyTorch SDPA + mask fwd + bwd: 1.3e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 32; sparse K5_CuTe fwd + bwd_cute: 32; v4 sparse fwd + bwd: 32; PyTorch SDPA + mask fwd + bwd: 1072.1 |
| random 25% | 25.0% | 4.0× | 36.679 | 22.868 | 39.244 | 118.6 | sparse K5_CuTe fwd + v4 sparse bwd: 1.3e-06; sparse K5_CuTe fwd + bwd_cute: 9.6e-07; v4 sparse fwd + bwd: 1.3e-06; PyTorch SDPA + mask fwd + bwd: 1.2e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 32; sparse K5_CuTe fwd + bwd_cute: 32; v4 sparse fwd + bwd: 32; PyTorch SDPA + mask fwd + bwd: 1072.1 |
| random 10% | 10.3% | 9.7× | 15.466 | 9.631 | 16.422 | 118.4 | sparse K5_CuTe fwd + v4 sparse bwd: 9.8e-07; sparse K5_CuTe fwd + bwd_cute: 9.4e-07; v4 sparse fwd + bwd: 8.6e-07; PyTorch SDPA + mask fwd + bwd: 1.2e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 32; sparse K5_CuTe fwd + bwd_cute: 32; v4 sparse fwd + bwd: 32; PyTorch SDPA + mask fwd + bwd: 1072.1 |
| causal | 50.2% | 2.0× | 70.719 | 42.776 | 78.514 | 119.3 | sparse K5_CuTe fwd + v4 sparse bwd: 3.0e-06; sparse K5_CuTe fwd + bwd_cute: 1.1e-06; v4 sparse fwd + bwd: 3.0e-06; PyTorch SDPA + mask fwd + bwd: 1.2e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 32; sparse K5_CuTe fwd + bwd_cute: 32; v4 sparse fwd + bwd: 32; PyTorch SDPA + mask fwd + bwd: 1072.1 |
| sliding window 2 | 1.2% | 85.5× | 2.075 | 1.326 | 2.274 | 118.2 | sparse K5_CuTe fwd + v4 sparse bwd: 6.4e-07; sparse K5_CuTe fwd + bwd_cute: 8.2e-07; v4 sparse fwd + bwd: 4.2e-07; PyTorch SDPA + mask fwd + bwd: 1.1e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 32; sparse K5_CuTe fwd + bwd_cute: 32; v4 sparse fwd + bwd: 32; PyTorch SDPA + mask fwd + bwd: 1072.1 |

## Block-sparse baseline: FlexAttention with the same 64 × 64 block masks

FlexAttention (`torch.compile(flex_attention)`, FP32, default compile mode) skips masked blocks too, so it is the block-sparse baseline. Ours = sparse K5_CuTe forward, + bwd_cute backward, timed in the same paired run (`../sparse_flex/`, same machine and evening; compare ratios, not absolute times across sections). Error = worst relative L2 against float64, checked at the N given.

| pass | d | N | mask | kept | ours ms | FlexAttention ms | FlexAttention / ours | rel. L2 error, ours / Flex (at N) |
|---|---|---|---|---|---|---|---|---|
| fwd | 64 | 4096 | all blocks | 100.0% | 0.556 | 2.036 | 3.66× | 5.49e-07 / 1.21e-06 (4096) |
| fwd | 64 | 4096 | random 50% | 51.5% | 0.312 | 1.133 | 3.64× | 5.24e-07 / 8.76e-07 (4096) |
| fwd | 64 | 4096 | causal | 50.8% | 0.287 | 1.298 | 4.53× | 4.70e-07 / 6.10e-07 (4096) |
| fwd | 64 | 4096 | random 25% | 26.0% | 0.167 | 0.619 | 3.70× | 5.03e-07 / 6.45e-07 (4096) |
| fwd | 64 | 4096 | random 10% | 11.8% | 0.087 | 0.306 | 3.50× | 4.82e-07 / 4.71e-07 (4096) |
| fwd | 64 | 4096 | sliding window 2 | 4.6% | 0.041 | 0.127 | 3.11× | 4.54e-07 / 3.65e-07 (4096) |
| fwd | 64 | 8192 | all blocks | 100.0% | 2.176 | 8.214 | 3.77× | 5.49e-07 / 1.21e-06 (4096) |
| fwd | 64 | 8192 | causal | 50.4% | 1.055 | 4.709 | 4.47× | 4.70e-07 / 6.10e-07 (4096) |
| fwd | 64 | 8192 | random 50% | 50.1% | 1.143 | 4.295 | 3.76× | 5.24e-07 / 8.76e-07 (4096) |
| fwd | 64 | 8192 | random 25% | 25.2% | 0.606 | 2.346 | 3.87× | 5.03e-07 / 6.45e-07 (4096) |
| fwd | 64 | 8192 | random 10% | 11.0% | 0.273 | 1.028 | 3.77× | 4.82e-07 / 4.71e-07 (4096) |
| fwd | 64 | 8192 | sliding window 2 | 2.3% | 0.060 | 0.251 | 4.16× | 4.54e-07 / 3.65e-07 (4096) |
| fwd | 64 | 16384 | all blocks | 100.0% | 8.714 | 32.648 | 3.75× | 5.49e-07 / 1.21e-06 (4096) |
| fwd | 64 | 16384 | random 50% | 50.2% | 4.590 | 16.555 | 3.61× | 5.24e-07 / 8.76e-07 (4096) |
| fwd | 64 | 16384 | causal | 50.2% | 4.236 | 17.241 | 4.07× | 4.70e-07 / 6.10e-07 (4096) |
| fwd | 64 | 16384 | random 25% | 25.0% | 2.192 | 8.309 | 3.79× | 5.03e-07 / 6.45e-07 (4096) |
| fwd | 64 | 16384 | random 10% | 10.3% | 0.928 | 3.600 | 3.88× | 4.82e-07 / 4.71e-07 (4096) |
| fwd | 64 | 16384 | sliding window 2 | 1.2% | 0.113 | 0.457 | 4.06× | 4.54e-07 / 3.65e-07 (4096) |
| fwd | 128 | 4096 | all blocks | 100.0% | 1.301 | 35.640 | 27.40× | 8.02e-07 / 1.25e-06 (4096) |
| fwd | 128 | 4096 | random 50% | 51.5% | 0.719 | 19.172 | 26.66× | 7.68e-07 / 9.25e-07 (4096) |
| fwd | 128 | 4096 | causal | 50.8% | 0.667 | 20.893 | 31.34× | 7.07e-07 / 6.66e-07 (4096) |
| fwd | 128 | 4096 | random 25% | 26.0% | 0.382 | 10.159 | 26.59× | 7.37e-07 / 7.09e-07 (4096) |
| fwd | 128 | 4096 | random 10% | 11.8% | 0.198 | 4.588 | 23.22× | 7.08e-07 / 5.53e-07 (4096) |
| fwd | 128 | 4096 | sliding window 2 | 4.6% | 0.080 | 1.704 | 21.33× | 6.70e-07 / 4.55e-07 (4096) |
| fwd | 128 | 8192 | all blocks | 100.0% | 4.996 | 143.761 | 28.77× | 8.02e-07 / 1.25e-06 (4096) |
| fwd | 128 | 8192 | causal | 50.4% | 2.464 | 78.330 | 31.79× | 7.07e-07 / 6.66e-07 (4096) |
| fwd | 128 | 8192 | random 50% | 50.1% | 2.651 | 74.083 | 27.95× | 7.68e-07 / 9.25e-07 (4096) |
| fwd | 128 | 8192 | random 25% | 25.2% | 1.361 | 37.824 | 27.79× | 7.37e-07 / 7.09e-07 (4096) |
| fwd | 128 | 8192 | random 10% | 11.0% | 0.613 | 16.428 | 26.79× | 7.08e-07 / 5.53e-07 (4096) |
| fwd | 128 | 8192 | sliding window 2 | 2.3% | 0.129 | 3.340 | 25.89× | 6.70e-07 / 4.55e-07 (4096) |
| fwd | 128 | 16384 | all blocks | 100.0% | 20.896 | 590.771 | 28.27× | 8.02e-07 / 1.25e-06 (4096) |
| fwd | 128 | 16384 | random 50% | 50.2% | 11.009 | 298.489 | 27.11× | 7.68e-07 / 9.25e-07 (4096) |
| fwd | 128 | 16384 | causal | 50.2% | 10.757 | 303.823 | 28.24× | 7.07e-07 / 6.66e-07 (4096) |
| fwd | 128 | 16384 | random 25% | 25.0% | 5.938 | 149.470 | 25.17× | 7.37e-07 / 7.09e-07 (4096) |
| fwd | 128 | 16384 | random 10% | 10.3% | 2.210 | 62.123 | 28.11× | 7.08e-07 / 5.53e-07 (4096) |
| fwd | 128 | 16384 | sliding window 2 | 1.2% | 0.290 | 7.011 | 24.20× | 6.70e-07 / 4.55e-07 (4096) |
| fwd+bwd | 64 | 4096 | all blocks | 100.0% | 2.167 | 14.938 | 6.89× | 7.23e-07 / 1.26e-06 (4096) |
| fwd+bwd | 64 | 4096 | random 50% | 51.5% | 1.250 | 7.822 | 6.26× | 6.92e-07 / 9.60e-07 (4096) |
| fwd+bwd | 64 | 4096 | causal | 50.8% | 1.310 | 8.004 | 6.11× | 6.28e-07 / 1.50e-06 (4096) |
| fwd+bwd | 64 | 4096 | random 25% | 26.0% | 0.773 | 4.116 | 5.32× | 6.62e-07 / 7.44e-07 (4096) |
| fwd+bwd | 64 | 4096 | random 10% | 11.8% | 0.469 | 1.994 | 4.26× | 6.50e-07 / 5.96e-07 (4096) |
| fwd+bwd | 64 | 4096 | sliding window 2 | 4.6% | 0.289 | 0.927 | 3.21× | 6.04e-07 / 4.61e-07 (4096) |
| fwd+bwd | 64 | 8192 | all blocks | 100.0% | 8.499 | 60.009 | 7.06× | 7.23e-07 / 1.26e-06 (4096) |
| fwd+bwd | 64 | 8192 | causal | 50.4% | 4.181 | 31.137 | 7.45× | 6.28e-07 / 1.50e-06 (4096) |
| fwd+bwd | 64 | 8192 | random 50% | 50.1% | 4.375 | 30.344 | 6.94× | 6.92e-07 / 9.60e-07 (4096) |
| fwd+bwd | 64 | 8192 | random 25% | 25.2% | 2.204 | 15.563 | 7.06× | 6.62e-07 / 7.44e-07 (4096) |
| fwd+bwd | 64 | 8192 | random 10% | 11.0% | 1.036 | 6.872 | 6.64× | 6.50e-07 / 5.96e-07 (4096) |
| fwd+bwd | 64 | 8192 | sliding window 2 | 2.3% | 0.443 | 1.706 | 3.85× | 6.04e-07 / 4.61e-07 (4096) |
| fwd+bwd | 64 | 16384 | all blocks | 100.0% | 34.480 | 239.223 | 6.94× | 7.23e-07 / 1.26e-06 (4096) |
| fwd+bwd | 64 | 16384 | random 50% | 50.2% | 17.482 | 120.183 | 6.87× | 6.92e-07 / 9.60e-07 (4096) |
| fwd+bwd | 64 | 16384 | causal | 50.2% | 16.919 | 121.216 | 7.16× | 6.28e-07 / 1.50e-06 (4096) |
| fwd+bwd | 64 | 16384 | random 25% | 25.0% | 8.721 | 60.091 | 6.89× | 6.62e-07 / 7.44e-07 (4096) |
| fwd+bwd | 64 | 16384 | random 10% | 10.3% | 3.582 | 24.919 | 6.96× | 6.50e-07 / 5.96e-07 (4096) |
| fwd+bwd | 64 | 16384 | sliding window 2 | 1.2% | 0.602 | 3.033 | 5.04× | 6.04e-07 / 4.61e-07 (4096) |
| fwd+bwd | 128 | 4096 | all blocks | 100.0% | 5.475 | 60.928 | 11.13× | 9.56e-07 / 1.30e-06 (4096) |
| fwd+bwd | 128 | 4096 | random 50% | 51.5% | 3.137 | 32.372 | 10.32× | 9.47e-07 / 1.01e-06 (4096) |
| fwd+bwd | 128 | 4096 | causal | 50.8% | 2.981 | 34.488 | 11.57× | 8.46e-07 / 1.53e-06 (4096) |
| fwd+bwd | 128 | 4096 | random 25% | 26.0% | 1.555 | 17.172 | 11.04× | 9.29e-07 / 8.12e-07 (4096) |
| fwd+bwd | 128 | 4096 | random 10% | 11.8% | 0.840 | 7.871 | 9.37× | 8.67e-07 / 6.69e-07 (4096) |
| fwd+bwd | 128 | 4096 | sliding window 2 | 4.6% | 0.474 | 3.098 | 6.53× | 8.03e-07 / 5.46e-07 (4096) |
| fwd+bwd | 128 | 8192 | all blocks | 100.0% | 20.671 | 245.181 | 11.86× | 9.56e-07 / 1.30e-06 (4096) |
| fwd+bwd | 128 | 8192 | causal | 50.4% | 10.842 | 130.731 | 12.06× | 8.46e-07 / 1.53e-06 (4096) |
| fwd+bwd | 128 | 8192 | random 50% | 50.1% | 11.440 | 124.389 | 10.87× | 9.47e-07 / 1.01e-06 (4096) |
| fwd+bwd | 128 | 8192 | random 25% | 25.2% | 5.854 | 63.751 | 10.89× | 9.29e-07 / 8.12e-07 (4096) |
| fwd+bwd | 128 | 8192 | random 10% | 11.0% | 2.622 | 27.373 | 10.44× | 8.67e-07 / 6.69e-07 (4096) |
| fwd+bwd | 128 | 8192 | sliding window 2 | 2.3% | 0.735 | 6.013 | 8.18× | 8.03e-07 / 5.46e-07 (4096) |
| fwd+bwd | 128 | 16384 | all blocks | 100.0% | 89.146 | 997.844 | 11.19× | 9.56e-07 / 1.30e-06 (4096) |
| fwd+bwd | 128 | 16384 | random 50% | 50.2% | 43.684 | 503.261 | 11.52× | 9.47e-07 / 1.01e-06 (4096) |
| fwd+bwd | 128 | 16384 | causal | 50.2% | 42.426 | 510.207 | 12.03× | 8.46e-07 / 1.53e-06 (4096) |
| fwd+bwd | 128 | 16384 | random 25% | 25.0% | 22.891 | 251.460 | 10.98× | 9.29e-07 / 8.12e-07 (4096) |
| fwd+bwd | 128 | 16384 | random 10% | 10.3% | 9.776 | 103.772 | 10.62× | 8.67e-07 / 6.69e-07 (4096) |
| fwd+bwd | 128 | 16384 | sliding window 2 | 1.2% | 1.226 | 11.934 | 9.74× | 8.03e-07 / 5.46e-07 (4096) |

**Input range, sparse forward, V × 1e6 (N = 4096, random 25%)**

| d | Kernel | rel. L2 | non-finite |
|---|---|---|---|
| 64 | sparse K5_CuTe | 5.033e-07 | 0 |
| 64 | v4 sparse | 5.994e-07 | 0 |
| 64 | PyTorch SDPA + mask | 8.319e-07 | 0 |
| 128 | sparse K5_CuTe | 7.373e-07 | 0 |
| 128 | v4 sparse | 6.148e-07 | 0 |
| 128 | PyTorch SDPA + mask | 8.570e-07 | 0 |

**Block-list build time (excluded above)**: N=4096 all blocks block_lists 0.109 ms; N=4096 random 10% block_lists 0.102 ms; N=8192 all blocks block_lists 0.121 ms; N=8192 random 10% block_lists 0.118 ms; N=16384 all blocks block_lists 0.125 ms; N=16384 random 10% block_lists 0.123 ms; N=4096 all blocks block_lists 0.105 ms; N=4096 random 10% block_lists 0.101 ms; N=8192 all blocks block_lists 0.120 ms; N=8192 random 10% block_lists 0.117 ms; N=16384 all blocks block_lists 0.126 ms; N=16384 random 10% block_lists 0.124 ms

## 7. Sparse K5_CuTe launch order: heaviest first vs natural

Same kernel, same blocks; only the order the query blocks are launched in changes (outputs bit-identical).

| d | N | mask | heaviest first ms | natural ms | natural / heaviest first |
|---|---|---|---|---|---|
| 64 | 4096 | causal | 0.309 | 0.382 | 1.235× |
| 64 | 8192 | causal | 1.161 | 1.418 | 1.221× |
| 64 | 16384 | causal | 4.716 | 5.166 | 1.095× |
| 64 | 4096 | random 10% | 0.095 | 0.094 | 0.995× |
| 64 | 8192 | random 10% | 0.302 | 0.297 | 0.983× |
| 64 | 16384 | random 10% | 1.032 | 1.022 | 0.991× |
| 64 | 4096 | random 50% | 0.337 | 0.340 | 1.009× |
| 64 | 8192 | random 50% | 1.251 | 1.259 | 1.007× |
| 64 | 16384 | random 50% | 4.886 | 4.897 | 1.002× |
| 128 | 4096 | causal | 0.788 | 0.928 | 1.178× |
| 128 | 8192 | causal | 2.945 | 3.692 | 1.254× |
| 128 | 16384 | causal | 10.982 | 11.691 | 1.065× |
| 128 | 4096 | random 10% | 0.227 | 0.218 | 0.957× |
| 128 | 8192 | random 10% | 0.738 | 0.738 | 1.001× |
| 128 | 16384 | random 10% | 2.336 | 2.603 | 1.114× |
| 128 | 4096 | random 50% | 0.834 | 0.846 | 1.015× |
| 128 | 8192 | random 50% | 3.029 | 3.152 | 1.041× |
| 128 | 16384 | random 50% | 11.519 | 11.248 | 0.976× |

## 8. Sparse K5_CuTe key-tile size (Bc) sweep

| d | N | mask | Bc a ms | Bc b ms | b / a |
|---|---|---|---|---|---|
| 64 | 4096 | all blocks | Bc=32: 0.597 | Bc=64: 0.640 | 1.072× |
| 64 | 4096 | causal | Bc=32: 0.311 | Bc=64: 0.354 | 1.138× |
| 64 | 4096 | random 10% | Bc=32: 0.094 | Bc=64: 0.107 | 1.141× |
| 64 | 4096 | random 25% | Bc=32: 0.181 | Bc=64: 0.207 | 1.144× |
| 64 | 4096 | random 50% | Bc=32: 0.341 | Bc=64: 0.368 | 1.079× |
| 64 | 4096 | sliding window 2 | Bc=32: 0.043 | Bc=64: 0.041 | 0.953× |
| 64 | 16384 | all blocks | Bc=32: 9.716 | Bc=64: 10.367 | 1.067× |
| 64 | 16384 | causal | Bc=32: 4.685 | Bc=64: 5.157 | 1.101× |
| 64 | 16384 | random 10% | Bc=32: 1.024 | Bc=64: 1.120 | 1.094× |
| 64 | 16384 | random 25% | Bc=32: 2.425 | Bc=64: 2.675 | 1.103× |
| 64 | 16384 | random 50% | Bc=32: 4.874 | Bc=64: 5.279 | 1.083× |
| 64 | 16384 | sliding window 2 | Bc=32: 0.125 | Bc=64: 0.153 | 1.222× |
| 128 | 4096 | all blocks | Bc=16: 1.478 | Bc=32: 1.547 | 1.047× |
| 128 | 4096 | causal | Bc=16: 0.732 | Bc=32: 0.804 | 1.098× |
| 128 | 4096 | random 10% | Bc=16: 0.216 | Bc=32: 0.227 | 1.052× |
| 128 | 4096 | random 25% | Bc=16: 0.440 | Bc=32: 0.455 | 1.034× |
| 128 | 4096 | random 50% | Bc=16: 0.802 | Bc=32: 0.849 | 1.059× |
| 128 | 4096 | sliding window 2 | Bc=16: 0.088 | Bc=32: 0.082 | 0.930× |
| 128 | 16384 | all blocks | Bc=16: 24.575 | Bc=32: 22.316 | 0.908× |
| 128 | 16384 | causal | Bc=16: 11.901 | Bc=32: 11.257 | 0.946× |
| 128 | 16384 | random 10% | Bc=16: 2.330 | Bc=32: 2.623 | 1.126× |
| 128 | 16384 | random 25% | Bc=16: 6.083 | Bc=32: 6.074 | 0.999× |
| 128 | 16384 | random 50% | Bc=16: 12.326 | Bc=32: 11.545 | 0.937× |
| 128 | 16384 | sliding window 2 | Bc=16: 0.298 | Bc=32: 0.333 | 1.119× |
