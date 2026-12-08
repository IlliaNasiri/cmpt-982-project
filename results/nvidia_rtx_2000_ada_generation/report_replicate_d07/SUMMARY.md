# Report tables (report_replicate_d07)

`env_start.txt`: secb1013u-d07.csil.sfu.ca · Mon Dec  7 09:18:10 PM MST 2026 · NVIDIA RTX 2000 Ada Generation, 595.112.07, 3105 MHz, 30

`env_end.txt`: Mon Dec  7 09:26:34 PM MST 2026

Times: median over 3 rounds of the median of 8 (N = 16384), 20 (N ≤ 4096) or 50 (N = 1024) launches, after 3 warm-up launches. Memory: peak extra allocation of one call. Error: against a float64 reference (row chunks). Masks and block lists are built outside every timed region.

## 1. Dense forward, N = 16384

| Kernel | d=64 ms | × SDPA | d=128 ms | × SDPA | rel. L2 err (64 / 128) | max abs err (64 / 128) | V×1e6 rel. L2 (64 / 128) | extra MiB (64 / 128) | round spread (64 / 128) |
|---|---|---|---|---|---|---|---|---|---|
| K1 (fwd_v1) | 44.11 | 0.33× | 89.39 | 0.24× | 2.330e-06 / 2.347e-06 | 4.063e-07 / 3.809e-07 | 1.196e-06 / 1.244e-06 | 4.0 / 8.0 | 0.0% / 0.0% |
| K2 (fwd_v2) | 18.27 | 0.80× | 52.10 | 0.41× | 2.294e-06 / 2.298e-06 | 3.858e-07 / 3.797e-07 | 1.163e-06 / 1.184e-06 | 4.0 / 8.0 | 1.2% / 0.3% |
| K3 (fwd_v3) | 12.47 | 1.17× | – | – | 2.297e-06 / – | 3.784e-07 / – | 1.164e-06 / – | 4.0 / – | 0.8% / – |
| v4 (fwd_v4) | 12.42 | 1.18× | 36.53 | 0.59× | 2.297e-06 / 2.300e-06 | 3.784e-07 / 3.872e-07 | 1.164e-06 / 1.185e-06 | 4.1 / 8.1 | 0.7% / 0.7% |
| K4 (CuTe base) | 10.25 | 1.43× | 20.93 | 1.03× | 7.418e-07 / 9.584e-07 | 1.515e-07 / 1.256e-07 | 6.398e-07 / 8.479e-07 | 4.1 / 8.1 | 0.6% / 0.7% |
| K4 +padding | 10.31 | 1.42× | 21.21 | 1.01× | 7.418e-07 / 9.584e-07 | 1.515e-07 / 1.256e-07 | 6.398e-07 / 8.479e-07 | 4.1 / 8.1 | 0.5% / 1.3% |
| K4 +overlap | 9.41 | 1.55× | 18.15 | 1.19× | 7.418e-07 / 9.584e-07 | 1.515e-07 / 1.256e-07 | 6.398e-07 / 8.479e-07 | 4.1 / 8.1 | 1.4% / 1.4% |
| K4 +Q in registers | 8.81 | 1.66× | – | – | 7.418e-07 / – | 1.515e-07 / – | 6.398e-07 / – | 4.1 / – | 0.8% / – |
| K5_CuTe (ablation build) | 8.76 | 1.67× | 18.15 | 1.18× | 7.418e-07 / 9.584e-07 | 1.515e-07 / 1.256e-07 | 6.104e-07 / 8.200e-07 | 4.1 / 8.1 | 0.6% / 0.8% |
| K5_CuTe 1 product | 3.63 | 4.02× | 10.81 | 1.99× | 4.247e-04 / 4.202e-04 | 3.833e-05 / 3.608e-05 | 4.361e-04 / 4.177e-04 | 4.1 / 8.1 | 1.3% / 0.7% |
| K5_CuTe (library fwd_cute) | 8.80 | 1.66× | 18.17 | 1.18× | 7.418e-07 / 9.584e-07 | 1.515e-07 / 1.256e-07 | 6.104e-07 / 8.200e-07 | 4.1 / 8.1 | 0.8% / 0.7% |
| PyTorch SDPA | 14.61 | 1.00× | 21.51 | 1.00× | 1.038e-06 / 1.061e-06 | 1.601e-07 / 1.734e-07 | 9.165e-07 / 9.475e-07 | 4.0 / 8.0 | 0.6% / 0.6% |
| naive (materialized CUDA) | 71.68 | 0.20× | 130.4 | 0.16× | 2.300e-06 / 2.322e-06 | 4.298e-07 / 4.057e-07 | 1.192e-06 / 1.232e-06 | 1028.1 / 1032.1 | 1.1% / 0.8% |
| explicit PyTorch | 33.08 | 0.44× | 43.74 | 0.49× | 5.250e-07 / 5.991e-07 | 7.495e-08 / 8.550e-08 | 5.662e-07 / 7.843e-07 | 2052.0 / 2056.0 | 0.4% / 1.5% |
| K3 (fwd_v3, BR_ROWS=64) | – | – | 29.40 | 0.73× | – / 2.300e-06 | – / 3.872e-07 | – / 1.185e-06 | – / 8.0 | – / 1.1% |
| K3 32 rows (fwd_v3 default) | – | – | 36.55 | 0.59× | – / 2.300e-06 | – / 3.872e-07 | – / 1.185e-06 | – / 8.0 | – / 0.9% |

**Dense forward vs N, d = 64** (ms)

| Kernel | 1024 | 2048 | 4096 | 8192 | 16384 |
|---|---|---|---|---|---|
| K1 (fwd_v1) | 0.302 | 0.726 | 2.845 | 11.162 | 44.108 |
| K2 (fwd_v2) | 0.125 | 0.280 | 1.093 | 4.306 | 18.270 |
| K3 (fwd_v3) | 0.092 | 0.256 | 1.039 | 3.143 | 12.471 |
| v4 (fwd_v4) | 0.094 | 0.256 | 1.006 | 3.133 | 12.418 |
| K4 (CuTe base) | 0.116 | 0.213 | 0.835 | 2.589 | 10.247 |
| K4 +padding | 0.105 | 0.209 | 0.832 | 2.589 | 10.311 |
| K4 +overlap | 0.099 | 0.193 | 0.755 | 2.304 | 9.405 |
| K4 +Q in registers | 0.094 | 0.183 | 0.713 | 2.211 | 8.808 |
| K5_CuTe (ablation build) | 0.050 | 0.148 | 0.542 | 2.199 | 8.756 |
| K5_CuTe 1 product | 0.030 | 0.071 | 0.234 | 0.908 | 3.631 |
| K5_CuTe (library fwd_cute) | 0.050 | 0.149 | 0.546 | 2.188 | 8.804 |
| PyTorch SDPA | 0.114 | 0.304 | 0.966 | 3.626 | 14.611 |
| naive (materialized CUDA) | 0.279 | 1.048 | 4.498 | 17.953 | 71.679 |
| explicit PyTorch | 0.070 | 0.395 | 2.057 | 8.132 | 33.076 |
| K3 (fwd_v3, BR_ROWS=64) | – | – | – | – | – |
| K3 32 rows (fwd_v3 default) | – | – | – | – | – |

**Dense forward vs N, d = 128** (ms)

| Kernel | 1024 | 2048 | 4096 | 8192 | 16384 |
|---|---|---|---|---|---|
| K1 (fwd_v1) | 0.528 | 1.473 | 5.794 | 22.892 | 89.392 |
| K2 (fwd_v2) | 0.327 | 0.827 | 3.315 | 13.162 | 52.099 |
| K3 (fwd_v3) | – | – | – | – | – |
| v4 (fwd_v4) | 0.197 | 0.763 | 2.287 | 9.104 | 36.528 |
| K4 (CuTe base) | 0.208 | 0.415 | 1.645 | 4.959 | 20.934 |
| K4 +padding | 0.208 | 0.416 | 1.679 | 5.337 | 21.209 |
| K4 +overlap | 0.186 | 0.367 | 1.440 | 4.545 | 18.147 |
| K4 +Q in registers | – | – | – | – | – |
| K5_CuTe (ablation build) | 0.091 | 0.290 | 1.087 | 4.546 | 18.152 |
| K5_CuTe 1 product | 0.056 | 0.169 | 0.644 | 2.568 | 10.806 |
| K5_CuTe (library fwd_cute) | 0.090 | 0.288 | 1.161 | 4.701 | 18.171 |
| PyTorch SDPA | 0.128 | 0.461 | 1.392 | 5.486 | 21.509 |
| naive (materialized CUDA) | 0.515 | 1.969 | 8.160 | 32.514 | 130.4 |
| explicit PyTorch | 0.107 | 0.528 | 2.514 | 10.120 | 43.737 |
| K3 (fwd_v3, BR_ROWS=64) | 0.168 | 0.614 | 1.842 | 7.353 | 29.396 |
| K3 32 rows (fwd_v3 default) | 0.197 | 0.765 | 2.292 | 9.130 | 36.551 |

## 2. Dense backward (forward outside the timer; O, L from K5_CuTe), N = 16384

| Kernel | d=64 ms | × SDPA | d=128 ms | × SDPA | worst rel. L2 of dQ,dK,dV (64 / 128) | worst max-rel (64 / 128) | extra MiB (64 / 128) |
|---|---|---|---|---|---|---|---|
| bwd v1 | 143.7 | 0.31× | 344.3 | 0.24× | 2.4e-06 / 2.5e-06 | 5.6e-06 / 5.6e-06 | 12.1 / 24.1 |
| bwd v2 | 90.17 | 0.49× | 357.2 | 0.23× | 2.4e-06 / 2.4e-06 | 6.5e-06 / 6.1e-06 | 12.1 / 24.1 |
| bwd v3 | 60.68 | 0.73× | 153.0 | 0.54× | 2.4e-06 / 2.4e-06 | 6.5e-06 / 6.1e-06 | 12.1 / 24.1 |
| bwd v4 (library) | 41.75 | 1.06× | 121.3 | 0.68× | 2.4e-06 / 2.4e-06 | 4.9e-06 / 5.2e-06 | 12.1 / 24.1 |
| bwd_cute (tensor cores) | 25.91 | 1.71× | 64.71 | 1.27× | 8.6e-07 / 1.1e-06 | 3.3e-06 / 3.2e-06 | 12.1 / 24.1 |
| PyTorch SDPA | 44.17 | 1.00× | 82.49 | 1.00× | 1.3e-06 / 1.4e-06 | 3.2e-06 / 3.8e-06 | 20.1 / 40.1 |
| explicit autograd | 65.10 | 0.68× | 85.48 | 0.96× | 1.1e-06 / 1.1e-06 | 1.6e-06 / 1.6e-06 | 3076.0 / 3080.0 |

**2. Dense backward (forward outside the timer; O, L from K5_CuTe) vs N, d = 64** (ms)

| Kernel | 1024 | 2048 | 4096 | 8192 | 16384 |
|---|---|---|---|---|---|
| bwd v1 | 0.793 | 2.331 | 9.123 | 36.109 | 143.7 |
| bwd v2 | 0.482 | 1.890 | 5.654 | 22.547 | 90.170 |
| bwd v3 | 0.322 | 1.238 | 3.770 | 15.084 | 60.678 |
| bwd v4 (library) | 0.227 | 0.875 | 2.631 | 10.417 | 41.753 |
| bwd_cute (tensor cores) | 0.178 | 0.516 | 1.642 | 6.049 | 25.907 |
| PyTorch SDPA | 0.311 | 1.115 | 3.121 | 11.359 | 44.173 |
| explicit autograd | 0.146 | 0.973 | 4.264 | 16.485 | 65.102 |

**2. Dense backward (forward outside the timer; O, L from K5_CuTe) vs N, d = 128** (ms)

| Kernel | 1024 | 2048 | 4096 | 8192 | 16384 |
|---|---|---|---|---|---|
| bwd v1 | 1.475 | 5.608 | 22.172 | 88.134 | 344.3 |
| bwd v2 | 1.443 | 5.719 | 22.806 | 90.967 | 357.2 |
| bwd v3 | 0.809 | 2.410 | 9.554 | 38.277 | 153.0 |
| bwd v4 (library) | 0.580 | 1.713 | 6.776 | 27.201 | 121.3 |
| bwd_cute (tensor cores) | 0.325 | 1.247 | 3.773 | 15.130 | 64.712 |
| PyTorch SDPA | 0.525 | 2.005 | 5.469 | 20.673 | 82.486 |
| explicit autograd | 0.234 | 1.347 | 5.242 | 20.414 | 85.481 |

## 3. Dense forward + backward, N = 16384

| Kernel | d=64 ms | × SDPA | d=128 ms | × SDPA | worst rel. L2 of dQ,dK,dV (64 / 128) | worst max-rel (64 / 128) | extra MiB (64 / 128) |
|---|---|---|---|---|---|---|---|
| K5_CuTe fwd + bwd v4 (attention()) | 50.75 | 1.14× | 139.2 | 0.75× | 2.4e-06 / 2.4e-06 | 4.9e-06 / 5.2e-06 | 16.1 / 32.1 |
| K5_CuTe fwd + bwd_cute | 34.99 | 1.65× | 83.73 | 1.25× | 8.6e-07 / 1.1e-06 | 3.3e-06 / 3.4e-06 | 16.1 / 32.1 |
| v4 fwd + bwd v4 | 54.83 | 1.05× | 159.2 | 0.66× | 2.4e-06 / 2.4e-06 | 5.6e-06 / 5.3e-06 | 16.1 / 32.1 |
| PyTorch SDPA fwd + bwd | 57.84 | 1.00× | 104.7 | 1.00× | 1.3e-06 / 1.4e-06 | 3.3e-06 / 3.5e-06 | 24.1 / 48.1 |

**3. Dense forward + backward vs N, d = 64** (ms)

| Kernel | 1024 | 2048 | 4096 | 8192 | 16384 |
|---|---|---|---|---|---|
| K5_CuTe fwd + bwd v4 (attention()) | 0.272 | 1.021 | 3.342 | 12.943 | 50.750 |
| K5_CuTe fwd + bwd_cute | 0.223 | 0.664 | 2.254 | 8.693 | 34.988 |
| v4 fwd + bwd v4 | 0.310 | 1.125 | 3.678 | 13.699 | 54.831 |
| PyTorch SDPA fwd + bwd | 0.370 | 1.236 | 3.768 | 14.554 | 57.845 |

**3. Dense forward + backward vs N, d = 128** (ms)

| Kernel | 1024 | 2048 | 4096 | 8192 | 16384 |
|---|---|---|---|---|---|
| K5_CuTe fwd + bwd v4 (attention()) | 0.710 | 2.089 | 8.026 | 31.929 | 139.2 |
| K5_CuTe fwd + bwd_cute | 0.412 | 1.556 | 4.956 | 19.724 | 83.730 |
| v4 fwd + bwd v4 | 0.771 | 2.475 | 9.124 | 36.552 | 159.2 |
| PyTorch SDPA fwd + bwd | 0.585 | 2.170 | 6.525 | 25.691 | 104.7 |

## 4. Block-sparse fwd, N = 4096, d = 64

Dense references (dense-forward section of the same run; its rounds agree to ~1%): K5_CuTe 0.546 ms, v4 1.006 ms. Speedups within ~5% of the ideal are at the ideal within measurement noise.

| Mask | kept | ideal × | sparse K5_CuTe ms | v4 sparse ms | PyTorch SDPA + mask ms | sparse K5 × dense K5 | v4 sparse × dense v4 | rel. L2 err (worst) | extra MiB |
|---|---|---|---|---|---|---|---|---|---|
| all blocks | 100.0% | 1.0× | 0.561 | 1.017 | 1.549 | 0.97× | 0.99× | sparse K5_CuTe: 5.5e-07; v4 sparse: 1.2e-06; PyTorch SDPA + mask: 9.1e-07 | sparse K5_CuTe: 3; v4 sparse: 1; PyTorch SDPA + mask: 65 |
| random 50% | 51.5% | 1.9× | 0.315 | 0.560 | 1.538 | 1.73× | 1.80× | sparse K5_CuTe: 5.2e-07; v4 sparse: 8.3e-07; PyTorch SDPA + mask: 8.7e-07 | sparse K5_CuTe: 3; v4 sparse: 1; PyTorch SDPA + mask: 65 |
| random 25% | 26.0% | 3.8× | 0.166 | 0.278 | 1.520 | 3.28× | 3.62× | sparse K5_CuTe: 5.0e-07; v4 sparse: 6.0e-07; PyTorch SDPA + mask: 8.3e-07 | sparse K5_CuTe: 3; v4 sparse: 1; PyTorch SDPA + mask: 65 |
| random 10% | 11.8% | 8.5× | 0.088 | 0.128 | 1.520 | 6.23× | 7.86× | sparse K5_CuTe: 4.8e-07; v4 sparse: 4.1e-07; PyTorch SDPA + mask: 7.9e-07 | sparse K5_CuTe: 3; v4 sparse: 1; PyTorch SDPA + mask: 65 |
| causal | 50.8% | 2.0× | 0.286 | 0.648 | 1.529 | 1.91× | 1.55× | sparse K5_CuTe: 4.7e-07; v4 sparse: 5.6e-07; PyTorch SDPA + mask: 7.9e-07 | sparse K5_CuTe: 3; v4 sparse: 1; PyTorch SDPA + mask: 65 |
| sliding window 2 | 4.6% | 21.7× | 0.040 | 0.055 | 1.518 | 13.68× | 18.18× | sparse K5_CuTe: 4.5e-07; v4 sparse: 2.9e-07; PyTorch SDPA + mask: 7.5e-07 | sparse K5_CuTe: 3; v4 sparse: 1; PyTorch SDPA + mask: 65 |

## 4. Block-sparse fwd, N = 4096, d = 128

Dense references (dense-forward section of the same run; its rounds agree to ~1%): K5_CuTe 1.161 ms, v4 2.287 ms. Speedups within ~5% of the ideal are at the ideal within measurement noise.

| Mask | kept | ideal × | sparse K5_CuTe ms | v4 sparse ms | PyTorch SDPA + mask ms | sparse K5 × dense K5 | v4 sparse × dense v4 | rel. L2 err (worst) | extra MiB |
|---|---|---|---|---|---|---|---|---|---|
| all blocks | 100.0% | 1.0× | 1.366 | 2.304 | 2.064 | 0.85× | 0.99× | sparse K5_CuTe: 8.0e-07; v4 sparse: 1.2e-06; PyTorch SDPA + mask: 9.5e-07 | sparse K5_CuTe: 6; v4 sparse: 2; PyTorch SDPA + mask: 66 |
| random 50% | 51.5% | 1.9× | 0.729 | 1.334 | 2.046 | 1.59× | 1.71× | sparse K5_CuTe: 7.7e-07; v4 sparse: 8.5e-07; PyTorch SDPA + mask: 8.9e-07 | sparse K5_CuTe: 6; v4 sparse: 2; PyTorch SDPA + mask: 66 |
| random 25% | 26.0% | 3.8× | 0.386 | 0.644 | 2.009 | 3.01× | 3.55× | sparse K5_CuTe: 7.4e-07; v4 sparse: 6.1e-07; PyTorch SDPA + mask: 8.6e-07 | sparse K5_CuTe: 6; v4 sparse: 2; PyTorch SDPA + mask: 66 |
| random 10% | 11.8% | 8.5× | 0.194 | 0.283 | 1.989 | 6.00× | 8.09× | sparse K5_CuTe: 7.1e-07; v4 sparse: 4.3e-07; PyTorch SDPA + mask: 8.2e-07 | sparse K5_CuTe: 6; v4 sparse: 2; PyTorch SDPA + mask: 66 |
| causal | 50.8% | 2.0× | 0.671 | 1.447 | 2.006 | 1.73× | 1.58× | sparse K5_CuTe: 7.1e-07; v4 sparse: 5.8e-07; PyTorch SDPA + mask: 8.5e-07 | sparse K5_CuTe: 6; v4 sparse: 2; PyTorch SDPA + mask: 66 |
| sliding window 2 | 4.6% | 21.7× | 0.079 | 0.107 | 1.968 | 14.74× | 21.37× | sparse K5_CuTe: 6.7e-07; v4 sparse: 3.2e-07; PyTorch SDPA + mask: 8.0e-07 | sparse K5_CuTe: 6; v4 sparse: 2; PyTorch SDPA + mask: 66 |

## 4. Block-sparse fwd, N = 8192, d = 64

Dense references (dense-forward section of the same run; its rounds agree to ~1%): K5_CuTe 2.188 ms, v4 3.133 ms. Speedups within ~5% of the ideal are at the ideal within measurement noise.

| Mask | kept | ideal × | sparse K5_CuTe ms | v4 sparse ms | PyTorch SDPA + mask ms | sparse K5 × dense K5 | v4 sparse × dense v4 | rel. L2 err (worst) | extra MiB |
|---|---|---|---|---|---|---|---|---|---|
| all blocks | 100.0% | 1.0× | 2.321 | 3.227 | 6.052 | 0.94× | 0.97× | sparse K5_CuTe: 6.4e-07; v4 sparse: 1.6e-06; PyTorch SDPA + mask: 9.5e-07 | sparse K5_CuTe: 2; v4 sparse: 2; PyTorch SDPA + mask: 258.0 |
| random 50% | 50.1% | 2.0× | 1.167 | 1.665 | 6.042 | 1.88× | 1.88× | sparse K5_CuTe: 5.8e-07; v4 sparse: 1.2e-06; PyTorch SDPA + mask: 8.9e-07 | sparse K5_CuTe: 2; v4 sparse: 2; PyTorch SDPA + mask: 258.0 |
| random 25% | 25.2% | 4.0× | 0.610 | 0.834 | 5.988 | 3.59× | 3.76× | sparse K5_CuTe: 5.4e-07; v4 sparse: 8.3e-07; PyTorch SDPA + mask: 8.5e-07 | sparse K5_CuTe: 2; v4 sparse: 2; PyTorch SDPA + mask: 258.0 |
| random 10% | 11.0% | 9.1× | 0.274 | 0.383 | 5.910 | 7.99× | 8.18× | sparse K5_CuTe: 5.1e-07; v4 sparse: 5.5e-07; PyTorch SDPA + mask: 8.2e-07 | sparse K5_CuTe: 2; v4 sparse: 2; PyTorch SDPA + mask: 258.0 |
| causal | 50.4% | 2.0× | 1.045 | 2.069 | 5.988 | 2.09× | 1.51× | sparse K5_CuTe: 5.2e-07; v4 sparse: 7.2e-07; PyTorch SDPA + mask: 8.3e-07 | sparse K5_CuTe: 2; v4 sparse: 2; PyTorch SDPA + mask: 258.0 |
| sliding window 2 | 2.3% | 42.9× | 0.061 | 0.083 | 5.870 | 35.63× | 37.75× | sparse K5_CuTe: 4.6e-07; v4 sparse: 3.0e-07; PyTorch SDPA + mask: 7.5e-07 | sparse K5_CuTe: 2; v4 sparse: 2; PyTorch SDPA + mask: 258.0 |

## 4. Block-sparse fwd, N = 8192, d = 128

Dense references (dense-forward section of the same run; its rounds agree to ~1%): K5_CuTe 4.701 ms, v4 9.104 ms. Speedups within ~5% of the ideal are at the ideal within measurement noise.

| Mask | kept | ideal × | sparse K5_CuTe ms | v4 sparse ms | PyTorch SDPA + mask ms | sparse K5 × dense K5 | v4 sparse × dense v4 | rel. L2 err (worst) | extra MiB |
|---|---|---|---|---|---|---|---|---|---|
| all blocks | 100.0% | 1.0× | 4.987 | 8.885 | 8.077 | 0.94× | 1.02× | sparse K5_CuTe: 8.8e-07; v4 sparse: 1.6e-06; PyTorch SDPA + mask: 9.7e-07 | sparse K5_CuTe: 4; v4 sparse: 4; PyTorch SDPA + mask: 260.0 |
| random 50% | 50.1% | 2.0× | 2.698 | 4.950 | 8.067 | 1.74× | 1.84× | sparse K5_CuTe: 8.4e-07; v4 sparse: 1.2e-06; PyTorch SDPA + mask: 9.2e-07 | sparse K5_CuTe: 4; v4 sparse: 4; PyTorch SDPA + mask: 260.0 |
| random 25% | 25.2% | 4.0× | 1.384 | 2.581 | 8.064 | 3.40× | 3.53× | sparse K5_CuTe: 8.0e-07; v4 sparse: 8.4e-07; PyTorch SDPA + mask: 8.8e-07 | sparse K5_CuTe: 4; v4 sparse: 4; PyTorch SDPA + mask: 260.0 |
| random 10% | 11.0% | 9.1× | 0.640 | 0.989 | 7.930 | 7.34× | 9.21× | sparse K5_CuTe: 7.6e-07; v4 sparse: 5.7e-07; PyTorch SDPA + mask: 8.5e-07 | sparse K5_CuTe: 4; v4 sparse: 4; PyTorch SDPA + mask: 260.0 |
| causal | 50.4% | 2.0× | 2.512 | 5.142 | 7.988 | 1.87× | 1.77× | sparse K5_CuTe: 7.5e-07; v4 sparse: 7.3e-07; PyTorch SDPA + mask: 8.4e-07 | sparse K5_CuTe: 4; v4 sparse: 4; PyTorch SDPA + mask: 260.0 |
| sliding window 2 | 2.3% | 42.9× | 0.132 | 0.207 | 7.866 | 35.58× | 44.02× | sparse K5_CuTe: 6.9e-07; v4 sparse: 3.2e-07; PyTorch SDPA + mask: 7.9e-07 | sparse K5_CuTe: 4; v4 sparse: 4; PyTorch SDPA + mask: 260.0 |

## 4. Block-sparse fwd, N = 16384, d = 64

Dense references (dense-forward section of the same run; its rounds agree to ~1%): K5_CuTe 8.804 ms, v4 12.418 ms. Speedups within ~5% of the ideal are at the ideal within measurement noise.

| Mask | kept | ideal × | sparse K5_CuTe ms | v4 sparse ms | PyTorch SDPA + mask ms | sparse K5 × dense K5 | v4 sparse × dense v4 | rel. L2 err (worst) | extra MiB |
|---|---|---|---|---|---|---|---|---|---|
| all blocks | 100.0% | 1.0× | 9.461 | 13.063 | 24.492 | 0.93× | 0.95× | sparse K5_CuTe: 7.4e-07; v4 sparse: 2.3e-06; PyTorch SDPA + mask: 1.0e-06 | sparse K5_CuTe: 4; v4 sparse: 4; PyTorch SDPA + mask: 1028.0 |
| random 50% | 50.2% | 2.0× | 4.887 | 7.277 | 24.304 | 1.80× | 1.71× | sparse K5_CuTe: 6.4e-07; v4 sparse: 1.6e-06; PyTorch SDPA + mask: 9.5e-07 | sparse K5_CuTe: 4; v4 sparse: 4; PyTorch SDPA + mask: 1028.0 |
| random 25% | 25.0% | 4.0× | 2.202 | 3.665 | 24.200 | 4.00× | 3.39× | sparse K5_CuTe: 5.8e-07; v4 sparse: 1.2e-06; PyTorch SDPA + mask: 8.9e-07 | sparse K5_CuTe: 4; v4 sparse: 4; PyTorch SDPA + mask: 1028.0 |
| random 10% | 10.3% | 9.7× | 0.924 | 1.289 | 23.993 | 9.53× | 9.64× | sparse K5_CuTe: 5.3e-07; v4 sparse: 7.5e-07; PyTorch SDPA + mask: 8.4e-07 | sparse K5_CuTe: 4; v4 sparse: 4; PyTorch SDPA + mask: 1028.0 |
| causal | 50.2% | 2.0× | 4.889 | 7.998 | 24.212 | 1.80× | 1.55× | sparse K5_CuTe: 5.2e-07; v4 sparse: 9.4e-07; PyTorch SDPA + mask: 8.2e-07 | sparse K5_CuTe: 4; v4 sparse: 4; PyTorch SDPA + mask: 1028.0 |
| sliding window 2 | 1.2% | 85.5× | 0.113 | 0.156 | 23.845 | 78.19× | 79.81× | sparse K5_CuTe: 4.6e-07; v4 sparse: 3.0e-07; PyTorch SDPA + mask: 7.5e-07 | sparse K5_CuTe: 4; v4 sparse: 4; PyTorch SDPA + mask: 1028.0 |

## 4. Block-sparse fwd, N = 16384, d = 128

Dense references (dense-forward section of the same run; its rounds agree to ~1%): K5_CuTe 18.171 ms, v4 36.528 ms. Speedups within ~5% of the ideal are at the ideal within measurement noise.

| Mask | kept | ideal × | sparse K5_CuTe ms | v4 sparse ms | PyTorch SDPA + mask ms | sparse K5 × dense K5 | v4 sparse × dense v4 | rel. L2 err (worst) | extra MiB |
|---|---|---|---|---|---|---|---|---|---|
| all blocks | 100.0% | 1.0× | 20.901 | 35.271 | 32.254 | 0.87× | 1.04× | sparse K5_CuTe: 9.6e-07; v4 sparse: 2.3e-06; PyTorch SDPA + mask: 1.1e-06 | sparse K5_CuTe: 8; v4 sparse: 8; PyTorch SDPA + mask: 1032.0 |
| random 50% | 50.2% | 2.0× | 12.022 | 17.793 | 31.973 | 1.51× | 2.05× | sparse K5_CuTe: 8.8e-07; v4 sparse: 1.6e-06; PyTorch SDPA + mask: 9.7e-07 | sparse K5_CuTe: 8; v4 sparse: 8; PyTorch SDPA + mask: 1032.0 |
| random 25% | 25.0% | 4.0× | 6.449 | 9.615 | 31.662 | 2.82× | 3.80× | sparse K5_CuTe: 8.3e-07; v4 sparse: 1.2e-06; PyTorch SDPA + mask: 9.1e-07 | sparse K5_CuTe: 8; v4 sparse: 8; PyTorch SDPA + mask: 1032.0 |
| random 10% | 10.3% | 9.7× | 2.290 | 4.347 | 31.572 | 7.93× | 8.40× | sparse K5_CuTe: 7.8e-07; v4 sparse: 7.6e-07; PyTorch SDPA + mask: 8.7e-07 | sparse K5_CuTe: 8; v4 sparse: 8; PyTorch SDPA + mask: 1032.0 |
| causal | 50.2% | 2.0× | 11.669 | 18.411 | 31.869 | 1.56× | 1.98× | sparse K5_CuTe: 7.8e-07; v4 sparse: 9.6e-07; PyTorch SDPA + mask: 8.7e-07 | sparse K5_CuTe: 8; v4 sparse: 8; PyTorch SDPA + mask: 1032.0 |
| sliding window 2 | 1.2% | 85.5× | 0.301 | 0.455 | 31.469 | 60.43× | 80.33× | sparse K5_CuTe: 6.7e-07; v4 sparse: 3.2e-07; PyTorch SDPA + mask: 7.9e-07 | sparse K5_CuTe: 8; v4 sparse: 8; PyTorch SDPA + mask: 1032.0 |

## 5. Block-sparse bwd, N = 4096, d = 64

| Mask | kept | ideal × | v4 sparse bwd ms | bwd_cute sparse ms | PyTorch SDPA + mask ms | explicit masked autograd ms | rel. L2 err (worst) | extra MiB |
|---|---|---|---|---|---|---|---|---|
| all blocks | 100.0% | 1.0× | 2.755 | 1.622 | 3.316 | 5.659 | v4 sparse bwd: 1.3e-06; bwd_cute sparse: 7.3e-07; PyTorch SDPA + mask: 1.2e-06; explicit masked autograd: 5.8e-07 | v4 sparse bwd: 3; bwd_cute sparse: 3; PyTorch SDPA + mask: 6; explicit masked autograd: 193.0 |
| random 50% | 51.5% | 1.9× | 1.611 | 0.952 | 3.263 | 5.642 | v4 sparse bwd: 1.0e-06; bwd_cute sparse: 7.1e-07; PyTorch SDPA + mask: 1.2e-06; explicit masked autograd: 4.8e-07 | v4 sparse bwd: 3; bwd_cute sparse: 3; PyTorch SDPA + mask: 6; explicit masked autograd: 193.0 |
| random 25% | 26.0% | 3.8× | 0.815 | 0.522 | 3.273 | 5.650 | v4 sparse bwd: 8.0e-07; bwd_cute sparse: 6.8e-07; PyTorch SDPA + mask: 1.1e-06; explicit masked autograd: 4.2e-07 | v4 sparse bwd: 3; bwd_cute sparse: 3; PyTorch SDPA + mask: 6; explicit masked autograd: 193.0 |
| random 10% | 11.8% | 8.5× | 0.397 | 0.254 | 3.261 | 5.639 | v4 sparse bwd: 6.5e-07; bwd_cute sparse: 6.4e-07; PyTorch SDPA + mask: 1.1e-06; explicit masked autograd: 3.7e-07 | v4 sparse bwd: 3; bwd_cute sparse: 3; PyTorch SDPA + mask: 6; explicit masked autograd: 193.0 |
| causal | 50.8% | 2.0× | 1.482 | 1.020 | 3.271 | 5.653 | v4 sparse bwd: 1.5e-06; bwd_cute sparse: 6.2e-07; PyTorch SDPA + mask: 1.1e-06; explicit masked autograd: 4.6e-07 | v4 sparse bwd: 3; bwd_cute sparse: 3; PyTorch SDPA + mask: 6; explicit masked autograd: 193.0 |
| sliding window 2 | 4.6% | 21.7× | 0.145 | 0.098 | 3.311 | 5.638 | v4 sparse bwd: 5.4e-07; bwd_cute sparse: 6.1e-07; PyTorch SDPA + mask: 1.0e-06; explicit masked autograd: 3.8e-07 | v4 sparse bwd: 3; bwd_cute sparse: 3; PyTorch SDPA + mask: 6; explicit masked autograd: 193.0 |

## 5. Block-sparse bwd, N = 4096, d = 128

| Mask | kept | ideal × | v4 sparse bwd ms | bwd_cute sparse ms | PyTorch SDPA + mask ms | explicit masked autograd ms | rel. L2 err (worst) | extra MiB |
|---|---|---|---|---|---|---|---|---|
| all blocks | 100.0% | 1.0× | 7.434 | 3.937 | 5.602 | 6.590 | v4 sparse bwd: 1.4e-06; bwd_cute sparse: 9.5e-07; PyTorch SDPA + mask: 1.2e-06; explicit masked autograd: 8.1e-07 | v4 sparse bwd: 6; bwd_cute sparse: 6; PyTorch SDPA + mask: 10; explicit masked autograd: 194.0 |
| random 50% | 51.5% | 1.9× | 3.920 | 2.261 | 5.577 | 6.541 | v4 sparse bwd: 1.1e-06; bwd_cute sparse: 9.4e-07; PyTorch SDPA + mask: 1.2e-06; explicit masked autograd: 6.6e-07 | v4 sparse bwd: 6; bwd_cute sparse: 6; PyTorch SDPA + mask: 10; explicit masked autograd: 194.0 |
| random 25% | 26.0% | 3.8× | 2.079 | 1.145 | 5.571 | 6.500 | v4 sparse bwd: 8.5e-07; bwd_cute sparse: 9.1e-07; PyTorch SDPA + mask: 1.2e-06; explicit masked autograd: 5.7e-07 | v4 sparse bwd: 6; bwd_cute sparse: 6; PyTorch SDPA + mask: 10; explicit masked autograd: 194.0 |
| random 10% | 11.8% | 8.5× | 0.980 | 0.573 | 5.559 | 6.478 | v4 sparse bwd: 7.4e-07; bwd_cute sparse: 8.8e-07; PyTorch SDPA + mask: 1.1e-06; explicit masked autograd: 5.0e-07 | v4 sparse bwd: 6; bwd_cute sparse: 6; PyTorch SDPA + mask: 10; explicit masked autograd: 194.0 |
| causal | 50.8% | 2.0× | 3.686 | 2.120 | 5.560 | 6.526 | v4 sparse bwd: 1.6e-06; bwd_cute sparse: 8.5e-07; PyTorch SDPA + mask: 1.2e-06; explicit masked autograd: 6.1e-07 | v4 sparse bwd: 6; bwd_cute sparse: 6; PyTorch SDPA + mask: 10; explicit masked autograd: 194.0 |
| sliding window 2 | 4.6% | 21.7× | 0.379 | 0.223 | 5.565 | 6.402 | v4 sparse bwd: 6.5e-07; bwd_cute sparse: 8.0e-07; PyTorch SDPA + mask: 1.1e-06; explicit masked autograd: 4.7e-07 | v4 sparse bwd: 6; bwd_cute sparse: 6; PyTorch SDPA + mask: 10; explicit masked autograd: 194.0 |

## 5. Block-sparse bwd, N = 8192, d = 64

| Mask | kept | ideal × | v4 sparse bwd ms | bwd_cute sparse ms | PyTorch SDPA + mask ms | explicit masked autograd ms | rel. L2 err (worst) | extra MiB |
|---|---|---|---|---|---|---|---|---|
| all blocks | 100.0% | 1.0× | 10.774 | 5.990 | 12.140 | 22.040 | v4 sparse bwd: 1.7e-06; bwd_cute sparse: 7.8e-07; PyTorch SDPA + mask: 1.2e-06; explicit masked autograd: 9.0e-07 | v4 sparse bwd: 6; bwd_cute sparse: 6; PyTorch SDPA + mask: 10; explicit masked autograd: 770.0 |
| random 50% | 50.1% | 2.0× | 5.777 | 3.187 | 12.146 | 22.006 | v4 sparse bwd: 1.3e-06; bwd_cute sparse: 7.4e-07; PyTorch SDPA + mask: 1.2e-06; explicit masked autograd: 6.8e-07 | v4 sparse bwd: 6; bwd_cute sparse: 6; PyTorch SDPA + mask: 10; explicit masked autograd: 770.0 |
| random 25% | 25.2% | 4.0× | 2.969 | 1.640 | 12.100 | 22.001 | v4 sparse bwd: 1.0e-06; bwd_cute sparse: 7.2e-07; PyTorch SDPA + mask: 1.2e-06; explicit masked autograd: 5.4e-07 | v4 sparse bwd: 6; bwd_cute sparse: 6; PyTorch SDPA + mask: 10; explicit masked autograd: 770.0 |
| random 10% | 11.0% | 9.1× | 1.385 | 0.797 | 12.099 | 22.003 | v4 sparse bwd: 7.4e-07; bwd_cute sparse: 6.9e-07; PyTorch SDPA + mask: 1.1e-06; explicit masked autograd: 4.4e-07 | v4 sparse bwd: 6; bwd_cute sparse: 6; PyTorch SDPA + mask: 10; explicit masked autograd: 770.0 |
| causal | 50.4% | 2.0× | 5.425 | 2.963 | 12.139 | 22.017 | v4 sparse bwd: 2.1e-06; bwd_cute sparse: 7.0e-07; PyTorch SDPA + mask: 1.2e-06; explicit masked autograd: 6.2e-07 | v4 sparse bwd: 6; bwd_cute sparse: 6; PyTorch SDPA + mask: 10; explicit masked autograd: 770.0 |
| sliding window 2 | 2.3% | 42.9× | 0.290 | 0.185 | 12.117 | 21.997 | v4 sparse bwd: 5.3e-07; bwd_cute sparse: 6.2e-07; PyTorch SDPA + mask: 1.0e-06; explicit masked autograd: 3.8e-07 | v4 sparse bwd: 6; bwd_cute sparse: 6; PyTorch SDPA + mask: 10; explicit masked autograd: 770.0 |

## 5. Block-sparse bwd, N = 8192, d = 128

| Mask | kept | ideal × | v4 sparse bwd ms | bwd_cute sparse ms | PyTorch SDPA + mask ms | explicit masked autograd ms | rel. L2 err (worst) | extra MiB |
|---|---|---|---|---|---|---|---|---|
| all blocks | 100.0% | 1.0× | 29.675 | 15.693 | 21.711 | 25.853 | v4 sparse bwd: 1.8e-06; bwd_cute sparse: 1.0e-06; PyTorch SDPA + mask: 1.3e-06; explicit masked autograd: 9.4e-07 | v4 sparse bwd: 12; bwd_cute sparse: 12; PyTorch SDPA + mask: 20; explicit masked autograd: 772.0 |
| random 50% | 50.1% | 2.0× | 15.010 | 8.167 | 21.587 | 25.545 | v4 sparse bwd: 1.3e-06; bwd_cute sparse: 9.8e-07; PyTorch SDPA + mask: 1.2e-06; explicit masked autograd: 7.5e-07 | v4 sparse bwd: 12; bwd_cute sparse: 12; PyTorch SDPA + mask: 20; explicit masked autograd: 772.0 |
| random 25% | 25.2% | 4.0× | 7.702 | 4.114 | 21.579 | 25.388 | v4 sparse bwd: 1.1e-06; bwd_cute sparse: 9.5e-07; PyTorch SDPA + mask: 1.2e-06; explicit masked autograd: 6.2e-07 | v4 sparse bwd: 12; bwd_cute sparse: 12; PyTorch SDPA + mask: 20; explicit masked autograd: 772.0 |
| random 10% | 11.0% | 9.1× | 3.430 | 1.966 | 21.577 | 25.225 | v4 sparse bwd: 8.1e-07; bwd_cute sparse: 9.3e-07; PyTorch SDPA + mask: 1.2e-06; explicit masked autograd: 5.3e-07 | v4 sparse bwd: 12; bwd_cute sparse: 12; PyTorch SDPA + mask: 20; explicit masked autograd: 772.0 |
| causal | 50.4% | 2.0× | 14.606 | 7.788 | 21.557 | 25.478 | v4 sparse bwd: 2.2e-06; bwd_cute sparse: 9.5e-07; PyTorch SDPA + mask: 1.2e-06; explicit masked autograd: 9.5e-07 | v4 sparse bwd: 12; bwd_cute sparse: 12; PyTorch SDPA + mask: 20; explicit masked autograd: 772.0 |
| sliding window 2 | 2.3% | 42.9× | 0.818 | 0.494 | 21.622 | 24.969 | v4 sparse bwd: 6.3e-07; bwd_cute sparse: 8.3e-07; PyTorch SDPA + mask: 1.1e-06; explicit masked autograd: 4.8e-07 | v4 sparse bwd: 12; bwd_cute sparse: 12; PyTorch SDPA + mask: 20; explicit masked autograd: 772.0 |

## 5. Block-sparse bwd, N = 16384, d = 64

| Mask | kept | ideal × | v4 sparse bwd ms | bwd_cute sparse ms | PyTorch SDPA + mask ms | explicit masked autograd ms | rel. L2 err (worst) | extra MiB |
|---|---|---|---|---|---|---|---|---|
| all blocks | 100.0% | 1.0× | 42.624 | 25.920 | 47.454 | 87.278 | v4 sparse bwd: 2.4e-06; bwd_cute sparse: 8.6e-07; PyTorch SDPA + mask: 1.3e-06; explicit masked autograd: 1.1e-06 | v4 sparse bwd: 12; bwd_cute sparse: 12; PyTorch SDPA + mask: 20; explicit masked autograd: 3076.0 |
| random 50% | 50.2% | 2.0× | 21.730 | 13.154 | 47.148 | 87.218 | v4 sparse bwd: 1.8e-06; bwd_cute sparse: 8.0e-07; PyTorch SDPA + mask: 1.2e-06; explicit masked autograd: 8.1e-07 | v4 sparse bwd: 12; bwd_cute sparse: 12; PyTorch SDPA + mask: 20; explicit masked autograd: 3076.0 |
| random 25% | 25.0% | 4.0× | 11.049 | 6.496 | 47.439 | 87.166 | v4 sparse bwd: 1.3e-06; bwd_cute sparse: 7.6e-07; PyTorch SDPA + mask: 1.2e-06; explicit masked autograd: 6.3e-07 | v4 sparse bwd: 12; bwd_cute sparse: 12; PyTorch SDPA + mask: 20; explicit masked autograd: 3076.0 |
| random 10% | 10.3% | 9.7× | 4.742 | 2.629 | 47.459 | 87.217 | v4 sparse bwd: 9.3e-07; bwd_cute sparse: 7.2e-07; PyTorch SDPA + mask: 1.1e-06; explicit masked autograd: 4.9e-07 | v4 sparse bwd: 12; bwd_cute sparse: 12; PyTorch SDPA + mask: 20; explicit masked autograd: 3076.0 |
| causal | 50.2% | 2.0× | 21.118 | 12.791 | 47.409 | 87.214 | v4 sparse bwd: 3.0e-06; bwd_cute sparse: 8.0e-07; PyTorch SDPA + mask: 1.2e-06; explicit masked autograd: 1.3e-06 | v4 sparse bwd: 12; bwd_cute sparse: 12; PyTorch SDPA + mask: 20; explicit masked autograd: 3076.0 |
| sliding window 2 | 1.2% | 85.5× | 0.633 | 0.381 | 47.407 | 87.105 | v4 sparse bwd: 5.4e-07; bwd_cute sparse: 6.2e-07; PyTorch SDPA + mask: 1.0e-06; explicit masked autograd: 3.9e-07 | v4 sparse bwd: 12; bwd_cute sparse: 12; PyTorch SDPA + mask: 20; explicit masked autograd: 3076.0 |

## 5. Block-sparse bwd, N = 16384, d = 128

| Mask | kept | ideal × | v4 sparse bwd ms | bwd_cute sparse ms | PyTorch SDPA + mask ms | explicit masked autograd ms | rel. L2 err (worst) | extra MiB |
|---|---|---|---|---|---|---|---|---|
| all blocks | 100.0% | 1.0× | 135.3 | 66.946 | 85.929 | 105.0 | v4 sparse bwd: 2.4e-06; bwd_cute sparse: 1.1e-06; PyTorch SDPA + mask: 1.4e-06; explicit masked autograd: 1.1e-06 | v4 sparse bwd: 24; bwd_cute sparse: 24; PyTorch SDPA + mask: 40; explicit masked autograd: 3080.0 |
| random 50% | 50.2% | 2.0× | 59.708 | 32.398 | 85.410 | 103.4 | v4 sparse bwd: 1.8e-06; bwd_cute sparse: 1.0e-06; PyTorch SDPA + mask: 1.3e-06; explicit masked autograd: 8.7e-07 | v4 sparse bwd: 24; bwd_cute sparse: 24; PyTorch SDPA + mask: 40; explicit masked autograd: 3080.0 |
| random 25% | 25.0% | 4.0× | 29.702 | 16.362 | 85.381 | 102.3 | v4 sparse bwd: 1.3e-06; bwd_cute sparse: 9.6e-07; PyTorch SDPA + mask: 1.2e-06; explicit masked autograd: 7.0e-07 | v4 sparse bwd: 24; bwd_cute sparse: 24; PyTorch SDPA + mask: 40; explicit masked autograd: 3080.0 |
| random 10% | 10.3% | 9.7× | 12.527 | 6.936 | 85.385 | 101.6 | v4 sparse bwd: 9.8e-07; bwd_cute sparse: 9.4e-07; PyTorch SDPA + mask: 1.2e-06; explicit masked autograd: 5.8e-07 | v4 sparse bwd: 24; bwd_cute sparse: 24; PyTorch SDPA + mask: 40; explicit masked autograd: 3080.0 |
| causal | 50.2% | 2.0× | 58.461 | 31.035 | 85.389 | 102.8 | v4 sparse bwd: 3.0e-06; bwd_cute sparse: 1.1e-06; PyTorch SDPA + mask: 1.2e-06; explicit masked autograd: 1.3e-06 | v4 sparse bwd: 24; bwd_cute sparse: 24; PyTorch SDPA + mask: 40; explicit masked autograd: 3080.0 |
| sliding window 2 | 1.2% | 85.5× | 1.736 | 1.061 | 85.356 | 100.1 | v4 sparse bwd: 6.4e-07; bwd_cute sparse: 8.2e-07; PyTorch SDPA + mask: 1.1e-06; explicit masked autograd: 4.8e-07 | v4 sparse bwd: 24; bwd_cute sparse: 24; PyTorch SDPA + mask: 40; explicit masked autograd: 3080.0 |

## 6. Block-sparse e2e, N = 4096, d = 64

| Mask | kept | ideal × | sparse K5_CuTe fwd + v4 sparse bwd (attention()) ms | sparse K5_CuTe fwd + bwd_cute ms | v4 sparse fwd + bwd ms | PyTorch SDPA + mask fwd + bwd ms | rel. L2 err (worst) | extra MiB |
|---|---|---|---|---|---|---|---|---|
| all blocks | 100.0% | 1.0× | 3.313 | 2.210 | 3.756 | 4.573 | sparse K5_CuTe fwd + v4 sparse bwd: 1.3e-06; sparse K5_CuTe fwd + bwd_cute: 7.3e-07; v4 sparse fwd + bwd: 1.3e-06; PyTorch SDPA + mask fwd + bwd: 1.2e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 4; sparse K5_CuTe fwd + bwd_cute: 4; v4 sparse fwd + bwd: 4; PyTorch SDPA + mask fwd + bwd: 71 |
| random 50% | 51.5% | 1.9× | 1.859 | 1.256 | 2.135 | 4.542 | sparse K5_CuTe fwd + v4 sparse bwd: 1.0e-06; sparse K5_CuTe fwd + bwd_cute: 7.1e-07; v4 sparse fwd + bwd: 9.5e-07; PyTorch SDPA + mask fwd + bwd: 1.2e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 4; sparse K5_CuTe fwd + bwd_cute: 4; v4 sparse fwd + bwd: 4; PyTorch SDPA + mask fwd + bwd: 71 |
| random 25% | 26.0% | 3.8× | 0.939 | 0.663 | 1.067 | 4.493 | sparse K5_CuTe fwd + v4 sparse bwd: 8.0e-07; sparse K5_CuTe fwd + bwd_cute: 6.8e-07; v4 sparse fwd + bwd: 6.9e-07; PyTorch SDPA + mask fwd + bwd: 1.1e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 4; sparse K5_CuTe fwd + bwd_cute: 4; v4 sparse fwd + bwd: 4; PyTorch SDPA + mask fwd + bwd: 71 |
| random 10% | 11.8% | 8.5× | 0.466 | 0.329 | 0.508 | 4.481 | sparse K5_CuTe fwd + v4 sparse bwd: 6.5e-07; sparse K5_CuTe fwd + bwd_cute: 6.4e-07; v4 sparse fwd + bwd: 5.3e-07; PyTorch SDPA + mask fwd + bwd: 1.1e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 4; sparse K5_CuTe fwd + bwd_cute: 4; v4 sparse fwd + bwd: 4; PyTorch SDPA + mask fwd + bwd: 71 |
| causal | 50.8% | 2.0× | 1.728 | 1.312 | 2.137 | 4.481 | sparse K5_CuTe fwd + v4 sparse bwd: 1.5e-06; sparse K5_CuTe fwd + bwd_cute: 6.2e-07; v4 sparse fwd + bwd: 1.5e-06; PyTorch SDPA + mask fwd + bwd: 1.1e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 4; sparse K5_CuTe fwd + bwd_cute: 4; v4 sparse fwd + bwd: 4; PyTorch SDPA + mask fwd + bwd: 71 |
| sliding window 2 | 4.6% | 21.7× | 0.176 | 0.131 | 0.191 | 4.476 | sparse K5_CuTe fwd + v4 sparse bwd: 5.4e-07; sparse K5_CuTe fwd + bwd_cute: 6.1e-07; v4 sparse fwd + bwd: 3.8e-07; PyTorch SDPA + mask fwd + bwd: 1.0e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 4; sparse K5_CuTe fwd + bwd_cute: 4; v4 sparse fwd + bwd: 4; PyTorch SDPA + mask fwd + bwd: 71 |

## 6. Block-sparse e2e, N = 4096, d = 128

| Mask | kept | ideal × | sparse K5_CuTe fwd + v4 sparse bwd (attention()) ms | sparse K5_CuTe fwd + bwd_cute ms | v4 sparse fwd + bwd ms | PyTorch SDPA + mask fwd + bwd ms | rel. L2 err (worst) | extra MiB |
|---|---|---|---|---|---|---|---|---|
| all blocks | 100.0% | 1.0× | 8.949 | 5.484 | 9.599 | 7.400 | sparse K5_CuTe fwd + v4 sparse bwd: 1.4e-06; sparse K5_CuTe fwd + bwd_cute: 9.5e-07; v4 sparse fwd + bwd: 1.3e-06; PyTorch SDPA + mask fwd + bwd: 1.2e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 8; sparse K5_CuTe fwd + bwd_cute: 8; v4 sparse fwd + bwd: 8; PyTorch SDPA + mask fwd + bwd: 76 |
| random 50% | 51.5% | 1.9× | 4.773 | 3.042 | 5.076 | 7.264 | sparse K5_CuTe fwd + v4 sparse bwd: 1.1e-06; sparse K5_CuTe fwd + bwd_cute: 9.4e-07; v4 sparse fwd + bwd: 9.5e-07; PyTorch SDPA + mask fwd + bwd: 1.2e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 8; sparse K5_CuTe fwd + bwd_cute: 8; v4 sparse fwd + bwd: 8; PyTorch SDPA + mask fwd + bwd: 76 |
| random 25% | 26.0% | 3.8× | 2.512 | 1.560 | 2.670 | 7.267 | sparse K5_CuTe fwd + v4 sparse bwd: 8.5e-07; sparse K5_CuTe fwd + bwd_cute: 9.1e-07; v4 sparse fwd + bwd: 7.1e-07; PyTorch SDPA + mask fwd + bwd: 1.2e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 8; sparse K5_CuTe fwd + bwd_cute: 8; v4 sparse fwd + bwd: 8; PyTorch SDPA + mask fwd + bwd: 76 |
| random 10% | 11.8% | 8.5× | 1.225 | 0.780 | 1.263 | 7.262 | sparse K5_CuTe fwd + v4 sparse bwd: 7.4e-07; sparse K5_CuTe fwd + bwd_cute: 8.8e-07; v4 sparse fwd + bwd: 5.5e-07; PyTorch SDPA + mask fwd + bwd: 1.1e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 8; sparse K5_CuTe fwd + bwd_cute: 8; v4 sparse fwd + bwd: 8; PyTorch SDPA + mask fwd + bwd: 76 |
| causal | 50.8% | 2.0× | 4.501 | 2.895 | 5.062 | 7.261 | sparse K5_CuTe fwd + v4 sparse bwd: 1.6e-06; sparse K5_CuTe fwd + bwd_cute: 8.5e-07; v4 sparse fwd + bwd: 1.5e-06; PyTorch SDPA + mask fwd + bwd: 1.2e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 8; sparse K5_CuTe fwd + bwd_cute: 8; v4 sparse fwd + bwd: 8; PyTorch SDPA + mask fwd + bwd: 76 |
| sliding window 2 | 4.6% | 21.7× | 0.467 | 0.304 | 0.493 | 7.253 | sparse K5_CuTe fwd + v4 sparse bwd: 6.5e-07; sparse K5_CuTe fwd + bwd_cute: 8.0e-07; v4 sparse fwd + bwd: 4.2e-07; PyTorch SDPA + mask fwd + bwd: 1.1e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 8; sparse K5_CuTe fwd + bwd_cute: 8; v4 sparse fwd + bwd: 8; PyTorch SDPA + mask fwd + bwd: 76 |

## 6. Block-sparse e2e, N = 8192, d = 64

| Mask | kept | ideal × | sparse K5_CuTe fwd + v4 sparse bwd (attention()) ms | sparse K5_CuTe fwd + bwd_cute ms | v4 sparse fwd + bwd ms | PyTorch SDPA + mask fwd + bwd ms | rel. L2 err (worst) | extra MiB |
|---|---|---|---|---|---|---|---|---|
| all blocks | 100.0% | 1.0× | 13.169 | 8.781 | 13.987 | 17.748 | sparse K5_CuTe fwd + v4 sparse bwd: 1.7e-06; sparse K5_CuTe fwd + bwd_cute: 7.8e-07; v4 sparse fwd + bwd: 1.7e-06; PyTorch SDPA + mask fwd + bwd: 1.2e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 8; sparse K5_CuTe fwd + bwd_cute: 8; v4 sparse fwd + bwd: 8; PyTorch SDPA + mask fwd + bwd: 268.1 |
| random 50% | 50.1% | 2.0× | 6.746 | 4.320 | 7.392 | 17.633 | sparse K5_CuTe fwd + v4 sparse bwd: 1.3e-06; sparse K5_CuTe fwd + bwd_cute: 7.4e-07; v4 sparse fwd + bwd: 1.2e-06; PyTorch SDPA + mask fwd + bwd: 1.2e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 8; sparse K5_CuTe fwd + bwd_cute: 8; v4 sparse fwd + bwd: 8; PyTorch SDPA + mask fwd + bwd: 268.1 |
| random 25% | 25.2% | 4.0× | 3.357 | 2.206 | 3.738 | 17.555 | sparse K5_CuTe fwd + v4 sparse bwd: 1.0e-06; sparse K5_CuTe fwd + bwd_cute: 7.2e-07; v4 sparse fwd + bwd: 9.3e-07; PyTorch SDPA + mask fwd + bwd: 1.2e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 8; sparse K5_CuTe fwd + bwd_cute: 8; v4 sparse fwd + bwd: 8; PyTorch SDPA + mask fwd + bwd: 268.1 |
| random 10% | 11.0% | 9.1× | 1.551 | 0.997 | 1.661 | 17.507 | sparse K5_CuTe fwd + v4 sparse bwd: 7.4e-07; sparse K5_CuTe fwd + bwd_cute: 6.9e-07; v4 sparse fwd + bwd: 6.4e-07; PyTorch SDPA + mask fwd + bwd: 1.1e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 8; sparse K5_CuTe fwd + bwd_cute: 8; v4 sparse fwd + bwd: 8; PyTorch SDPA + mask fwd + bwd: 268.1 |
| causal | 50.4% | 2.0× | 6.222 | 4.229 | 7.495 | 17.630 | sparse K5_CuTe fwd + v4 sparse bwd: 2.1e-06; sparse K5_CuTe fwd + bwd_cute: 7.0e-07; v4 sparse fwd + bwd: 2.1e-06; PyTorch SDPA + mask fwd + bwd: 1.2e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 8; sparse K5_CuTe fwd + bwd_cute: 8; v4 sparse fwd + bwd: 8; PyTorch SDPA + mask fwd + bwd: 268.1 |
| sliding window 2 | 2.3% | 42.9× | 0.326 | 0.229 | 0.347 | 17.474 | sparse K5_CuTe fwd + v4 sparse bwd: 5.3e-07; sparse K5_CuTe fwd + bwd_cute: 6.2e-07; v4 sparse fwd + bwd: 3.8e-07; PyTorch SDPA + mask fwd + bwd: 1.0e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 8; sparse K5_CuTe fwd + bwd_cute: 8; v4 sparse fwd + bwd: 8; PyTorch SDPA + mask fwd + bwd: 268.1 |

## 6. Block-sparse e2e, N = 8192, d = 128

| Mask | kept | ideal × | sparse K5_CuTe fwd + v4 sparse bwd (attention()) ms | sparse K5_CuTe fwd + bwd_cute ms | v4 sparse fwd + bwd ms | PyTorch SDPA + mask fwd + bwd ms | rel. L2 err (worst) | extra MiB |
|---|---|---|---|---|---|---|---|---|
| all blocks | 100.0% | 1.0× | 34.622 | 21.025 | 38.309 | 29.431 | sparse K5_CuTe fwd + v4 sparse bwd: 1.8e-06; sparse K5_CuTe fwd + bwd_cute: 1.0e-06; v4 sparse fwd + bwd: 1.7e-06; PyTorch SDPA + mask fwd + bwd: 1.3e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 16; sparse K5_CuTe fwd + bwd_cute: 16; v4 sparse fwd + bwd: 16; PyTorch SDPA + mask fwd + bwd: 280.1 |
| random 50% | 50.1% | 2.0× | 18.034 | 11.225 | 19.432 | 29.203 | sparse K5_CuTe fwd + v4 sparse bwd: 1.3e-06; sparse K5_CuTe fwd + bwd_cute: 9.8e-07; v4 sparse fwd + bwd: 1.3e-06; PyTorch SDPA + mask fwd + bwd: 1.2e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 16; sparse K5_CuTe fwd + bwd_cute: 16; v4 sparse fwd + bwd: 16; PyTorch SDPA + mask fwd + bwd: 280.1 |
| random 25% | 25.2% | 4.0× | 9.327 | 5.716 | 9.939 | 29.180 | sparse K5_CuTe fwd + v4 sparse bwd: 1.1e-06; sparse K5_CuTe fwd + bwd_cute: 9.5e-07; v4 sparse fwd + bwd: 9.4e-07; PyTorch SDPA + mask fwd + bwd: 1.2e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 16; sparse K5_CuTe fwd + bwd_cute: 16; v4 sparse fwd + bwd: 16; PyTorch SDPA + mask fwd + bwd: 280.1 |
| random 10% | 11.0% | 9.1× | 4.210 | 2.624 | 4.467 | 29.155 | sparse K5_CuTe fwd + v4 sparse bwd: 8.1e-07; sparse K5_CuTe fwd + bwd_cute: 9.3e-07; v4 sparse fwd + bwd: 6.6e-07; PyTorch SDPA + mask fwd + bwd: 1.2e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 16; sparse K5_CuTe fwd + bwd_cute: 16; v4 sparse fwd + bwd: 16; PyTorch SDPA + mask fwd + bwd: 280.1 |
| causal | 50.4% | 2.0× | 17.583 | 10.782 | 19.408 | 29.241 | sparse K5_CuTe fwd + v4 sparse bwd: 2.2e-06; sparse K5_CuTe fwd + bwd_cute: 9.5e-07; v4 sparse fwd + bwd: 2.1e-06; PyTorch SDPA + mask fwd + bwd: 1.2e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 16; sparse K5_CuTe fwd + bwd_cute: 16; v4 sparse fwd + bwd: 16; PyTorch SDPA + mask fwd + bwd: 280.1 |
| sliding window 2 | 2.3% | 42.9× | 0.959 | 0.612 | 1.054 | 29.199 | sparse K5_CuTe fwd + v4 sparse bwd: 6.3e-07; sparse K5_CuTe fwd + bwd_cute: 8.3e-07; v4 sparse fwd + bwd: 4.2e-07; PyTorch SDPA + mask fwd + bwd: 1.1e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 16; sparse K5_CuTe fwd + bwd_cute: 16; v4 sparse fwd + bwd: 16; PyTorch SDPA + mask fwd + bwd: 280.1 |

## 6. Block-sparse e2e, N = 16384, d = 64

| Mask | kept | ideal × | sparse K5_CuTe fwd + v4 sparse bwd (attention()) ms | sparse K5_CuTe fwd + bwd_cute ms | v4 sparse fwd + bwd ms | PyTorch SDPA + mask fwd + bwd ms | rel. L2 err (worst) | extra MiB |
|---|---|---|---|---|---|---|---|---|
| all blocks | 100.0% | 1.0× | 52.409 | 35.580 | 56.159 | 72.539 | sparse K5_CuTe fwd + v4 sparse bwd: 2.4e-06; sparse K5_CuTe fwd + bwd_cute: 8.6e-07; v4 sparse fwd + bwd: 2.4e-06; PyTorch SDPA + mask fwd + bwd: 1.3e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 16; sparse K5_CuTe fwd + bwd_cute: 16; v4 sparse fwd + bwd: 16; PyTorch SDPA + mask fwd + bwd: 1048.1 |
| random 50% | 50.2% | 2.0× | 26.434 | 17.954 | 28.387 | 71.280 | sparse K5_CuTe fwd + v4 sparse bwd: 1.8e-06; sparse K5_CuTe fwd + bwd_cute: 8.0e-07; v4 sparse fwd + bwd: 1.7e-06; PyTorch SDPA + mask fwd + bwd: 1.2e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 16; sparse K5_CuTe fwd + bwd_cute: 16; v4 sparse fwd + bwd: 16; PyTorch SDPA + mask fwd + bwd: 1048.1 |
| random 25% | 25.0% | 4.0× | 13.363 | 8.975 | 14.285 | 71.049 | sparse K5_CuTe fwd + v4 sparse bwd: 1.3e-06; sparse K5_CuTe fwd + bwd_cute: 7.6e-07; v4 sparse fwd + bwd: 1.2e-06; PyTorch SDPA + mask fwd + bwd: 1.2e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 16; sparse K5_CuTe fwd + bwd_cute: 16; v4 sparse fwd + bwd: 16; PyTorch SDPA + mask fwd + bwd: 1048.1 |
| random 10% | 10.3% | 9.7× | 5.701 | 3.580 | 6.072 | 70.875 | sparse K5_CuTe fwd + v4 sparse bwd: 9.3e-07; sparse K5_CuTe fwd + bwd_cute: 7.2e-07; v4 sparse fwd + bwd: 8.5e-07; PyTorch SDPA + mask fwd + bwd: 1.1e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 16; sparse K5_CuTe fwd + bwd_cute: 16; v4 sparse fwd + bwd: 16; PyTorch SDPA + mask fwd + bwd: 1048.1 |
| causal | 50.2% | 2.0× | 25.755 | 17.490 | 28.357 | 71.598 | sparse K5_CuTe fwd + v4 sparse bwd: 3.0e-06; sparse K5_CuTe fwd + bwd_cute: 8.0e-07; v4 sparse fwd + bwd: 3.0e-06; PyTorch SDPA + mask fwd + bwd: 1.2e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 16; sparse K5_CuTe fwd + bwd_cute: 16; v4 sparse fwd + bwd: 16; PyTorch SDPA + mask fwd + bwd: 1048.1 |
| sliding window 2 | 1.2% | 85.5× | 0.682 | 0.471 | 0.779 | 70.466 | sparse K5_CuTe fwd + v4 sparse bwd: 5.4e-07; sparse K5_CuTe fwd + bwd_cute: 6.2e-07; v4 sparse fwd + bwd: 3.8e-07; PyTorch SDPA + mask fwd + bwd: 1.0e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 16; sparse K5_CuTe fwd + bwd_cute: 16; v4 sparse fwd + bwd: 16; PyTorch SDPA + mask fwd + bwd: 1048.1 |

## 6. Block-sparse e2e, N = 16384, d = 128

| Mask | kept | ideal × | sparse K5_CuTe fwd + v4 sparse bwd (attention()) ms | sparse K5_CuTe fwd + bwd_cute ms | v4 sparse fwd + bwd ms | PyTorch SDPA + mask fwd + bwd ms | rel. L2 err (worst) | extra MiB |
|---|---|---|---|---|---|---|---|---|
| all blocks | 100.0% | 1.0× | 155.7 | 88.671 | 170.8 | 119.1 | sparse K5_CuTe fwd + v4 sparse bwd: 2.4e-06; sparse K5_CuTe fwd + bwd_cute: 1.1e-06; v4 sparse fwd + bwd: 2.4e-06; PyTorch SDPA + mask fwd + bwd: 1.4e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 32; sparse K5_CuTe fwd + bwd_cute: 32; v4 sparse fwd + bwd: 32; PyTorch SDPA + mask fwd + bwd: 1072.1 |
| random 50% | 50.2% | 2.0× | 70.661 | 43.533 | 78.046 | 117.6 | sparse K5_CuTe fwd + v4 sparse bwd: 1.8e-06; sparse K5_CuTe fwd + bwd_cute: 1.0e-06; v4 sparse fwd + bwd: 1.7e-06; PyTorch SDPA + mask fwd + bwd: 1.3e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 32; sparse K5_CuTe fwd + bwd_cute: 32; v4 sparse fwd + bwd: 32; PyTorch SDPA + mask fwd + bwd: 1072.1 |
| random 25% | 25.0% | 4.0× | 36.146 | 22.709 | 38.654 | 116.7 | sparse K5_CuTe fwd + v4 sparse bwd: 1.3e-06; sparse K5_CuTe fwd + bwd_cute: 9.6e-07; v4 sparse fwd + bwd: 1.3e-06; PyTorch SDPA + mask fwd + bwd: 1.2e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 32; sparse K5_CuTe fwd + bwd_cute: 32; v4 sparse fwd + bwd: 32; PyTorch SDPA + mask fwd + bwd: 1072.1 |
| random 10% | 10.3% | 9.7× | 15.268 | 9.509 | 16.152 | 116.6 | sparse K5_CuTe fwd + v4 sparse bwd: 9.8e-07; sparse K5_CuTe fwd + bwd_cute: 9.4e-07; v4 sparse fwd + bwd: 8.6e-07; PyTorch SDPA + mask fwd + bwd: 1.2e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 32; sparse K5_CuTe fwd + bwd_cute: 32; v4 sparse fwd + bwd: 32; PyTorch SDPA + mask fwd + bwd: 1072.1 |
| causal | 50.2% | 2.0× | 69.453 | 42.178 | 77.265 | 118.1 | sparse K5_CuTe fwd + v4 sparse bwd: 3.0e-06; sparse K5_CuTe fwd + bwd_cute: 1.1e-06; v4 sparse fwd + bwd: 3.0e-06; PyTorch SDPA + mask fwd + bwd: 1.2e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 32; sparse K5_CuTe fwd + bwd_cute: 32; v4 sparse fwd + bwd: 32; PyTorch SDPA + mask fwd + bwd: 1072.1 |
| sliding window 2 | 1.2% | 85.5× | 1.967 | 1.316 | 2.246 | 116.5 | sparse K5_CuTe fwd + v4 sparse bwd: 6.4e-07; sparse K5_CuTe fwd + bwd_cute: 8.2e-07; v4 sparse fwd + bwd: 4.2e-07; PyTorch SDPA + mask fwd + bwd: 1.1e-06 | sparse K5_CuTe fwd + v4 sparse bwd: 32; sparse K5_CuTe fwd + bwd_cute: 32; v4 sparse fwd + bwd: 32; PyTorch SDPA + mask fwd + bwd: 1072.1 |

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

**Block-list build time (excluded above)**: N=4096 all blocks block_lists 0.103 ms; N=4096 random 10% block_lists 0.097 ms; N=8192 all blocks block_lists 0.119 ms; N=8192 random 10% block_lists 0.108 ms; N=16384 all blocks block_lists 0.120 ms; N=16384 random 10% block_lists 0.118 ms; N=4096 all blocks block_lists 0.100 ms; N=4096 random 10% block_lists 0.097 ms; N=8192 all blocks block_lists 0.117 ms; N=8192 random 10% block_lists 0.114 ms; N=16384 all blocks block_lists 0.121 ms; N=16384 random 10% block_lists 0.117 ms

## 7. Sparse K5_CuTe launch order: heaviest first vs natural

Same kernel, same blocks; only the order the query blocks are launched in changes (outputs bit-identical).

| d | N | mask | heaviest first ms | natural ms | natural / heaviest first |
|---|---|---|---|---|---|
| 64 | 4096 | causal | 0.328 | 0.390 | 1.190× |
| 64 | 8192 | causal | 1.153 | 1.392 | 1.207× |
| 64 | 16384 | causal | 4.682 | 5.087 | 1.087× |
| 64 | 4096 | random 10% | 0.099 | 0.098 | 0.990× |
| 64 | 8192 | random 10% | 0.299 | 0.291 | 0.974× |
| 64 | 16384 | random 10% | 1.021 | 1.016 | 0.995× |
| 64 | 4096 | random 50% | 0.354 | 0.350 | 0.986× |
| 64 | 8192 | random 50% | 1.240 | 1.236 | 0.997× |
| 64 | 16384 | random 50% | 4.826 | 4.839 | 1.003× |
| 128 | 4096 | causal | 0.771 | 0.925 | 1.200× |
| 128 | 8192 | causal | 2.883 | 3.611 | 1.253× |
| 128 | 16384 | causal | 10.842 | 11.487 | 1.059× |
| 128 | 4096 | random 10% | 0.225 | 0.217 | 0.965× |
| 128 | 8192 | random 10% | 0.707 | 0.732 | 1.035× |
| 128 | 16384 | random 10% | 2.245 | 2.570 | 1.145× |
| 128 | 4096 | random 50% | 0.828 | 0.824 | 0.995× |
| 128 | 8192 | random 50% | 3.017 | 3.091 | 1.025× |
| 128 | 16384 | random 50% | 11.298 | 11.107 | 0.983× |

## 8. Sparse K5_CuTe key-tile size (Bc) sweep

| d | N | mask | Bc a ms | Bc b ms | b / a |
|---|---|---|---|---|---|
| 64 | 4096 | all blocks | Bc=32: 0.589 | Bc=64: 0.629 | 1.068× |
| 64 | 4096 | causal | Bc=32: 0.305 | Bc=64: 0.350 | 1.146× |
| 64 | 4096 | random 10% | Bc=32: 0.093 | Bc=64: 0.105 | 1.132× |
| 64 | 4096 | random 25% | Bc=32: 0.180 | Bc=64: 0.204 | 1.134× |
| 64 | 4096 | random 50% | Bc=32: 0.332 | Bc=64: 0.361 | 1.088× |
| 64 | 4096 | sliding window 2 | Bc=32: 0.042 | Bc=64: 0.041 | 0.974× |
| 64 | 16384 | all blocks | Bc=32: 9.523 | Bc=64: 10.165 | 1.067× |
| 64 | 16384 | causal | Bc=32: 4.599 | Bc=64: 5.122 | 1.114× |
| 64 | 16384 | random 10% | Bc=32: 1.005 | Bc=64: 1.105 | 1.099× |
| 64 | 16384 | random 25% | Bc=32: 2.384 | Bc=64: 2.639 | 1.107× |
| 64 | 16384 | random 50% | Bc=32: 4.800 | Bc=64: 5.208 | 1.085× |
| 64 | 16384 | sliding window 2 | Bc=32: 0.124 | Bc=64: 0.152 | 1.224× |
| 128 | 4096 | all blocks | Bc=16: 1.428 | Bc=32: 1.504 | 1.053× |
| 128 | 4096 | causal | Bc=16: 0.721 | Bc=32: 0.777 | 1.078× |
| 128 | 4096 | random 10% | Bc=16: 0.210 | Bc=32: 0.225 | 1.071× |
| 128 | 4096 | random 25% | Bc=16: 0.421 | Bc=32: 0.449 | 1.064× |
| 128 | 4096 | random 50% | Bc=16: 0.799 | Bc=32: 0.826 | 1.035× |
| 128 | 4096 | sliding window 2 | Bc=16: 0.087 | Bc=32: 0.081 | 0.931× |
| 128 | 16384 | all blocks | Bc=16: 23.901 | Bc=32: 21.944 | 0.918× |
| 128 | 16384 | causal | Bc=16: 11.634 | Bc=32: 11.058 | 0.950× |
| 128 | 16384 | random 10% | Bc=16: 2.310 | Bc=32: 2.590 | 1.121× |
| 128 | 16384 | random 25% | Bc=16: 6.012 | Bc=32: 5.959 | 0.991× |
| 128 | 16384 | random 50% | Bc=16: 12.053 | Bc=32: 11.352 | 0.942× |
| 128 | 16384 | sliding window 2 | Bc=16: 0.295 | Bc=32: 0.326 | 1.104× |
