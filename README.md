# Dense and Block-Sparse FlashAttention in CUDA

CMPT 479/982 course project: Alyas Nasiri, Ankush Singh.

We wrote FP32 FlashAttention forward and backward kernels from scratch in CUDA, for one attention head with
head dim d = 64 or 128. The same kernels also handle **block-sparse** attention.
They are packaged as a PyTorch extension with autograd support.
Nothing of size N × N is ever stored, so extra memory grows with N, not N².

```python
import torch
from flash_attn import attention, sliding_window_mask

q, k, v = (torch.randn(4096, 64, device="cuda", requires_grad=True) for _ in range(3))
o = attention(q, k, v)                                   # dense
o = attention(q, k, v, sliding_window_mask(4096, 2))     # block-sparse: 64x64 blocks within ±2 of the diagonal
o.sum().backward()                                       # dQ, dK, dV from our backward kernel
```

## Install, test, benchmark

Requirements: an NVIDIA GPU, CUDA toolkit (nvcc), and PyTorch ≥ 2.1 built for the same CUDA version.

```bash
git submodule update --init third_party/cutlass   # CUTLASS v4.8.1 headers for fwd_cute.cu (or clone with --recursive)
pip install -e . --no-build-isolation     # builds flash_attn._C
python -m pytest tests -q                 # fwd + bwd vs fp64 reference, dense and sparse, both forwards
bash run_all.sh                           # install, test, all benchmarks, plots -> results/<gpu>/
```

## Layout

| Path | What it is |
|---|---|
| `csrc/fwd_cute.cu` | **Forward, library default (K5_CuTe)**: tensor cores with 3xTF32 (FP32 accuracy and range), written with CuTe; dense or block-sparse; `attention(..., forward="v4")` selects fwd_v4 instead |
| `csrc/util.cuh` | Helpers for `fwd_cute.cu`, `fwd_k4_ablate.cu`, `naive.cu`: checks, block-sparse tile walk, split-KV |
| `csrc/fwd_k4_ablate.cu` | K4 → K5_CuTe ablation builds of the tensor-core forward, one optimization per compile switch (benchmark-only) |
| `csrc/naive.cu` | Materialized baseline: S = QKᵀ stored N × N, softmax, P·V (benchmark-only) |
| `csrc/fwd_v4.cu` | **Forward v4**: register-tiled, online softmax, `template <int D, bool SPARSE>`, saves logsumexp |
| `csrc/bwd_cute.cu` | **Backward, library default (B5, bwd_cute)**: tensor cores with 3xTF32, written with CuTe; dense or block-sparse; `attention(..., backward="v4")` selects bwd_v4 instead |
| `csrc/bwd_v4.cu` | **Backward v4**: one fused kernel per key block (FA2-style), dQ via `atomicAdd`, same template |
| `csrc/fwd_v1..v3.cu`, `csrc/bwd_v1..v3.cu` | Earlier versions v1–v3 of each pass (benchmark-only; see the history tables below) |
| `csrc/rowdot.cuh` | `D_i = dO_i · O_i`, the precomputed row sum used by softmax backward |
| `csrc/common.cuh`, `flash_attn.h`, `bindings.cpp` | Shared helpers, host API, Python binding |
| `flash_attn/` | `attention()` (autograd function), `reference()` (materialized PyTorch), mask builders |
| `bench/` | `bench_fwd.py`, `bench_bwd.py`, `bench_sparse.py`, `plot.py` |
| `tests/` | pytest correctness suite |
| `results/<gpu>/` | Benchmark output: `.txt`, `.json`, `.png` |

## How it works

**Forward** (`csrc/fwd_v4.cu`). Each CTA of 128 threads keeps one tile of Q in shared memory: 64 rows at d = 64,
32 rows at d = 128. It streams K and V through shared memory, 32 keys at a time. Each thread holds a 4×4
(or 2×4) tile of scores and a slice of the output in registers. Every 128-bit shared-memory load therefore feeds
many FMAs. The softmax is computed online, with a running max and sum per row. The kernel writes O and the row
logsumexp `lse`.

**Backward** (`csrc/bwd_v4.cu`). Each CTA owns a block of keys and streams all queries past it. It rebuilds
`P = exp(S − lse)` one tile at a time, and keeps dK and dV in registers. dQ, which needs a sum over all keys, is
accumulated with `atomicAdd`. Fusing everything into one kernel computes S and dP once instead of twice. With the
same block size, that is 1.2× (d = 64) and 1.4× (d = 128) faster than the two-kernel version (bwd v3).

**Block-sparse.** The mask is defined on 64×64 blocks: `block_mask` is a bool tensor of shape (⌈N/64⌉, ⌈N/64⌉).
`flash_attn.block_lists` turns it into a CSR list per query block for the forward and a CSC list per key block for
the backward. The dense and sparse kernels share one loop body, a template flag, and differ only in which tiles
they visit. Skipped blocks are never loaded, and the dense path compiles to the same code as before.
Rows that keep no block get O = 0 and zero gradients.

**Optimisation history** (N = 16384, the time ratio is measured on the RTX 4070 Laptop; details in the report):

| Version | Change | fwd d=64 | fwd d=128 |
|---|---|---|---|
| fwd v1 | warp owns 8 rows, lane = key, shuffles to broadcast P | 28.6 ms | 57.1 ms |
| fwd v2 | float4 shared loads, P staged in smem, deferred row-sum | 11.1 ms | 32.6 ms |
| fwd v3 | register tiling: each thread owns a TM×4 score tile | 8.4 ms | 22.1 ms |
| **fwd v4 (library)** | v3 templated on d, saves lse, block-sparse support | **8.4 ms** | **22.1 ms** |

| Version | Change | bwd d=64 | bwd d=128 |
|---|---|---|---|
| bwd v1 | two kernels (dQ; dK/dV), warp-per-rows layout | 92.3 ms | 221.8 ms |
| bwd v2 | float4 loads, ds staged in smem | 61.8 ms | 226.4 ms |
| bwd v3 | register tiling (same layout as forward) | 39.1 ms | 98.2 ms |
| **bwd v4 (library)** | one fused kernel, dQ via atomics | **28.1 ms** | **69.4 ms** |

## Results

All inputs and outputs are FP32, with batch 1 and one head. Times are the median of CUDA-event timings, after warm-up.
Memory is the extra GPU memory a call allocates on top of its inputs.
"SDPA" is `torch.nn.functional.scaled_dot_product_attention`. With FP32 inputs PyTorch uses its memory-efficient
kernel, because its FlashAttention backend only supports FP16 and BF16.
"explicit" is `softmax(QKᵀ/√d) V` with cuBLAS matmuls, which stores the N × N matrices.

### Dense, N = 16384

| GPU | Pass | d | ours | SDPA | explicit |
|---|---|---|---|---|---|
| RTX 4070 Laptop | fwd | 64 | **8.4 ms**, 4 MiB | 13.1 ms, 4 MiB | 28.5 ms, 2052 MiB |
| RTX 4070 Laptop | fwd | 128 | **22.1 ms**, 8 MiB | 24.1 ms, 8 MiB | 30.6 ms, 2056 MiB |
| RTX 4070 Laptop | bwd | 64 | **28.1 ms**, 12 MiB | 41.6 ms, 20 MiB | skipped (> 8 GB) |
| RTX 4070 Laptop | bwd | 128 | **69.4 ms**, 24 MiB | 78.8 ms, 40 MiB | skipped (> 8 GB) |
| RTX 2000 Ada | fwd | 64 | _TBD_ | _TBD_ | _TBD_ |
| RTX 2000 Ada | fwd | 128 | _TBD_ | _TBD_ | _TBD_ |
| RTX 2000 Ada | bwd | 64 | _TBD_ | _TBD_ | _TBD_ |
| RTX 2000 Ada | bwd | 128 | _TBD_ | _TBD_ | _TBD_ |

On the RTX 4070 Laptop our kernels beat SDPA for N ≥ 4096 in both passes; at d = 64 the forward reaches
8.2 TFLOP/s. PyTorch's explicit cuBLAS path is faster at small N (≤ 1024, and for the d = 128 backward up to N = 4096), where it
still fits in memory: our grid has too few CTAs to fill the GPU, and cuBLAS uses the FP32 units more efficiently. The maximum error is under 5e-7 in the forward and under 1e-5 (relative) in the backward, compared
with an fp64 reference.

| | RTX 4070 Laptop | RTX 2000 Ada |
|---|---|---|
| Forward time vs N | ![](results/nvidia_geforce_rtx_4070_laptop_gpu/fwd_time.png) | _TBD_ |
| Backward time vs N | ![](results/nvidia_geforce_rtx_4070_laptop_gpu/bwd_time.png) | _TBD_ |
| Extra memory vs N | ![](results/nvidia_geforce_rtx_4070_laptop_gpu/memory.png) | _TBD_ |

### Block-sparse, N = 16384

| GPU | Mask (block density) | fwd d=64 | fwd+bwd d=64 | fwd d=128 | fwd+bwd d=128 |
|---|---|---|---|---|---|
| RTX 4070 Laptop | dense kernel (1.0) | 8.4 ms | 36.6 ms | 22.1 ms | 92.1 ms |
| RTX 4070 Laptop | random (0.50) | 4.2 ms | 18.2 ms | 11.3 ms | 49.0 ms |
| RTX 4070 Laptop | random (0.25) | 2.2 ms | 9.0 ms | 5.6 ms | 24.5 ms |
| RTX 4070 Laptop | random (0.10) | 1.0 ms | 3.8 ms | 2.4 ms | 10.2 ms |
| RTX 4070 Laptop | sliding window (0.095) | 0.95 ms | 3.5 ms | 2.2 ms | 9.4 ms |
| RTX 4070 Laptop | SDPA + bool mask (any) | 22.1 ms | 65.7 ms | 34.9 ms | 115.5 ms |
| RTX 2000 Ada | _TBD_ | | | | |

Runtime scales almost linearly with the fraction of kept blocks. SDPA cannot skip work from a mask: it gets
*slower* with a mask than without one, and the dense N × N boolean mask costs 1.25 GiB. The sparse timings
include building the block lists from the mask, a `nonzero` call with a host sync, which dominates at small N.

![](results/nvidia_geforce_rtx_4070_laptop_gpu/sparse.png)

## Limitations

- FP32 CUDA cores only: no tensor cores, no FP16/BF16, no dropout, no causal mask at element level.
  A causal mask is possible at block level, but the diagonal blocks would need element masking.
- One head with inputs of shape (N, d). Batches and heads need a Python loop.
- At d = 128 only one CTA fits per SM, limited by shared memory.
- Sparse mode with every block kept is 2% (fwd) / 9% (bwd) slower than the dense path at d = 128, a
  code-generation effect. Dense calls use the dense instance, so they are unaffected.
- Backward results are not bitwise deterministic, because the `atomicAdd` order varies between runs (differences ~1e-7).

## References

1. T. Dao, D. Y. Fu, S. Ermon, A. Rudra, C. Ré. *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness.* NeurIPS 2022.
2. T. Dao. *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning.* ICLR 2024.
3. A. Timashov. *Deriving the FlashAttention Backward Pass*, 2026. timashov.ai/blog/2026/attention-backward
