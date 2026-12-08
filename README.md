# Dense and Block-Sparse FlashAttention in CUDA

CMPT 479/982 course project: Alyas Nasiri, Ankush Singh.

FlashAttention forward and backward kernels written from scratch in CUDA, for one attention head with head dim
d = 64 or 128, FP32 inputs and outputs. The same kernels also handle **block-sparse** attention (64 × 64 blocks).
They are packaged as a PyTorch extension with autograd support. Nothing of size N × N is ever stored, so extra
memory grows with N, not N².

The library default runs on tensor cores with **3xTF32**: each FP32 value is split into a TF32 high and low part and
each product is computed as three tensor-core products, which keeps FP32 accuracy and range. On an RTX 2000 Ada,
forward + backward is **1.67× (d = 64) and 1.25× (d = 128) faster than PyTorch's FP32
`scaled_dot_product_attention`**, at lower error against a float64 reference (N = 16384).

```python
import torch
from flash_attn import attention, sliding_window_mask

q, k, v = (torch.randn(4096, 64, device="cuda", requires_grad=True) for _ in range(3))
o = attention(q, k, v)                                   # dense
o = attention(q, k, v, sliding_window_mask(4096, 2))     # block-sparse: 64x64 blocks within ±2 of the diagonal
o.sum().backward()                                       # dQ, dK, dV
o = attention(q, k, v, forward="v4", backward="v4")      # the CUDA-core kernels instead of the tensor-core ones
```

## Install, test, benchmark

Requirements: an NVIDIA GPU with compute capability 8.0 or newer (tensor-core TF32), the CUDA toolkit (nvcc), and
PyTorch ≥ 2.1 built for the same CUDA version.

```bash
git clone --recursive <this repo>                 # or: git submodule update --init third_party/cutlass
pip install -e . --no-build-isolation             # builds flash_attn._C (CUTLASS v4.8.1 headers for the CuTe kernels)
python -m pytest tests -q                         # 400 tests: forward and backward against float64, dense and sparse
python -I bench/report_bench.py results/<gpu>/report      # every number in the report (about 15 min)
python3 bench/summarize_report.py results/<gpu>/report    # tables -> SUMMARY.md, plus bench/plot_report.py for figures
```

`bench/README_report.md` describes each benchmark, the timing protocol and how to reproduce every result below.

## Layout

| Path | What it is |
|---|---|
| `csrc/fwd_cute.cu` | **Forward, library default (K5_CuTe)**: 3xTF32 tensor cores, written with CuTe; dense or block-sparse |
| `csrc/bwd_cute.cu` | **Backward, library default (B5)**: 3xTF32 tensor cores, written with CuTe; dense or block-sparse |
| `csrc/fwd_v4.cu`, `csrc/bwd_v4.cu` | Forward and backward v4: FP32 CUDA cores, register-tiled; `forward="v4"` / `backward="v4"` |
| `csrc/fwd_v1..v3.cu`, `csrc/bwd_v1..v3.cu` | Earlier versions of each pass (benchmark-only; the optimization ladders below) |
| `csrc/fwd_k4_ablate.cu` | K4 → K5_CuTe ablation builds, one optimization per compile switch (benchmark-only) |
| `csrc/naive.cu` | Materialized baseline: S = QKᵀ stored N × N, softmax, P·V (benchmark-only) |
| `csrc/util.cuh`, `csrc/common.cuh`, `csrc/rowdot.cuh` | Shared helpers: input checks, block-sparse tile walk, split-KV, `D = rowsum(dO ∘ O)` |
| `csrc/flash_attn.h`, `csrc/bindings.cpp` | Host API and Python binding |
| `flash_attn/` | `attention()` (autograd function), `reference()` (materialized PyTorch), mask builders |
| `bench/` | `report_bench.py` (the report's measurements), `sparse_flex_sweep.py` (FlexAttention baseline), `industry_compare.py` (other FP32 options and the roofline sweep), `sdpa_backend_check.py` (what PyTorch's FP32 SDPA runs), summaries and plots |
| `tests/` | pytest correctness suite |
| `results/nvidia_rtx_2000_ada_generation/` | All results on the RTX 2000 Ada: `report/SUMMARY.md` (main tables), `report/plots/`, a replicate on a second card, `sparse_flex/`, `industry_compare/` |
| `third_party/cutlass` | CUTLASS v4.8.1 (submodule; CuTe headers) |

## How it works

**Forward, K5_CuTe** (`csrc/fwd_cute.cu`). Each CTA of 8 warps owns 128 query rows and streams K and V tiles through
shared memory with `cp.async` double buffering, so the next tile loads while the current one is computed. Both
products, S = QKᵀ and O += PV, are tensor-core MMAs (16×8×8, TF32) with the 3xTF32 split; P stays in registers and
feeds the second MMA directly. Each tile's P·V product goes into a fresh accumulator that is then added in FP32,
because the tensor core truncates as it accumulates. At d = 64, Q stays in registers. For short sequences the keys
are split over extra CTAs (split-KV) and the pieces are merged exactly afterwards.

**Backward, B5** (`csrc/bwd_cute.cu`). The FlashAttention-2 schedule of bwd v4 on tensor cores: each CTA owns a
block of keys, streams query tiles past it, rebuilds `P = exp(S − lse)` per tile from the forward's logsumexp, and
keeps dK and dV in FP32 registers. All five products (S, dP, dV, dK, dQ) are 3xTF32 MMAs; dQ is added with
`atomicAdd`.

**Forward v4** (`csrc/fwd_v4.cu`). Each CTA of 128 threads keeps one tile of Q in shared memory: 64 rows at d = 64,
32 rows at d = 128. It streams K and V through shared memory, 32 keys at a time. Each thread holds a 4×4 (or 2×4)
tile of scores and a slice of the output in registers, so every 128-bit shared-memory load feeds many FMAs. The
softmax is computed online, with a running max and sum per row.

**Backward v4** (`csrc/bwd_v4.cu`). One fused kernel per key block: it rebuilds P tile by tile, keeps dK and dV in
registers and accumulates dQ with `atomicAdd`. Computing S and dP once instead of twice makes it 1.2× (d = 64) and
1.4× (d = 128) faster than the two-kernel version (bwd v3).

**Block-sparse.** The mask is defined on 64×64 blocks: `block_mask` is a bool tensor of shape (⌈N/64⌉, ⌈N/64⌉).
`flash_attn.block_lists` turns it into a CSR list per query block (forward) and a CSC list per key block
(backward). The kernels visit only the kept blocks; skipped blocks are never loaded. Rows that keep no block get
O = 0 and zero gradients. In the sparse forward a CTA covers one 64-row mask row (or two, with 8 warps, for
near-dense masks at d = 128); the key-tile size is picked from the work per row, and the query blocks with the most
kept blocks are launched first.

## Results (RTX 2000 Ada, N = 16384)

FP32 inputs and outputs, batch 1, one head. Median of 3 interleaved rounds of CUDA-event timings after warm-up, all
kernels in one process on the same inputs; a second RTX 2000 Ada agrees within 1–2%. Errors are relative L2 against
a float64 reference. Full tables, every N and the memory columns: `results/nvidia_rtx_2000_ada_generation/report/SUMMARY.md`.

**Forward ladder** (ms, d = 64 / 128):

| Kernel | Change | d = 64 | d = 128 |
|---|---|---|---|
| naive | S stored N × N (1 GB extra memory) | 72.7 | 132.0 |
| K1 (fwd v1) | warp owns 8 rows, lane = key, shuffles to broadcast P | 44.7 | 90.7 |
| K2 (fwd v2) | float4 shared loads, padded rows, P staged in shared memory | 18.5 | 52.8 |
| K3 (fwd v3) | register tiling, 4×4 score tile per thread (64 rows per CTA) | 12.7 | 29.8 |
| K4 | tensor cores with 3xTF32 (CuTe), simple loads | 10.4 | 21.3 |
| K4 + overlap | cp.async double buffering | 9.6 | 18.5 |
| **K5_CuTe** | + Q in registers (d = 64), split-KV for short inputs | **8.96** | **18.4** |
| PyTorch SDPA FP32 | memory-efficient kernel, also 3xTF32 | 14.8 | 21.8 |

K5_CuTe is 1.66× / 1.18× faster than SDPA at relative error 7.4e-7 / 9.6e-7 (SDPA: 1.0e-6 / 1.1e-6).

**Backward ladder** (ms, forward outside the timer):

| Kernel | Change | d = 64 | d = 128 |
|---|---|---|---|
| bwd v1 | two kernels (dQ; dK/dV), warp per rows | 145.5 | 348.9 |
| bwd v2 | float4 loads, dS staged in shared memory | 91.2 | 361.8 |
| bwd v3 | register tiling | 61.1 | 154.9 |
| bwd v4 | one fused kernel, dQ via atomics | 42.1 | 123.2 |
| **B5 (bwd_cute)** | the same schedule on tensor cores, 3xTF32 | **26.3** | **65.6** |
| PyTorch SDPA FP32 | backward | 44.4 | 83.4 |

**Forward + backward** (the library default, K5_CuTe + B5): 35.3 / 84.8 ms against 59.2 / 106.0 ms for SDPA,
1.67× / 1.25× faster, with relative error 8.6e-7 / 1.1e-6 (SDPA 1.3e-6 / 1.4e-6).

**Block-sparse, against FlexAttention** (ms, forward / forward + backward, d = 64; FlexAttention = `torch.compile(flex_attention)`
in FP32 with the same 64 × 64 block masks, default compile mode):

| Mask (blocks kept) | Ours | FlexAttention | Ours, d = 128 | FlexAttention, d = 128 |
|---|---|---|---|---|
| all blocks (100%) | 8.71 / 34.5 | 32.6 / 239 | 20.9 / 89.1 | 591 / 998 |
| random 50% | 4.59 / 17.5 | 16.6 / 120 | 11.0 / 43.7 | 298 / 503 |
| causal (50%) | 4.24 / 16.9 | 17.2 / 121 | 10.8 / 42.4 | 304 / 510 |
| random 25% | 2.19 / 8.72 | 8.31 / 60.1 | 5.94 / 22.9 | 149 / 251 |
| random 10% | 0.93 / 3.58 | 3.60 / 24.9 | 2.21 / 9.78 | 62.1 / 104 |
| sliding window (1.2%) | 0.11 / 0.60 | 0.46 / 3.03 | 0.29 / 1.23 | 7.01 / 11.9 |

Both kernels skip masked blocks and time falls with the fraction kept. FlexAttention's FP32 path at d = 128 is not
tuned on this GPU, so read the right half as "FlexAttention in FP32 as shipped". PyTorch SDPA with a boolean mask
computes every block (about 24 / 32 ms forward whatever the mask) and allocates about 1 GB extra at N = 16384.
More: every N in `results/nvidia_rtx_2000_ada_generation/sparse_flex/` and the report summary.

**Roofline.** The forward is compute-bound: even with no cache reuse its intensity (64 FLOP/byte) is past the
3xTF32 ridge point (45 FLOP/byte), and it runs at 77–81% of the 3xTF32 roof from N = 8K to 64K
(`results/nvidia_rtx_2000_ada_generation/industry_compare/roofline.png`). DRAM traffic is bounded, not measured:
Nsight Compute is admin-only on the lab PCs.

**What "PyTorch SDPA in FP32" is.** On this GPU it runs PyTorch's memory-efficient CUTLASS kernel with 3xTF32 tensor
cores, not FP32 CUDA cores and not FlashAttention-2 (which needs FP16/BF16): `bench/sdpa_backend_check.py`.

Earlier development numbers from an RTX 4070 Laptop GPU are in `results/nvidia_geforce_rtx_4070_laptop_gpu/`.

## Limitations

- FP32 inputs only: no FP16/BF16 input mode (casting to BF16 and running FlashAttention-2 is about 5× faster than our
  kernels on this GPU, at about 4,000× the error), no dropout, no element-level masks inside a block.
- One head with inputs of shape (N, d), d = 64 or 128. Batches and heads need a Python loop.
- At d = 128 only one CTA fits per SM, limited by shared memory.
- Sparse forward at d = 128 runs 15–20% below the ideal speedup (time ∝ blocks kept); at d = 64 it is at the ideal.
- Backward results are not bitwise deterministic, because the `atomicAdd` order varies between runs
  (differences ~1e-7).

## References

1. T. Dao, D. Y. Fu, S. Ermon, A. Rudra, C. Ré. *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness.* NeurIPS 2022.
2. T. Dao. *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning.* ICLR 2024.
3. H. Ootomo, R. Yokota. *Recovering single precision accuracy from Tensor Cores while surpassing the FP32 theoretical peak performance.* IJHPCA 2022 (3xTF32).
4. NVIDIA CUTLASS and CuTe, v4.8.1. github.com/NVIDIA/cutlass
5. PyTorch FlexAttention. pytorch.org/blog/flexattention
6. A. Timashov. *Deriving the FlashAttention Backward Pass*, 2026. timashov.ai/blog/2026/attention-backward
