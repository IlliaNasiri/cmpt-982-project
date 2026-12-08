# Report measurements

`report_bench.py` produces every number in the report from this repo's code, in one process on one GPU, with the
same inputs for every kernel. `summarize_report.py` turns its CSVs into the report tables (`SUMMARY.md`) and
`plot_report.py` draws the figures.

```bash
git submodule update --init third_party/cutlass
python setup.py build_ext --inplace
python -I bench/report_bench.py results/<gpu>/report      # about 15 min on an RTX 2000 Ada (builds are cached after)
python3 bench/summarize_report.py results/<gpu>/report
python3 bench/plot_report.py results/<gpu>/report
```

Protocol: CUDA events, 3 warm-up launches, then the median of 8 (N = 16384), 20 (N ≤ 4096) or 50 (N = 1024)
launches; every kernel is timed once per round and the table value is the median of 3 rounds. Memory is the peak
extra allocation of one call. Errors are against a float64 reference computed in row chunks. Block lists and
element masks are built outside the timed region (their cost is in `sparse_list_build.csv`).

| Name in the tables | Code |
|---|---|
| K1, K2 | `csrc/fwd_v1.cu`, `csrc/fwd_v2.cu` |
| K3 | `csrc/fwd_v3.cu`; at d = 128 built with `-DBR_ROWS=64` (the 32-row default is listed too) |
| v4 | `csrc/fwd_v4.cu` (`attention(..., forward="v4")`) |
| K4 and its steps | `csrc/fwd_k4_ablate.cu` with the switches listed in the file; no switch = K5_CuTe, bit-identical to `fwd_cute` |
| K5_CuTe | `csrc/fwd_cute.cu` (library default forward) |
| naive | `csrc/naive.cu` (S stored N × N) |
| bwd v1–v4 | `csrc/bwd_v1.cu` … `csrc/bwd_v4.cu` (v4 = library backward) |
| sparse K5_CuTe, v4 sparse | `fwd_cute` / `fwd_v4` with the CSR block lists; backward `bwd_v4` with CSR + CSC lists |
| order | sparse K5_CuTe, `heavy_first=True` (default) vs `False` |
| Bc sweep | sparse K5_CuTe, `Bc` argument of `fwd_cute` |

## Runs in this repo (Dec 7, 21:18, code at the commit that added these results)

- `results/nvidia_rtx_2000_ada_generation/report/`: the report's numbers (secb1013-d10, GPU idle, no other users):
  CSVs, `SUMMARY.md`, `plots/`, `run.log`, `env_start.txt` / `env_end.txt`.
- `results/nvidia_rtx_2000_ada_generation/report_replicate_d07/`: the same script at the same time on a second
  RTX 2000 Ada (secb1013-d07). Times agree with d10 to within about 1–2% (d07 is slightly faster), and the ratios in
  the tables (× SDPA, ablation steps, heaviest-first gain) agree to within about 1%.
- Noise: the dense sections' rounds agree to about 1%. Short calls in the sparse sections (a few ms, run right after
  the masked-SDPA calls) drift by up to about 10% between rounds, e.g. sparse K5 at d = 128, random 25%, reads
  5.5 / 6.7 / 6.7 ms; compare variants measured in the same round (`bc_sweep`, `order`) rather than across sections.

## Appendix: what "PyTorch SDPA in FP32" runs

Every comparison in the report is against `torch.nn.functional.scaled_dot_product_attention` (SDPA) with FP32
inputs. On our GPU that is **not** FP32 CUDA-core math and **not** FlashAttention-2: it is PyTorch's
memory-efficient attention kernel (from xFormers, built on CUTLASS), whose matrix products run on **TF32 tensor
cores with the 3xTF32 error correction** (each FP32 value split into a TF32 big and small part, three products per
multiply-add). That is the same numerics as our K5_CuTe forward and `bwd_cute`, so the comparison is like for like.

Reproduce (any CUDA GPU with PyTorch; `cuobjdump` from the CUDA toolkit for section 4), about 1 minute:

```bash
python -I bench/sdpa_backend_check.py            # writes results/<gpu>/sdpa_backend_check.md
```

What it shows on the RTX 2000 Ada (`results/nvidia_rtx_2000_ada_generation/sdpa_backend_check.md`, torch
2.14.1+cu130):

1. PyTorch's FP32 matmul TF32 switch is **off** (`allow_tf32 = False`, precision `'highest'`), so the TF32 below is
   SDPA's own choice, not a global setting.
2. The FlashAttention and cuDNN backends **refuse FP32** inputs (they run FP16 only); the memory-efficient and math
   backends accept FP32, and the default picks memory-efficient.
3. torch.profiler: FP32 SDPA launches `fmha_cutlassF_f32_aligned_64x64_rf_sm80` (forward, d = 64),
   `fmha_cutlassF_f32_aligned_64x128_rf_sm80` (forward, d = 128) and `fmha_cutlassB_f32_aligned_64x64_k{64,128}_sm80`
   (backward).
4. SASS (cuobjdump): those kernels contain 192 (forward) and 480 (backward) `HMMA.1688.F32.TF32` instructions, the
   sm_80+ TF32 tensor-core MMA. PyTorch ships them for sm_80/86/90 only; an sm_89 GPU runs the sm_86 code. For
   comparison: our K5_CuTe forward and `bwd_cute` also use `HMMA.1688.F32.TF32`; `fwd_v4`/`bwd_v4` use none (FFMA only).
5. Accuracy against float64 (relative L2, N = 4096, d = 64 / 128): default SDPA 9.1e-7 / 9.5e-7, the same level as
   plain FP32 (cuBLAS FP32 5.7e-7 / 7.9e-7) and our 3xTF32 K5_CuTe (6.1e-7 / 8.2e-7), and far from a single TF32
   product (cuBLAS with TF32 on: 4.4e-4 / 4.3e-4). Tensor cores (4.) with FP32-level error (5.) means 3xTF32.

The source line behind it, PyTorch `aten/src/ATen/native/transformers/cuda/mem_eff_attention/gemm_kernel_utils.h`
(CUTLASS's `OpMultiplyAddFastF32` is its 3xTF32 "fast FP32" operator):

```cpp
// Specialization for tensorcores with f32
template <typename ArchTag>
struct DefaultGemmType<
    ArchTag,
    float,
    typename cutlass::platform::enable_if<
        ArchTag::kMinComputeCapability >= 80>::type> {
  ...
  using OpClass = cutlass::arch::OpClassTensorOp;
  using InstructionShape = cutlass::gemm::GemmShape<16, 8, 8>;
  using Operator = cutlass::arch::OpMultiplyAddFastF32;
};
```

So "faster than PyTorch SDPA in FP32" means faster than PyTorch's 3xTF32 tensor-core kernel at the same accuracy,
and it says nothing about FlashAttention-2, which needs FP16/BF16 inputs.

## FlexAttention and other FP32 options (Dec 7, secb1013-d10)

`bench/industry_compare.py` times our kernels against what an FP32 attention workflow would use in practice, forward
and forward + backward, each with its error against float64 and its peak memory. Results:
`results/nvidia_rtx_2000_ada_generation/industry_compare/SUMMARY.md` (tables) and `roofline.png`.

```bash
python -I bench/industry_compare.py results/<gpu>/industry_compare     # ~5 min; needs Triton (FlexAttention)
python3 bench/summarize_industry.py results/<gpu>/industry_compare
```

FlexAttention (`torch.compile(flex_attention)`, FP32 inputs, default compile mode), N = 16384, d = 64 / 128:

| Case | FlexAttention / ours, forward | FlexAttention / ours, forward + backward | Error ours / Flex (rel. L2) |
|---|---|---|---|
| Dense | 3.7× / 44× slower | 6.7× / 15× slower | 7e-7 to 1e-6 / 2.3e-6 |
| Same 64 × 64 block masks (causal, random 10%, 2-block window) | 3.7–3.9× / 23–26× slower | 4.9–6.8× / 9.5–11.5× slower | ≤ 1.1e-6 / ≤ 3e-6 |

Both kernels skip the masked blocks (FlexAttention's times fall with density too), so the block-sparse rows compare
two block-skipping kernels, unlike SDPA with a boolean mask. Caveats: FlexAttention was compiled in default mode (no
max-autotune), and its FP32 d = 128 path is clearly not tuned on this GPU (835 ms dense forward), so read these as
"FlexAttention in FP32 as shipped". Every (shape, grad mode, mask) is its own compiled graph; the script raises
dynamo's recompile limit (past the default of 8 it silently falls back to an unfused version that materializes the
full N × N scores) and turns that fallback into an error. None occurred in this run.

The same run also has PyTorch SDPA in FP32 (default 3xTF32 kernel; ours 1.69× / 1.19× faster forward, 1.66× / 1.25×
forward + backward), strict FP32 and TF32 cuBLAS attention, casts to BF16 / FP16 with FlashAttention-2 and cuDNN (about
5× faster than ours at 4,000× the error), and the G2 throughput sweep from N = 4K to 64K. The run used the script with
the repo path as an explicit first argument; it now defaults to this repo.

### Block-sparse baseline sweep (FlexAttention on every mask)

`bench/sparse_flex_sweep.py` times FlexAttention FP32 with the same 64 × 64 block masks next to ours (sparse K5_CuTe
forward + bwd_cute backward) on every mask of the report (all blocks, random 50 / 25 / 10 %, causal, sliding window),
N = 4096 / 8192 / 16384, d = 64 / 128, forward and forward + backward, in one paired run on secb1013-d10 (Dec 7,
23:28; error against float64 at N = 4096). Results: `results/nvidia_rtx_2000_ada_generation/sparse_flex/`; the table
is in the report's `SUMMARY.md` ("Block-sparse baseline"). FlexAttention / ours: forward 3.1–4.5× (d = 64) and
21–32× (d = 128); forward + backward 3.2–7.5× (d = 64) and 6.5–12.1× (d = 128); errors at the same level
(ours ≤ 9.6e-7, FlexAttention ≤ 1.5e-6). Same caveat as above: FlexAttention in FP32 as shipped, default compile mode.

```bash
python -I bench/sparse_flex_sweep.py results/<gpu>/sparse_flex      # ~5 min
python3 bench/summarize_report.py results/<gpu>/report              # picks up ../sparse_flex
```

## Default backward (Dec 7, after the runs above)

`attention()` now uses the tensor-core backward `bwd_cute` (B5) by default; `backward="v4"` selects the CUDA-core
`bwd_v4`. The results above were measured before this change, so rows labelled "(attention())" there mean K5_CuTe +
bwd v4; the library's default forward + backward is now the "K5_CuTe fwd + bwd_cute" row (N = 16384: 35.3 / 84.8 ms,
1.67× / 1.25× PyTorch SDPA FP32 at d = 64 / 128). tests/test_flash_attn.py checks every case with both backwards.
