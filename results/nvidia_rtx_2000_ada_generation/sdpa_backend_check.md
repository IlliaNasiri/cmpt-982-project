# PyTorch FP32 SDPA backend check

GPU NVIDIA RTX 2000 Ada Generation (sm_89), torch 2.14.1+cu130, CUDA 13.0

## 1. PyTorch TF32 switches for FP32 matmuls

- `torch.backends.cuda.matmul.allow_tf32` = False
- `torch.get_float32_matmul_precision()` = 'highest'
- `torch.backends.cudnn.allow_tf32` = True (convolutions only)

## 2. SDPA backends that accept the inputs (N = 1024, d = 64, batch 1, one head)

| backend | float32 | float16 |
|---|---|---|
| FLASH_ATTENTION | refused | runs |
| EFFICIENT_ATTENTION | runs | runs |
| CUDNN_ATTENTION | refused | runs |
| MATH | runs | runs |

## 3. CUDA kernels launched by default FP32 SDPA (torch.profiler)

- d = 64, forward: `fmha_cutlassF_f32_aligned_64x64_rf_sm80(PyTorchMemEffAttention::AttentionKernel<float, cutlass::arch::Sm80, tr`
- d = 64, backward: `fmha_cutlassB_f32_aligned_64x64_k64_sm80(PyTorchMemEffAttention::AttentionBackwardKernel<cutlass::arch::Sm80, `
- d = 128, forward: `fmha_cutlassF_f32_aligned_64x128_rf_sm80(PyTorchMemEffAttention::AttentionKernel<float, cutlass::arch::Sm80, t`
- d = 128, backward: `fmha_cutlassB_f32_aligned_64x64_k128_sm80(PyTorchMemEffAttention::AttentionBackwardKernel<cutlass::arch::Sm80,`

## 4. Tensor-core instructions in the SASS (cuobjdump)

libtorch_cuda.so embeds SASS for sm_75, sm_80, sm_86, sm_89, sm_90, sm_100, sm_103, sm_120, sm_121. This GPU runs, in order of preference: sm_89, sm_86, sm_80.

| kernel | SASS arch it runs | HMMA.1688.F32.TF32 | all HMMA | FFMA |
|---|---|---|---|---|
| PyTorch `fmha_cutlassF_f32_aligned_64x64_rf_sm80` | sm_86 | 192 | 192 | 55 |
| PyTorch `fmha_cutlassB_f32_aligned_64x64_k64_sm80` | sm_86 | 480 | 480 | 128 |
| PyTorch `fmha_cutlassF_f32_aligned_64x128_rf_sm80` | sm_86 | 192 | 192 | 47 |
| PyTorch `fmha_cutlassB_f32_aligned_64x64_k128_sm80` | sm_86 | 480 | 480 | 128 |
| ours: K5_CuTe forward (fwd_cute) (16 kernel instantiations, summed) | sm_89 | 5376 | 5376 | 1424 |
| ours: bwd_cute (4 kernel instantiations, summed) | sm_89 | 1920 | 1920 | 48 |
| ours: fwd v4 (4 kernel instantiations, summed) | sm_89 | 0 | 0 | 1808 |
| ours: bwd v4 (4 kernel instantiations, summed) | sm_89 | 0 | 0 | 4016 |

## 5. Accuracy fingerprint (relative L2 error against float64, N = 4096, randn inputs)

| implementation | d = 64 | d = 128 |
|---|---|---|
| SDPA, MATH backend (plain FP32) | 5.7e-07 | 7.9e-07 |
| SDPA, default backend (FP32) | 9.1e-07 | 9.5e-07 |
| explicit softmax(QKᵀ)V, cuBLAS 1xTF32 | 4.4e-04 | 4.3e-04 |
| explicit softmax(QKᵀ)V, cuBLAS FP32 | 5.7e-07 | 7.9e-07 |
| ours: K5_CuTe (3xTF32) | 6.1e-07 | 8.2e-07 |
| ours: fwd v4 (FP32 CUDA cores) | 1.2e-06 | 1.2e-06 |

Reading: 1xTF32 is ~1e-3 to 1e-4; FP32 and 3xTF32 are ~1e-6. Default SDPA sits with FP32/3xTF32, and its
kernel is full of TF32 tensor-core MMAs (section 4), so it is 3xTF32 on tensor cores, not plain FP32 CUDA cores.
