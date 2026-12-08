// Pieces shared by every kernel: launch constants, warp reductions, input checks.
#pragma once
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>

using OptT = c10::optional<at::Tensor>;

namespace fa {

constexpr int NT = 128;                  // threads per block, every kernel
constexpr unsigned FULL = 0xffffffffu;   // full-warp shuffle mask
constexpr int MASK_BLOCK = 64;           // block-sparse mask granularity: 64 queries x 64 keys

__device__ __forceinline__ float warp_sum(float x) {
    for (int o = 16; o; o >>= 1) x += __shfl_xor_sync(FULL, x, o);
    return x;
}
__device__ __forceinline__ float warp_max(float x) {
    for (int o = 16; o; o >>= 1) x = fmaxf(x, __shfl_xor_sync(FULL, x, o));
    return x;
}
__device__ __forceinline__ float dot4(float4 a, float4 b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }

inline void check_mat(const at::Tensor& t, const char* name, int64_t N, int64_t D) {
    TORCH_CHECK(t.is_cuda() && t.scalar_type() == at::kFloat && t.is_contiguous(), name, " must be a contiguous fp32 CUDA tensor");
    TORCH_CHECK(t.dim() == 2 && t.size(0) == N && t.size(1) == D, name, ": expected shape (", N, ", ", D, ")");
}

// A block list in CSR form: ptr[b]..ptr[b+1] index into idx, which holds the kept blocks of row b (ascending).
inline void check_block_list(const at::Tensor& ptr, const at::Tensor& idx, int64_t nblocks) {
    TORCH_CHECK(ptr.is_cuda() && ptr.scalar_type() == at::kInt && ptr.is_contiguous() && ptr.dim() == 1 && ptr.size(0) == nblocks + 1,
                "block ptr must be a contiguous int32 CUDA tensor of length ", nblocks + 1);
    TORCH_CHECK(idx.is_cuda() && idx.scalar_type() == at::kInt && idx.is_contiguous() && idx.dim() == 1,
                "block idx must be a contiguous int32 CUDA tensor");
}

}  // namespace fa

// Kernels using more than 48 KB of dynamic shared memory must opt in once (per kernel, per template instance).
#define FA_ALLOW_SMEM(kernel, bytes)                                                                              \
    do {                                                                                                          \
        static bool done_ = false;                                                                                \
        if (!done_ && (bytes) > 48 * 1024)                                                                        \
            C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (bytes)));  \
        done_ = true;                                                                                             \
    } while (0)
