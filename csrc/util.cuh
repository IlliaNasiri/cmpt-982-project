// Helpers for the tensor-core forward (fwd_cute.cu), its ablation builds (fwd_k4_ablate.cu) and the naive baseline
// (naive.cu), copied unchanged from the course repo's common.cuh and r3x forward (fwd_e9_r3x.cuh): input checks,
// CUDA_CHECK, cdiv, the current stream, the block-sparse key-tile walk (KeyTiles / key_tiles) and split-KV
// (r3x_pick_splits, r3x_combine_kernel).
#pragma once

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <algorithm>

#define CUDA_CHECK(call)                                                         \
    do {                                                                         \
        cudaError_t err = (call);                                                \
        TORCH_CHECK(err == cudaSuccess, "CUDA error: ", cudaGetErrorString(err)); \
    } while (0)

// block-mask granularity: 64 queries x 64 keys (same as fa::MASK_BLOCK in common.cuh)
constexpr int MASK_BLOCK = 64;

#define CHECK_INPUT(x)                                                           \
    TORCH_CHECK((x).is_cuda() && (x).is_contiguous() &&                          \
                (x).scalar_type() == torch::kFloat32,                            \
                #x " must be a contiguous float32 CUDA tensor")

inline void check_qkv(const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v)
{
    CHECK_INPUT(q);
    CHECK_INPUT(k);
    CHECK_INPUT(v);
    TORCH_CHECK(q.dim() == 2, "q must be [N, d]");
    TORCH_CHECK(q.sizes() == k.sizes() && q.sizes() == v.sizes(), "q, k, v must have the same shape");
    int d = q.size(1);
    TORCH_CHECK(d == 64 || d == 128, "d must be 64 or 128, got ", d);
}

inline int cdiv(int a, int b) { return (a + b - 1) / b; }

// launch on PyTorch's current stream, so kernels are ordered after the work that made their inputs
inline cudaStream_t cur_stream() { return at::cuda::getCurrentCUDAStream(); }

// 2^x with the hardware approximation (the softmax folds log2(e) and the scale into x)
__device__ __forceinline__ float ex2(float x)
{
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

// key tiles a block visits: all of them (dense) or the tiles of its kept mask blocks (SPARSE);
// with split-KV, the blockIdx.y-th slice of those
template <bool SPARSE, int Bc>
struct KeyTiles
{
    int beg, end;
    const int* blocks;  // kept key blocks of this mask row (SPARSE)
    __device__ __forceinline__ int tile(int i) const
    {
        constexpr int PER = MASK_BLOCK / Bc;
        return SPARSE ? blocks[i / PER] * PER + i % PER : i;
    }
};

template <bool SPLIT, bool SPARSE, int Bc>
__device__ __forceinline__ KeyTiles<SPARSE, Bc> key_tiles(int N, int qblk, const int* q_ptr, const int* kv_idx)
{
    KeyTiles<SPARSE, Bc> kt{0, (N + Bc - 1) / Bc, nullptr};
    if (SPARSE)
    {
        constexpr int PER = MASK_BLOCK / Bc;
        int b0 = q_ptr[qblk];  // a block is exactly one 64-row mask row
        int nb = q_ptr[qblk + 1] - b0;
        kt.blocks = kv_idx + b0;
        kt.end = nb * PER;
        // the last mask block can be partial; its tiles past N would have no valid key (m stays
        // -inf), so drop them. kv_idx is ascending, so that block is the last one listed.
        int last = (N - 1) / MASK_BLOCK;
        if (nb > 0 && kt.blocks[nb - 1] == last)
            kt.end -= PER - (N - last * MASK_BLOCK + Bc - 1) / Bc;
    }
    if (SPLIT)
    {
        int per = (kt.end + gridDim.y - 1) / gridDim.y;
        kt.beg = min(kt.end, (int)blockIdx.y * per);
        kt.end = min(kt.end, kt.beg + per);
    }
    return kt;
}


// one thread per float4 of O: merge the S partials of its row; empty splits (m = -inf) get weight 0
template <int D>
__global__ void r3x_combine_kernel(const float* W, float* O, float* L, int N, int S)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N * D / 4)
        return;
    int r = i / (D / 4);
    int c = (i % (D / 4)) * 4;
    const float* Mp = W + (size_t)S * N * D;
    const float* Lp = Mp + (size_t)S * N;
    float M = -INFINITY;
    for (int s = 0; s < S; ++s)
        M = fmaxf(M, Mp[s * N + r]);
    float l = 0.0f;
    float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int s = 0; s < S; ++s)
    {
        float m = Mp[s * N + r];
        float a = m == -INFINITY ? 0.0f : exp2f(m - M);
        l += a * Lp[s * N + r];
        float4 x = *reinterpret_cast<const float4*>(&W[((size_t)s * N + r) * D + c]);
        o.x += a * x.x;
        o.y += a * x.y;
        o.z += a * x.z;
        o.w += a * x.w;
    }
    float il = l > 0.0f ? 1.0f / l : 0.0f;
    *reinterpret_cast<float4*>(&O[(size_t)r * D + c]) = make_float4(o.x * il, o.y * il, o.z * il, o.w * il);
    if (c == 0)
        L[r] = (M + log2f(l)) * 0.6931471805599453f;
}

// number of key splits: none when there are at least two waves of query blocks, else the split count
// that minimizes waves x tiles per split (with a 3% cost per extra split)
inline int r3x_pick_splits(int qb, int nt, int resident)
{
    if (qb >= 2 * resident)
        return 1;
    int best = 1;
    float bc = 1e30f;
    for (int s = 1; s <= std::min(nt, 64); ++s)
    {
        float c = cdiv(qb * s, resident) * cdiv(nt, s) * (1.0f + 0.03f * (s - 1));
        if (c < bc)
        {
            bc = c;
            best = s;
        }
    }
    return best;
}
