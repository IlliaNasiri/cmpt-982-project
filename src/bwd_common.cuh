// Shared pieces of every backward variant (single head, FP32, scale = 1/sqrt(d)).
//   1. fwd_lse_kernel : the register-tiled forward kernel (same as flash_ext3.cu) that ALSO saves lse[i] = m_i + log(l_i)
//   2. rowdot_kernel  : D[i] = dot(dO[i], O[i])     (the "small o" trick: replaces dot(P_i, dP_i))
//   3. host helpers   : run_forward(), run_rowdot()
#pragma once
#ifndef EMU
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#endif

#ifndef HEAD_DIM
#define HEAD_DIM 64
#endif
#ifdef EMU
#define DYN_SMEM float* smem = emu_smem
#else
#define DYN_SMEM extern __shared__ __align__(16) float smem[]
#endif

constexpr int D  = HEAD_DIM;
constexpr int NT = 128;                                   // threads per block, everywhere
constexpr unsigned FULL = 0xffffffffu;

__device__ float warp_sum(float x) { for (int o = 16; o; o >>= 1) x += __shfl_xor_sync(FULL, x, o); return x; }
__device__ float dot4(float4 a, float4 b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }

// ------------------------------------------------------------------------------------------------
// 1. Forward with logsumexp.  Thread (ty, tx): rows ty*F_TM + i, keys tx + 8*j.  See flash_ext3.cu for the full story.
// ------------------------------------------------------------------------------------------------
constexpr int F_BR = (D <= 64) ? 64 : 32;                 // query rows per block
constexpr int F_BK = 32;                                  // keys per tile
constexpr int F_TM = F_BR / 16;
constexpr int F_NC = D / 32;
constexpr int F_KS = D + 4;
constexpr int F_PS = F_BR + 4;
constexpr int F_SMEM = (F_BR * D + F_BK * F_KS + F_BK * D) * (int)sizeof(float);

__global__ void __launch_bounds__(NT) fwd_lse_kernel(const float* __restrict__ Q, const float* __restrict__ K,
                                                     const float* __restrict__ V, float* __restrict__ O,
                                                     float* __restrict__ LSE, int N) {
    DYN_SMEM;
    float* Qs = smem;                  // [F_BR][D]   scaled query tile
    float* Ks = Qs + F_BR * D;         // [F_BK][F_KS]
    float* Vs = Ks + F_BK * F_KS;      // [F_BK][D]
    float* Ps = Ks;                    // [F_BK][F_PS] reuses Ks once S is computed

    const int tid = threadIdx.x, tx = tid & 7, ty = tid >> 3;
    const int row0 = blockIdx.x * F_BR;
    const float scale = rsqrtf((float)D);

    for (int i = tid; i < F_BR * D / 4; i += NT) {
        int r = i / (D / 4), c = i % (D / 4);
        float4 v = (row0 + r < N) ? reinterpret_cast<const float4*>(Q)[(size_t)(row0 + r) * (D / 4) + c]
                                  : make_float4(0.f, 0.f, 0.f, 0.f);
        v.x *= scale; v.y *= scale; v.z *= scale; v.w *= scale;
        *reinterpret_cast<float4*>(Qs + r * D + 4 * c) = v;
    }
    float m[F_TM], l[F_TM], o[F_TM][F_NC * 4];
    #pragma unroll
    for (int i = 0; i < F_TM; i++) {
        m[i] = -INFINITY; l[i] = 0.f;
        #pragma unroll
        for (int c = 0; c < F_NC * 4; c++) o[i][c] = 0.f;
    }
    for (int j0 = 0; j0 < N; j0 += F_BK) {
        for (int i = tid; i < F_BK * D / 4; i += NT) {
            int k = i / (D / 4), c = i % (D / 4);
            bool ok = j0 + k < N;
            float4 kv = ok ? reinterpret_cast<const float4*>(K)[(size_t)(j0 + k) * (D / 4) + c] : make_float4(0.f, 0.f, 0.f, 0.f);
            float4 vv = ok ? reinterpret_cast<const float4*>(V)[(size_t)(j0 + k) * (D / 4) + c] : make_float4(0.f, 0.f, 0.f, 0.f);
            reinterpret_cast<float4*>(Ks + k * F_KS)[c] = kv;
            reinterpret_cast<float4*>(Vs + k * D)[c]    = vv;
        }
        __syncthreads();
        float s[F_TM][4];
        #pragma unroll
        for (int i = 0; i < F_TM; i++)
            #pragma unroll
            for (int j = 0; j < 4; j++) s[i][j] = 0.f;
        #pragma unroll 4
        for (int c = 0; c < D / 4; c++) {
            float4 q[F_TM], kk[4];
            #pragma unroll
            for (int i = 0; i < F_TM; i++) q[i]  = reinterpret_cast<const float4*>(Qs + (ty * F_TM + i) * D)[c];
            #pragma unroll
            for (int j = 0; j < 4; j++)    kk[j] = reinterpret_cast<const float4*>(Ks + (tx + 8 * j) * F_KS)[c];
            #pragma unroll
            for (int i = 0; i < F_TM; i++)
                #pragma unroll
                for (int j = 0; j < 4; j++) s[i][j] += dot4(q[i], kk[j]);
        }
        float alpha[F_TM];
        #pragma unroll
        for (int i = 0; i < F_TM; i++) {
            float mx = -INFINITY;
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                if (j0 + tx + 8 * j >= N) s[i][j] = -INFINITY;
                mx = fmaxf(mx, s[i][j]);
            }
            mx = fmaxf(mx, __shfl_xor_sync(FULL, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(FULL, mx, 2));
            mx = fmaxf(mx, __shfl_xor_sync(FULL, mx, 4));
            float mn = fmaxf(m[i], mx);
            alpha[i] = __expf(m[i] - mn);
            float ps = 0.f;
            #pragma unroll
            for (int j = 0; j < 4; j++) { s[i][j] = __expf(s[i][j] - mn); ps += s[i][j]; }
            l[i] = l[i] * alpha[i] + ps;
            m[i] = mn;
            #pragma unroll
            for (int c = 0; c < F_NC * 4; c++) o[i][c] *= alpha[i];
        }
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < 4; j++)
            #pragma unroll
            for (int i = 0; i < F_TM; i++) Ps[(tx + 8 * j) * F_PS + ty * F_TM + i] = s[i][j];
        __syncthreads();
        #pragma unroll 8
        for (int k = 0; k < F_BK; k++) {
            float p[F_TM];
            if constexpr (F_TM == 4) {
                float4 t = *reinterpret_cast<const float4*>(Ps + k * F_PS + ty * F_TM);
                p[0] = t.x; p[1] = t.y; p[2] = t.z; p[3] = t.w;
            } else {
                float2 t = *reinterpret_cast<const float2*>(Ps + k * F_PS + ty * F_TM);
                p[0] = t.x; p[1] = t.y;
            }
            float4 v[F_NC];
            #pragma unroll
            for (int c = 0; c < F_NC; c++) v[c] = reinterpret_cast<const float4*>(Vs + k * D)[c * 8 + tx];
            #pragma unroll
            for (int i = 0; i < F_TM; i++)
                #pragma unroll
                for (int c = 0; c < F_NC; c++) {
                    o[i][4 * c + 0] += p[i] * v[c].x;
                    o[i][4 * c + 1] += p[i] * v[c].y;
                    o[i][4 * c + 2] += p[i] * v[c].z;
                    o[i][4 * c + 3] += p[i] * v[c].w;
                }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < F_TM; i++) {
        l[i] += __shfl_xor_sync(FULL, l[i], 1);
        l[i] += __shfl_xor_sync(FULL, l[i], 2);
        l[i] += __shfl_xor_sync(FULL, l[i], 4);
        int row = row0 + ty * F_TM + i;
        if (row < N) {
            float inv = 1.f / l[i];
            #pragma unroll
            for (int c = 0; c < F_NC; c++)
                reinterpret_cast<float4*>(O)[(size_t)row * (D / 4) + c * 8 + tx] =
                    make_float4(o[i][4 * c] * inv, o[i][4 * c + 1] * inv, o[i][4 * c + 2] * inv, o[i][4 * c + 3] * inv);
            if (tx == 0) LSE[row] = m[i] + logf(l[i]);        // NEW: logsumexp of the scaled scores, saved for backward
        }
    }
}

// ------------------------------------------------------------------------------------------------
// 2. D[i] = dot(dO[i], O[i]).  One warp per row, 4 rows per block.
// ------------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(NT) rowdot_kernel(const float* __restrict__ dO, const float* __restrict__ O,
                                                    float* __restrict__ Dv, int N) {
    const int lane = threadIdx.x & 31, row = blockIdx.x * 4 + (threadIdx.x >> 5);
    float acc = 0.f;
    if (row < N)
        for (int d = lane; d < D; d += 32) acc += dO[(size_t)row * D + d] * O[(size_t)row * D + d];
    acc = warp_sum(acc);
    if (row < N && lane == 0) Dv[row] = acc;
}

// ------------------------------------------------------------------------------------------------
// 3. Host helpers (not compiled in the CPU emulator)
// ------------------------------------------------------------------------------------------------
#ifndef EMU
#define SET_SMEM(kernel, bytes) \
    do { if ((bytes) > 48 * 1024) C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (bytes))); } while (0)

static void check_inputs(const torch::Tensor& t, const char* name) {
    TORCH_CHECK(t.is_cuda() && t.scalar_type() == torch::kFloat32 && t.is_contiguous(), name, " must be contiguous fp32 CUDA");
    TORCH_CHECK(t.dim() == 2 && t.size(1) == D, name, ": expected shape (N, ", D, ")");
}

// returns {O, lse}
static std::vector<torch::Tensor> run_forward(torch::Tensor Q, torch::Tensor K, torch::Tensor V) {
    check_inputs(Q, "Q"); check_inputs(K, "K"); check_inputs(V, "V");
    int N = (int)Q.size(0);
    auto O = torch::empty_like(Q);
    auto lse = torch::empty({N}, Q.options());
    SET_SMEM(fwd_lse_kernel, F_SMEM);
    fwd_lse_kernel<<<(N + F_BR - 1) / F_BR, NT, F_SMEM, c10::cuda::getCurrentCUDAStream()>>>(
        Q.data_ptr<float>(), K.data_ptr<float>(), V.data_ptr<float>(), O.data_ptr<float>(), lse.data_ptr<float>(), N);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {O, lse};
}

static torch::Tensor run_rowdot(torch::Tensor dO, torch::Tensor O) {
    int N = (int)O.size(0);
    auto Dv = torch::empty({N}, O.options());
    rowdot_kernel<<<(N + 3) / 4, NT, 0, c10::cuda::getCurrentCUDAStream()>>>(
        dO.data_ptr<float>(), O.data_ptr<float>(), Dv.data_ptr<float>(), N);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return Dv;
}
#endif
