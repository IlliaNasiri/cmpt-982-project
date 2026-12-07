// v4: register-tiled FP32 FlashAttention forward (single head). Build with -DHEAD_DIM=64 or 128.
//
// Why v2: profiling v1 showed the L1/shared-memory pipe ~90% busy while FMA work was only ~1/3 of all
// instructions (v1 issued ~1 shared load or shuffle per FMA). Here every thread owns a small
// TM x 4 tile of S and a TM x (D/8) tile of O, so each 128-bit shared load feeds many FMAs.
//
// Thread layout (128 threads):  tx = tid & 7   -> this thread's keys are  tx + 8*j,  j = 0..3
//                               ty = tid >> 3  -> this thread's rows are  ty*TM + i, i = 0..TM-1
// The 8 threads that share a ty are 8 consecutive lanes, so a row's max is a 3-step shuffle.
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>

#ifndef HEAD_DIM
#define HEAD_DIM 64
#endif

constexpr int D  = HEAD_DIM;
#ifndef BR_ROWS
#define BR_ROWS ((HEAD_DIM <= 64) ? 64 : 32)   // tuning knob: query rows per block (32 or 64)
#endif
#ifndef QPAD
#define QPAD 0                                  // tuning knob: extra floats per Q row (try 4 to avoid bank conflicts)
#endif
constexpr int BR = BR_ROWS;               // query rows per block
constexpr int BK = 32;                    // keys per tile
constexpr int NT = 128;                   // threads per block
constexpr int TM = BR / 16;               // query rows per thread (16 row-groups)
constexpr int NC = D / 32;                // float4 chunks of O columns per thread
constexpr int QS = D + QPAD;             // row stride of the Q tile
constexpr int KS = D + 4;                 // padded row stride of the K tile (conflict-free float4 loads)
constexpr int PS = BR + 4;                // padded row stride of the P tile
constexpr int SMEM_BYTES = (BR * QS + BK * KS + BK * D) * (int)sizeof(float);
static_assert(TM == 2 || TM == 4, "BR_ROWS must be 32 or 64");
constexpr unsigned FULL = 0xffffffffu;
static_assert(BK * PS <= BK * KS, "P tile must fit inside the K tile it reuses");

__global__ void __launch_bounds__(NT) flash_fwd2(const float* __restrict__ Q, const float* __restrict__ K,
                                                 const float* __restrict__ V, float* __restrict__ O, int N) {
    extern __shared__ __align__(16) float smem[];
    float* Qs = smem;              // [BR][D]   query tile, scaled, stays for the whole kernel
    float* Ks = Qs + BR * QS;       // [BK][KS]  key tile
    float* Vs = Ks + BK * KS;      // [BK][D]   value tile
    float* Ps = Ks;                // [BK][PS]  probabilities, transposed; reuses Ks once S is computed

    const int tid = threadIdx.x, tx = tid & 7, ty = tid >> 3;
    const int row0 = blockIdx.x * BR;
    const float scale = rsqrtf((float)D);

    for (int i = tid; i < BR * D / 4; i += NT) {                       // load Q tile (float4)
        int r = i / (D / 4), c = i % (D / 4);
        float4 v = (row0 + r < N) ? reinterpret_cast<const float4*>(Q)[(size_t)(row0 + r) * (D / 4) + c]
                                  : make_float4(0.f, 0.f, 0.f, 0.f);
        v.x *= scale; v.y *= scale; v.z *= scale; v.w *= scale;
        *reinterpret_cast<float4*>(Qs + r * QS + 4 * c) = v;
    }

    float m[TM], l[TM], o[TM][NC * 4];       // running max, running (partial) sum, running output
    #pragma unroll
    for (int i = 0; i < TM; i++) {
        m[i] = -INFINITY; l[i] = 0.f;
        #pragma unroll
        for (int c = 0; c < NC * 4; c++) o[i][c] = 0.f;
    }

    for (int j0 = 0; j0 < N; j0 += BK) {
        for (int i = tid; i < BK * D / 4; i += NT) {                   // load K, V tile (float4)
            int k = i / (D / 4), c = i % (D / 4);
            bool ok = j0 + k < N;
            float4 kv = ok ? reinterpret_cast<const float4*>(K)[(size_t)(j0 + k) * (D / 4) + c] : make_float4(0.f, 0.f, 0.f, 0.f);
            float4 vv = ok ? reinterpret_cast<const float4*>(V)[(size_t)(j0 + k) * (D / 4) + c] : make_float4(0.f, 0.f, 0.f, 0.f);
            reinterpret_cast<float4*>(Ks + k * KS)[c] = kv;
            reinterpret_cast<float4*>(Vs + k * D)[c]  = vv;
        }
        __syncthreads();

        // ---- S = Q K^T : each thread computes a TM x 4 block, 128-bit loads from shared memory ----
        float s[TM][4];
        #pragma unroll
        for (int i = 0; i < TM; i++)
            #pragma unroll
            for (int j = 0; j < 4; j++) s[i][j] = 0.f;
        #pragma unroll 4
        for (int c = 0; c < D / 4; c++) {
            float4 q[TM], kk[4];
            #pragma unroll
            for (int i = 0; i < TM; i++) q[i]  = reinterpret_cast<const float4*>(Qs + (ty * TM + i) * QS)[c];
            #pragma unroll
            for (int j = 0; j < 4; j++)  kk[j] = reinterpret_cast<const float4*>(Ks + (tx + 8 * j) * KS)[c];
            #pragma unroll
            for (int i = 0; i < TM; i++)
                #pragma unroll
                for (int j = 0; j < 4; j++)
                    s[i][j] += q[i].x * kk[j].x + q[i].y * kk[j].y + q[i].z * kk[j].z + q[i].w * kk[j].w;
        }

        // ---- online softmax, per row; the 8 lanes sharing a ty hold one row's 32 scores ----
        float alpha[TM];
        #pragma unroll
        for (int i = 0; i < TM; i++) {
            float mx = -INFINITY;
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                if (j0 + tx + 8 * j >= N) s[i][j] = -INFINITY;     // keys past the end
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
            l[i] = l[i] * alpha[i] + ps;       // per-thread partial; summed across the 8 lanes once, at the end
            m[i] = mn;
            #pragma unroll
            for (int c = 0; c < NC * 4; c++) o[i][c] *= alpha[i];
        }

        __syncthreads();                       // everyone finished reading Ks: safe to overwrite it with P
        #pragma unroll
        for (int j = 0; j < 4; j++)
            #pragma unroll
            for (int i = 0; i < TM; i++) Ps[(tx + 8 * j) * PS + ty * TM + i] = s[i][j];
        __syncthreads();

        // ---- O += P V : each thread updates a TM x (D/8) block ----
        #pragma unroll 8
        for (int k = 0; k < BK; k++) {
            float p[TM];
            if constexpr (TM == 4) {
                float4 t = *reinterpret_cast<const float4*>(Ps + k * PS + ty * TM);
                p[0] = t.x; p[1] = t.y; p[2] = t.z; p[3] = t.w;
            } else {
                float2 t = *reinterpret_cast<const float2*>(Ps + k * PS + ty * TM);
                p[0] = t.x; p[1] = t.y;
            }
            float4 v[NC];
            #pragma unroll
            for (int c = 0; c < NC; c++) v[c] = reinterpret_cast<const float4*>(Vs + k * D)[c * 8 + tx];
            #pragma unroll
            for (int i = 0; i < TM; i++)
                #pragma unroll
                for (int c = 0; c < NC; c++) {
                    o[i][4 * c + 0] += p[i] * v[c].x;
                    o[i][4 * c + 1] += p[i] * v[c].y;
                    o[i][4 * c + 2] += p[i] * v[c].z;
                    o[i][4 * c + 3] += p[i] * v[c].w;
                }
        }
        __syncthreads();                       // before the next tile overwrites Ks / Vs
    }

    #pragma unroll
    for (int i = 0; i < TM; i++) {
        l[i] += __shfl_xor_sync(FULL, l[i], 1);                // finish the row sum across the 8 lanes
        l[i] += __shfl_xor_sync(FULL, l[i], 2);
        l[i] += __shfl_xor_sync(FULL, l[i], 4);
        int row = row0 + ty * TM + i;
        if (row < N) {
            float inv = 1.f / l[i];
            #pragma unroll
            for (int c = 0; c < NC; c++)
                reinterpret_cast<float4*>(O)[(size_t)row * (D / 4) + c * 8 + tx] =
                    make_float4(o[i][4 * c] * inv, o[i][4 * c + 1] * inv, o[i][4 * c + 2] * inv, o[i][4 * c + 3] * inv);
        }
    }
}

torch::Tensor forward(torch::Tensor Q, torch::Tensor K, torch::Tensor V) {
    TORCH_CHECK(Q.is_cuda() && Q.scalar_type() == torch::kFloat32 && Q.is_contiguous(), "Q must be contiguous fp32 CUDA");
    TORCH_CHECK(K.is_contiguous() && V.is_contiguous(), "K, V must be contiguous");
    TORCH_CHECK(Q.dim() == 2 && Q.size(1) == D, "expected shape (N, ", D, ")");
    int N = (int)Q.size(0);
    auto O = torch::empty_like(Q);
    static bool configured = false;                            // >48 KB dynamic smem needs an opt-in (D=128)
    if (!configured) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(flash_fwd2, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES));
        configured = true;
    }
    flash_fwd2<<<(N + BR - 1) / BR, NT, SMEM_BYTES, c10::cuda::getCurrentCUDAStream()>>>(
        Q.data_ptr<float>(), K.data_ptr<float>(), V.data_ptr<float>(), O.data_ptr<float>(), N);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return O;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("forward", &forward); }
