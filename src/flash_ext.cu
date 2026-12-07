// Single-head FP32 FlashAttention forward. Build with -DHEAD_DIM=64 or 128.
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>

#ifndef HEAD_DIM
#define HEAD_DIM 64
#endif

constexpr int D   = HEAD_DIM;
constexpr int RPW = (D <= 64) ? 8 : 4;   // query rows per warp (fewer for D=128: register + smem pressure)
constexpr int BR  = 4 * RPW;             // query rows per block (4 warps)
constexpr int BK  = 32;                  // keys per tile (= lanes per warp)
constexpr int DPL = D / 32;              // output columns owned by each lane
constexpr unsigned FULL = 0xffffffffu;

__device__ float warp_max(float x) { for (int o = 16; o; o >>= 1) x = fmaxf(x, __shfl_xor_sync(FULL, x, o)); return x; }
__device__ float warp_sum(float x) { for (int o = 16; o; o >>= 1) x += __shfl_xor_sync(FULL, x, o); return x; }

__global__ void flash_fwd(const float* __restrict__ Q, const float* __restrict__ K,
                          const float* __restrict__ V, float* __restrict__ O, int N) {
    __shared__ float Qs[BR][D], Ks[BK][D + 1], Vs[BK][D];   // +1 pad: no bank conflicts on Ks
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;   // 128 threads
    const int row0 = blockIdx.x * BR;
    const float scale = rsqrtf((float)D);

    for (int i = tid; i < BR * D; i += 128) {
        int r = i / D, d = i % D;
        Qs[r][d] = (row0 + r < N) ? Q[(size_t)(row0 + r) * D + d] * scale : 0.f;
    }
    float m[RPW], l[RPW], o[RPW][DPL];
    #pragma unroll
    for (int r = 0; r < RPW; r++) {
        m[r] = -INFINITY; l[r] = 0.f;
        #pragma unroll
        for (int c = 0; c < DPL; c++) o[r][c] = 0.f;
    }

    for (int j0 = 0; j0 < N; j0 += BK) {
        for (int i = tid; i < BK * D; i += 128) {
            int k = i / D, d = i % D;
            bool ok = j0 + k < N;
            Ks[k][d] = ok ? K[(size_t)(j0 + k) * D + d] : 0.f;
            Vs[k][d] = ok ? V[(size_t)(j0 + k) * D + d] : 0.f;
        }
        __syncthreads();

        float s[RPW];
        #pragma unroll
        for (int r = 0; r < RPW; r++) s[r] = 0.f;
        #pragma unroll 8
        for (int d = 0; d < D; d++) {
            float kv = Ks[lane][d];
            #pragma unroll
            for (int r = 0; r < RPW; r++) s[r] += Qs[warp * RPW + r][d] * kv;
        }
        #pragma unroll
        for (int r = 0; r < RPW; r++) {
            if (j0 + lane >= N) s[r] = -INFINITY;
            float mn    = fmaxf(m[r], warp_max(s[r]));
            float p     = __expf(s[r] - mn);
            float alpha = __expf(m[r] - mn);
            l[r] = l[r] * alpha + warp_sum(p);
            #pragma unroll
            for (int c = 0; c < DPL; c++) o[r][c] *= alpha;
            #pragma unroll 8
            for (int k = 0; k < BK; k++) {
                float pk = __shfl_sync(FULL, p, k);
                #pragma unroll
                for (int c = 0; c < DPL; c++) o[r][c] += pk * Vs[k][lane + 32 * c];
            }
            m[r] = mn;
        }
        __syncthreads();
    }
    #pragma unroll
    for (int r = 0; r < RPW; r++) {
        int row = row0 + warp * RPW + r;
        if (row < N)
            #pragma unroll
            for (int c = 0; c < DPL; c++) O[(size_t)row * D + lane + 32 * c] = o[r][c] / l[r];
    }
}

torch::Tensor forward(torch::Tensor Q, torch::Tensor K, torch::Tensor V) {
    TORCH_CHECK(Q.is_cuda() && Q.scalar_type() == torch::kFloat32 && Q.is_contiguous(), "Q must be contiguous fp32 CUDA");
    TORCH_CHECK(K.is_contiguous() && V.is_contiguous(), "K, V must be contiguous");
    TORCH_CHECK(Q.dim() == 2 && Q.size(1) == D, "expected shape (N, ", D, ")");
    int N = (int)Q.size(0);
    auto O = torch::empty_like(Q);
    flash_fwd<<<(N + BR - 1) / BR, 128, 0, c10::cuda::getCurrentCUDAStream()>>>(
        Q.data_ptr<float>(), K.data_ptr<float>(), V.data_ptr<float>(), O.data_ptr<float>(), N);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return O;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("forward", &forward); }
