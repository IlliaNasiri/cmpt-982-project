// fwd v1 (historical, benchmark only): first working FP32 FlashAttention forward. Build with -DHEAD_DIM=64 or 128.
// Exposes forward(Q, K, V) -> O. Superseded by fwd_v2.cu, then by the register-tiled library kernel csrc/fwd.cu (v3).
//
// Layout: 4 warps, each owns RPW query rows. S = Q K^T with lane = key (32 keys per tile, one per lane);
// online softmax with full-warp max/sum reductions every tile; O += P V with lane = output column, each p
// broadcast from its lane by a shuffle. Q, K, V tiles live in static shared memory (K padded by 1 float).
// Profile: shared-memory pipe ~90% busy, FMAs only ~1/3 of instructions (about one shared load or shuffle per FMA).
#include "../csrc/common.cuh"

#ifndef HEAD_DIM
#define HEAD_DIM 64
#endif

constexpr int D   = HEAD_DIM;
constexpr int RPW = (D <= 64) ? 8 : 4;   // query rows per warp (fewer for D=128: register + smem pressure)
constexpr int BR  = 4 * RPW;             // query rows per block (4 warps)
constexpr int BK  = 32;                  // keys per tile (= lanes per warp)
constexpr int DPL = D / 32;              // output columns owned by each lane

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
            float mn    = fmaxf(m[r], fa::warp_max(s[r]));
            float p     = __expf(s[r] - mn);
            float alpha = __expf(m[r] - mn);
            l[r] = l[r] * alpha + fa::warp_sum(p);
            #pragma unroll
            for (int c = 0; c < DPL; c++) o[r][c] *= alpha;
            #pragma unroll 8
            for (int k = 0; k < BK; k++) {
                float pk = __shfl_sync(fa::FULL, p, k);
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
    int N = (int)Q.size(0);
    fa::check_mat(Q, "Q", N, D); fa::check_mat(K, "K", N, D); fa::check_mat(V, "V", N, D);
    auto O = torch::empty_like(Q);
    flash_fwd<<<(N + BR - 1) / BR, 128, 0, c10::cuda::getCurrentCUDAStream()>>>(
        Q.data_ptr<float>(), K.data_ptr<float>(), V.data_ptr<float>(), O.data_ptr<float>(), N);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return O;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("forward", &forward); }
