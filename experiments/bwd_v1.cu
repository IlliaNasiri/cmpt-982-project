// Backward v1: the simple baseline. Mirror of forward v1 (a warp owns 8 rows, one lane per column, scalar loads, shuffles).
//
//   dQ kernel : outer loop = query tile (this block's rows), inner loop = key tiles.   lane = key.
//   dK/dV kernel: outer loop = key tile (this block's rows),   inner loop = query tiles. lane = query.
// Per (row, column) pair the math is:
//   p  = exp(scale * q.k - lse_query)         (recomputed from the saved logsumexp)
//   dp = dO_query . v_key
//   ds = p * (dp - D_query)                   with D_query = dO_query . O_query, precomputed by rowdot_kernel
//   dQ += scale * ds * k     dK += scale * ds * q     dV += p * dO
// Benchmark-only historical variant (python binding: backward(Q, K, V, O, lse, dO) -> [dQ, dK, dV]); O and lse come
// from the library forward, Dv = rowdot from csrc/rowdot.cuh. Compile with -DHEAD_DIM=64|128.
#include "../csrc/common.cuh"
#include "../csrc/rowdot.cuh"

#ifndef HEAD_DIM
#define HEAD_DIM 64
#endif
constexpr int D = HEAD_DIM;
using fa::NT; using fa::FULL;

constexpr int RPW = (D <= 64) ? 8 : 4;       // rows a warp owns
constexpr int BR  = 4 * RPW;                 // rows owned per block
constexpr int BT  = 32;                      // tile length along the other axis (= one element per lane)
constexpr int DPL = D / 32;                  // output columns per lane
constexpr int PD  = D + 1;                   // padded row length for tiles that lanes index by row
constexpr int SM_BYTES = (2 * BR * D + 2 * BT * PD) * (int)sizeof(float);

__global__ void __launch_bounds__(NT) bwd1_dq(const float* __restrict__ Q, const float* __restrict__ K,
                                              const float* __restrict__ V, const float* __restrict__ dO,
                                              const float* __restrict__ lse, const float* __restrict__ Dv,
                                              float* __restrict__ dQ, int N) {
    extern __shared__ __align__(16) float smem[];
    float* Qs  = smem;                // [BR][D]   my query rows
    float* dOs = Qs + BR * D;         // [BR][D]
    float* Ks  = dOs + BR * D;        // [BT][PD]  streamed key tile
    float* Vs  = Ks + BT * PD;        // [BT][PD]
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int row0 = blockIdx.x * BR;
    const float scale = rsqrtf((float)D);

    for (int i = tid; i < BR * D; i += NT) {
        int r = i / D, d = i % D;
        bool ok = row0 + r < N;
        Qs[i]  = ok ? Q[(size_t)(row0 + r) * D + d]  : 0.f;
        dOs[i] = ok ? dO[(size_t)(row0 + r) * D + d] : 0.f;
    }
    float lr[RPW], dr[RPW], dq[RPW][DPL];
    #pragma unroll
    for (int r = 0; r < RPW; r++) {
        int row = row0 + warp * RPW + r;
        lr[r] = row < N ? lse[row] : 0.f;
        dr[r] = row < N ? Dv[row] : 0.f;
        #pragma unroll
        for (int c = 0; c < DPL; c++) dq[r][c] = 0.f;
    }
    for (int j0 = 0; j0 < N; j0 += BT) {
        for (int i = tid; i < BT * D; i += NT) {
            int k = i / D, d = i % D;
            bool ok = j0 + k < N;
            Ks[k * PD + d] = ok ? K[(size_t)(j0 + k) * D + d] : 0.f;
            Vs[k * PD + d] = ok ? V[(size_t)(j0 + k) * D + d] : 0.f;
        }
        __syncthreads();

        float ds[RPW];                                        // lane = key: this lane's ds for each of my rows
        #pragma unroll
        for (int r = 0; r < RPW; r++) {
            const float* q = Qs + (warp * RPW + r) * D;
            const float* o = dOs + (warp * RPW + r) * D;
            float s = 0.f, dp = 0.f;
            for (int d = 0; d < D; d++) { s += q[d] * Ks[lane * PD + d]; dp += o[d] * Vs[lane * PD + d]; }
            float p = (j0 + lane < N) ? __expf(s * scale - lr[r]) : 0.f;
            ds[r] = p * (dp - dr[r]);
        }
        #pragma unroll
        for (int r = 0; r < RPW; r++)
            for (int k = 0; k < BT; k++) {
                float dsk = __shfl_sync(FULL, ds[r], k);      // broadcast key k's ds to every lane
                #pragma unroll
                for (int c = 0; c < DPL; c++) dq[r][c] += dsk * Ks[k * PD + lane + 32 * c];
            }
        __syncthreads();
    }
    #pragma unroll
    for (int r = 0; r < RPW; r++) {
        int row = row0 + warp * RPW + r;
        if (row < N)
            #pragma unroll
            for (int c = 0; c < DPL; c++) dQ[(size_t)row * D + lane + 32 * c] = scale * dq[r][c];
    }
}

__global__ void __launch_bounds__(NT) bwd1_dkdv(const float* __restrict__ Q, const float* __restrict__ K,
                                                const float* __restrict__ V, const float* __restrict__ dO,
                                                const float* __restrict__ lse, const float* __restrict__ Dv,
                                                float* __restrict__ dK, float* __restrict__ dV, int N) {
    extern __shared__ __align__(16) float smem[];
    float* Kown = smem;               // [BR][D]   my key rows
    float* Vown = Kown + BR * D;      // [BR][D]
    float* Qs   = Vown + BR * D;      // [BT][PD]  streamed query tile
    float* dOs  = Qs + BT * PD;       // [BT][PD]
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int key0 = blockIdx.x * BR;
    const float scale = rsqrtf((float)D);

    for (int i = tid; i < BR * D; i += NT) {
        int r = i / D, d = i % D;
        bool ok = key0 + r < N;
        Kown[i] = ok ? K[(size_t)(key0 + r) * D + d] : 0.f;
        Vown[i] = ok ? V[(size_t)(key0 + r) * D + d] : 0.f;
    }
    float dk[RPW][DPL], dv[RPW][DPL];
    #pragma unroll
    for (int r = 0; r < RPW; r++)
        #pragma unroll
        for (int c = 0; c < DPL; c++) { dk[r][c] = 0.f; dv[r][c] = 0.f; }

    for (int i0 = 0; i0 < N; i0 += BT) {
        for (int i = tid; i < BT * D; i += NT) {
            int k = i / D, d = i % D;
            bool ok = i0 + k < N;
            Qs[k * PD + d]  = ok ? Q[(size_t)(i0 + k) * D + d]  : 0.f;
            dOs[k * PD + d] = ok ? dO[(size_t)(i0 + k) * D + d] : 0.f;
        }
        const int qi = i0 + lane;                             // lane = query
        const bool qok = qi < N;
        const float Lq = qok ? lse[qi] : 0.f, Dq = qok ? Dv[qi] : 0.f;
        __syncthreads();

        float p[RPW], ds[RPW];                                // this lane's p and ds for each of my keys
        #pragma unroll
        for (int r = 0; r < RPW; r++) {
            const float* kr = Kown + (warp * RPW + r) * D;
            const float* vr = Vown + (warp * RPW + r) * D;
            float s = 0.f, dp = 0.f;
            for (int d = 0; d < D; d++) { s += kr[d] * Qs[lane * PD + d]; dp += vr[d] * dOs[lane * PD + d]; }
            p[r]  = qok ? __expf(s * scale - Lq) : 0.f;
            ds[r] = p[r] * (dp - Dq);
        }
        #pragma unroll
        for (int r = 0; r < RPW; r++)
            for (int k = 0; k < BT; k++) {
                float pk  = __shfl_sync(FULL, p[r], k);       // query k's p and ds, broadcast to every lane
                float dsk = __shfl_sync(FULL, ds[r], k);
                #pragma unroll
                for (int c = 0; c < DPL; c++) {
                    dv[r][c] += pk  * dOs[k * PD + lane + 32 * c];
                    dk[r][c] += dsk * Qs[k * PD + lane + 32 * c];
                }
            }
        __syncthreads();
    }
    #pragma unroll
    for (int r = 0; r < RPW; r++) {
        int key = key0 + warp * RPW + r;
        if (key < N)
            #pragma unroll
            for (int c = 0; c < DPL; c++) {
                dV[(size_t)key * D + lane + 32 * c] = dv[r][c];
                dK[(size_t)key * D + lane + 32 * c] = scale * dk[r][c];
            }
    }
}

static std::vector<torch::Tensor> run_backward(torch::Tensor Q, torch::Tensor K, torch::Tensor V,
                                               torch::Tensor O, torch::Tensor lse, torch::Tensor dO) {
    int N = (int)Q.size(0);
    for (auto* t : {&Q, &K, &V, &O, &dO}) fa::check_mat(*t, "Q/K/V/O/dO", N, D);
    auto Dv = fa::rowdot<D>(dO, O);
    auto dQ = torch::empty_like(Q), dK = torch::empty_like(Q), dV = torch::empty_like(Q);
    int grid = (N + BR - 1) / BR;
    auto stream = c10::cuda::getCurrentCUDAStream();
    FA_ALLOW_SMEM(bwd1_dkdv, SM_BYTES);
    bwd1_dkdv<<<grid, NT, SM_BYTES, stream>>>(Q.data_ptr<float>(), K.data_ptr<float>(), V.data_ptr<float>(), dO.data_ptr<float>(),
                                              lse.data_ptr<float>(), Dv.data_ptr<float>(), dK.data_ptr<float>(), dV.data_ptr<float>(), N);
    FA_ALLOW_SMEM(bwd1_dq, SM_BYTES);
    bwd1_dq<<<grid, NT, SM_BYTES, stream>>>(Q.data_ptr<float>(), K.data_ptr<float>(), V.data_ptr<float>(), dO.data_ptr<float>(),
                                            lse.data_ptr<float>(), Dv.data_ptr<float>(), dQ.data_ptr<float>(), N);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dQ, dK, dV};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("backward", &run_backward); }
