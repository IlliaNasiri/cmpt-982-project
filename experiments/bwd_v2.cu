// Backward v2 = v1 + two small changes (same two that helped forward v1 -> v2):
//   (1) float4 loads from shared memory for the q.k and dO.v dot products (key tile row stride D+4, conflict-free)
//   (2) the per-key values ds (and p) are written to a small shared array and read back,
//       instead of one warp shuffle per (row, key)
// Everything else (who owns what, loops, math) is identical to bwd_v1.cu.
// Benchmark-only historical variant (python binding: backward(Q, K, V, O, lse, dO) -> [dQ, dK, dV]); O and lse come
// from the library forward, Dv = rowdot from csrc/rowdot.cuh. Compile with -DHEAD_DIM=64|128.
#include "../csrc/common.cuh"
#include "../csrc/rowdot.cuh"

#ifndef HEAD_DIM
#define HEAD_DIM 64
#endif
constexpr int D = HEAD_DIM;
using fa::NT; using fa::dot4;

constexpr int RPW = (D <= 64) ? 8 : 4;       // rows a warp owns
constexpr int BR  = 4 * RPW;
constexpr int BT  = 32;
constexpr int DPL = D / 32;
constexpr int KS  = D + 4;                   // padded row stride of streamed tiles
constexpr int SM_DQ   = (2 * BR * D + 2 * BT * KS + BR * 32) * (int)sizeof(float);
constexpr int SM_DKDV = (2 * BR * D + 2 * BT * KS + 2 * BR * 32) * (int)sizeof(float);

__global__ void __launch_bounds__(NT) bwd2_dq(const float* __restrict__ Q, const float* __restrict__ K,
                                              const float* __restrict__ V, const float* __restrict__ dO,
                                              const float* __restrict__ lse, const float* __restrict__ Dv,
                                              float* __restrict__ dQ, int N) {
    extern __shared__ __align__(16) float smem[];
    float* Qs  = smem;                // [BR][D]
    float* dOs = Qs + BR * D;         // [BR][D]
    float* Ks  = dOs + BR * D;        // [BT][KS]
    float* Vs  = Ks + BT * KS;        // [BT][KS]
    float* DSs = Vs + BT * KS;        // [BR][32]  ds of my rows x this tile's 32 keys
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
        for (int i = tid; i < BT * D / 4; i += NT) {
            int k = i / (D / 4), c = i % (D / 4);
            bool ok = j0 + k < N;
            float4 kv = ok ? reinterpret_cast<const float4*>(K)[(size_t)(j0 + k) * (D / 4) + c] : make_float4(0.f, 0.f, 0.f, 0.f);
            float4 vv = ok ? reinterpret_cast<const float4*>(V)[(size_t)(j0 + k) * (D / 4) + c] : make_float4(0.f, 0.f, 0.f, 0.f);
            reinterpret_cast<float4*>(Ks + k * KS)[c] = kv;
            reinterpret_cast<float4*>(Vs + k * KS)[c] = vv;
        }
        __syncthreads();

        #pragma unroll
        for (int r = 0; r < RPW; r++) {                       // lane = key
            const float4* q = reinterpret_cast<const float4*>(Qs + (warp * RPW + r) * D);
            const float4* o = reinterpret_cast<const float4*>(dOs + (warp * RPW + r) * D);
            const float4* k = reinterpret_cast<const float4*>(Ks + lane * KS);
            const float4* v = reinterpret_cast<const float4*>(Vs + lane * KS);
            float s = 0.f, dp = 0.f;
            for (int c = 0; c < D / 4; c++) { s += dot4(q[c], k[c]); dp += dot4(o[c], v[c]); }
            float p = (j0 + lane < N) ? __expf(s * scale - lr[r]) : 0.f;
            DSs[(warp * RPW + r) * 32 + lane] = p * (dp - dr[r]);
        }
        __syncwarp();                                         // this warp's DSs rows are complete
        #pragma unroll
        for (int r = 0; r < RPW; r++)
            for (int k = 0; k < BT; k++) {
                float dsk = DSs[(warp * RPW + r) * 32 + k];   // same address in all lanes: broadcast
                #pragma unroll
                for (int c = 0; c < DPL; c++) dq[r][c] += dsk * Ks[k * KS + lane + 32 * c];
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

__global__ void __launch_bounds__(NT) bwd2_dkdv(const float* __restrict__ Q, const float* __restrict__ K,
                                                const float* __restrict__ V, const float* __restrict__ dO,
                                                const float* __restrict__ lse, const float* __restrict__ Dv,
                                                float* __restrict__ dK, float* __restrict__ dV, int N) {
    extern __shared__ __align__(16) float smem[];
    float* Kown = smem;               // [BR][D]
    float* Vown = Kown + BR * D;      // [BR][D]
    float* Qs   = Vown + BR * D;      // [BT][KS]
    float* dOs  = Qs + BT * KS;       // [BT][KS]
    float* Ps   = dOs + BT * KS;      // [BR][32]  p  of my keys x this tile's 32 queries
    float* DSs  = Ps + BR * 32;       // [BR][32]  ds of my keys x this tile's 32 queries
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
        for (int i = tid; i < BT * D / 4; i += NT) {
            int k = i / (D / 4), c = i % (D / 4);
            bool ok = i0 + k < N;
            float4 qv = ok ? reinterpret_cast<const float4*>(Q)[(size_t)(i0 + k) * (D / 4) + c]  : make_float4(0.f, 0.f, 0.f, 0.f);
            float4 ov = ok ? reinterpret_cast<const float4*>(dO)[(size_t)(i0 + k) * (D / 4) + c] : make_float4(0.f, 0.f, 0.f, 0.f);
            reinterpret_cast<float4*>(Qs + k * KS)[c]  = qv;
            reinterpret_cast<float4*>(dOs + k * KS)[c] = ov;
        }
        const int qi = i0 + lane;                             // lane = query
        const bool qok = qi < N;
        const float Lq = qok ? lse[qi] : 0.f, Dq = qok ? Dv[qi] : 0.f;
        __syncthreads();

        #pragma unroll
        for (int r = 0; r < RPW; r++) {
            const float4* kr = reinterpret_cast<const float4*>(Kown + (warp * RPW + r) * D);
            const float4* vr = reinterpret_cast<const float4*>(Vown + (warp * RPW + r) * D);
            const float4* q  = reinterpret_cast<const float4*>(Qs + lane * KS);
            const float4* o  = reinterpret_cast<const float4*>(dOs + lane * KS);
            float s = 0.f, dp = 0.f;
            for (int c = 0; c < D / 4; c++) { s += dot4(kr[c], q[c]); dp += dot4(vr[c], o[c]); }
            float p = qok ? __expf(s * scale - Lq) : 0.f;
            Ps[(warp * RPW + r) * 32 + lane]  = p;
            DSs[(warp * RPW + r) * 32 + lane] = p * (dp - Dq);
        }
        __syncwarp();
        #pragma unroll
        for (int r = 0; r < RPW; r++)
            for (int k = 0; k < BT; k++) {
                float pk  = Ps[(warp * RPW + r) * 32 + k];
                float dsk = DSs[(warp * RPW + r) * 32 + k];
                #pragma unroll
                for (int c = 0; c < DPL; c++) {
                    dv[r][c] += pk  * dOs[k * KS + lane + 32 * c];
                    dk[r][c] += dsk * Qs[k * KS + lane + 32 * c];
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
    FA_ALLOW_SMEM(bwd2_dkdv, SM_DKDV);
    bwd2_dkdv<<<grid, NT, SM_DKDV, stream>>>(Q.data_ptr<float>(), K.data_ptr<float>(), V.data_ptr<float>(), dO.data_ptr<float>(),
                                             lse.data_ptr<float>(), Dv.data_ptr<float>(), dK.data_ptr<float>(), dV.data_ptr<float>(), N);
    FA_ALLOW_SMEM(bwd2_dq, SM_DQ);
    bwd2_dq<<<grid, NT, SM_DQ, stream>>>(Q.data_ptr<float>(), K.data_ptr<float>(), V.data_ptr<float>(), dO.data_ptr<float>(),
                                         lse.data_ptr<float>(), Dv.data_ptr<float>(), dQ.data_ptr<float>(), N);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dQ, dK, dV};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("backward", &run_backward); }
