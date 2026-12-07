// Backward v3 = v2 with register tiling (same thread layout as forward v3): each thread computes a TM x 4 block of
// scores and dP instead of one, so every value read from shared memory is reused TM or 4 times (v2: once).
//   128 threads:  tx = tid & 7,  ty = tid >> 3.   Each thread owns TM rows (ty*TM + i) and, in the score tiles, 4 columns (tx + 8*j).
//   One block = BR rows of the "owned" side, streaming 32 columns of the other side per step.
//   dQ kernel   : owned = query rows,  streamed = keys.     Output tile dQ[TM][D/8] per thread.
//   dK/dV kernel: owned = key rows,    streamed = queries.  Output tiles dK[TM][D/8] and dV[TM][D/8] per thread.
// Per tile: (1) scores and dP as TM x 4 register blocks, (2) p, ds in registers, (3) ds (and p) written to a shared
// array, (4) the output update reads them back, exactly like "O += P V" in the forward kernel.
// Next step (the library, csrc/bwd.cu): fuse the two kernels, dQ via atomicAdd, so S and dP are computed once.
// Benchmark-only historical variant (python binding: backward(Q, K, V, O, lse, dO) -> [dQ, dK, dV]); O and lse come
// from the library forward, Dv = rowdot from csrc/rowdot.cuh. Compile with -DHEAD_DIM=64|128.
#include "../csrc/common.cuh"
#include "../csrc/rowdot.cuh"

#ifndef HEAD_DIM
#define HEAD_DIM 64
#endif
constexpr int D = HEAD_DIM;
using fa::NT; using fa::dot4;

#ifndef BWD_BR
#define BWD_BR 32                                  // owned rows per block: 32 or 64 (64: d=64 only, -DBWD_BR=64)
#endif
constexpr int BR = BWD_BR;
constexpr int BC = 32;                             // streamed columns per step
constexpr int TM = BR / 16;
constexpr int NC = D / 32;
constexpr int KS = D + 4;
constexpr int PS = BR + 4;
constexpr int SM_DQ   = (2 * BR * D + 2 * BC * KS + BC * PS) * (int)sizeof(float);
constexpr int SM_DKDV = (2 * BR * D + 2 * BC * KS + 2 * BC * PS + 2 * BC) * (int)sizeof(float);
static_assert(TM == 2 || TM == 4, "BWD_BR must be 32 or 64");

// out[i][4c..4c+3] += w[k][row i] * X[k][(c*8+tx)*4 ..]   for k < 32   (w: transposed [32][PS], X: [32][KS])
__device__ void accumulate(const float* W, const float* X, int ty, int tx, float (&out)[TM][NC * 4]) {
    #pragma unroll 8
    for (int k = 0; k < BC; k++) {
        float w[TM];
        if constexpr (TM == 4) {
            float4 t = *reinterpret_cast<const float4*>(W + k * PS + ty * TM);
            w[0] = t.x; w[1] = t.y; w[2] = t.z; w[3] = t.w;
        } else {
            float2 t = *reinterpret_cast<const float2*>(W + k * PS + ty * TM);
            w[0] = t.x; w[1] = t.y;
        }
        float4 x[NC];
        #pragma unroll
        for (int c = 0; c < NC; c++) x[c] = reinterpret_cast<const float4*>(X + k * KS)[c * 8 + tx];
        #pragma unroll
        for (int i = 0; i < TM; i++)
            #pragma unroll
            for (int c = 0; c < NC; c++) {
                out[i][4 * c + 0] += w[i] * x[c].x;
                out[i][4 * c + 1] += w[i] * x[c].y;
                out[i][4 * c + 2] += w[i] * x[c].z;
                out[i][4 * c + 3] += w[i] * x[c].w;
            }
    }
}

// a[i][j] = dot(A row (ty*TM+i), X row (tx+8j))  and  b[i][j] = dot(B row ..., Y row ...)     (A,B: [BR][D]; X,Y: [BC][KS])
__device__ void scores(const float* A, const float* B, const float* X, const float* Y, int ty, int tx,
                       float (&a)[TM][4], float (&b)[TM][4]) {
    #pragma unroll
    for (int i = 0; i < TM; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) { a[i][j] = 0.f; b[i][j] = 0.f; }
    #pragma unroll 4
    for (int c = 0; c < D / 4; c++) {
        float4 u[TM], w[TM], x[4], y[4];
        #pragma unroll
        for (int i = 0; i < TM; i++) {
            u[i] = reinterpret_cast<const float4*>(A + (ty * TM + i) * D)[c];
            w[i] = reinterpret_cast<const float4*>(B + (ty * TM + i) * D)[c];
        }
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            x[j] = reinterpret_cast<const float4*>(X + (tx + 8 * j) * KS)[c];
            y[j] = reinterpret_cast<const float4*>(Y + (tx + 8 * j) * KS)[c];
        }
        #pragma unroll
        for (int i = 0; i < TM; i++)
            #pragma unroll
            for (int j = 0; j < 4; j++) { a[i][j] += dot4(u[i], x[j]); b[i][j] += dot4(w[i], y[j]); }
    }
}

__global__ void __launch_bounds__(NT) bwd3_dq(const float* __restrict__ Q, const float* __restrict__ K,
                                              const float* __restrict__ V, const float* __restrict__ dO,
                                              const float* __restrict__ lse, const float* __restrict__ Dv,
                                              float* __restrict__ dQ, int N) {
    extern __shared__ __align__(16) float smem[];
    float* Qs  = smem;                // [BR][D]
    float* dOs = Qs + BR * D;         // [BR][D]
    float* Ks  = dOs + BR * D;        // [BC][KS]
    float* Vs  = Ks + BC * KS;        // [BC][KS]
    float* DSs = Vs + BC * KS;        // [BC][PS]   ds, transposed (key-major)
    const int tid = threadIdx.x, tx = tid & 7, ty = tid >> 3;
    const int row0 = blockIdx.x * BR;
    const float scale = rsqrtf((float)D);

    for (int i = tid; i < BR * D / 4; i += NT) {
        int r = i / (D / 4), c = i % (D / 4);
        bool ok = row0 + r < N;
        reinterpret_cast<float4*>(Qs)[i]  = ok ? reinterpret_cast<const float4*>(Q)[(size_t)(row0 + r) * (D / 4) + c]  : make_float4(0.f, 0.f, 0.f, 0.f);
        reinterpret_cast<float4*>(dOs)[i] = ok ? reinterpret_cast<const float4*>(dO)[(size_t)(row0 + r) * (D / 4) + c] : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    float L[TM], Dd[TM], dq[TM][NC * 4];
    #pragma unroll
    for (int i = 0; i < TM; i++) {
        int row = row0 + ty * TM + i;
        L[i]  = row < N ? lse[row] : 0.f;
        Dd[i] = row < N ? Dv[row] : 0.f;
        #pragma unroll
        for (int c = 0; c < NC * 4; c++) dq[i][c] = 0.f;
    }
    for (int j0 = 0; j0 < N; j0 += BC) {
        for (int i = tid; i < BC * D / 4; i += NT) {
            int k = i / (D / 4), c = i % (D / 4);
            bool ok = j0 + k < N;
            float4 kv = ok ? reinterpret_cast<const float4*>(K)[(size_t)(j0 + k) * (D / 4) + c] : make_float4(0.f, 0.f, 0.f, 0.f);
            float4 vv = ok ? reinterpret_cast<const float4*>(V)[(size_t)(j0 + k) * (D / 4) + c] : make_float4(0.f, 0.f, 0.f, 0.f);
            reinterpret_cast<float4*>(Ks + k * KS)[c] = kv;
            reinterpret_cast<float4*>(Vs + k * KS)[c] = vv;
        }
        __syncthreads();

        float s[TM][4], dp[TM][4];
        scores(Qs, dOs, Ks, Vs, ty, tx, s, dp);               // s = q.k,  dp = dO.v
        #pragma unroll
        for (int i = 0; i < TM; i++)
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                float p = (j0 + tx + 8 * j < N) ? __expf(s[i][j] * scale - L[i]) : 0.f;
                DSs[(tx + 8 * j) * PS + ty * TM + i] = p * (dp[i][j] - Dd[i]);
            }
        __syncthreads();
        accumulate(DSs, Ks, ty, tx, dq);                      // dq += ds K
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < TM; i++) {
        int row = row0 + ty * TM + i;
        if (row < N)
            #pragma unroll
            for (int c = 0; c < NC; c++)
                reinterpret_cast<float4*>(dQ)[(size_t)row * (D / 4) + c * 8 + tx] =
                    make_float4(scale * dq[i][4 * c], scale * dq[i][4 * c + 1], scale * dq[i][4 * c + 2], scale * dq[i][4 * c + 3]);
    }
}

__global__ void __launch_bounds__(NT) bwd3_dkdv(const float* __restrict__ Q, const float* __restrict__ K,
                                                const float* __restrict__ V, const float* __restrict__ dO,
                                                const float* __restrict__ lse, const float* __restrict__ Dv,
                                                float* __restrict__ dK, float* __restrict__ dV, int N) {
    extern __shared__ __align__(16) float smem[];
    float* Kown = smem;               // [BR][D]
    float* Vown = Kown + BR * D;      // [BR][D]
    float* Qs   = Vown + BR * D;      // [BC][KS]
    float* dOs  = Qs + BC * KS;       // [BC][KS]
    float* Ps   = dOs + BC * KS;      // [BC][PS]   p,  transposed (query-major)
    float* DSs  = Ps + BC * PS;       // [BC][PS]   ds, transposed
    float* Ls   = DSs + BC * PS;      // [BC]       lse of the 32 queries
    float* Ds   = Ls + BC;            // [BC]       D of the 32 queries
    const int tid = threadIdx.x, tx = tid & 7, ty = tid >> 3;
    const int key0 = blockIdx.x * BR;
    const float scale = rsqrtf((float)D);

    for (int i = tid; i < BR * D / 4; i += NT) {
        int r = i / (D / 4), c = i % (D / 4);
        bool ok = key0 + r < N;
        reinterpret_cast<float4*>(Kown)[i] = ok ? reinterpret_cast<const float4*>(K)[(size_t)(key0 + r) * (D / 4) + c] : make_float4(0.f, 0.f, 0.f, 0.f);
        reinterpret_cast<float4*>(Vown)[i] = ok ? reinterpret_cast<const float4*>(V)[(size_t)(key0 + r) * (D / 4) + c] : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    float dk[TM][NC * 4], dv[TM][NC * 4];
    #pragma unroll
    for (int i = 0; i < TM; i++)
        #pragma unroll
        for (int c = 0; c < NC * 4; c++) { dk[i][c] = 0.f; dv[i][c] = 0.f; }

    for (int i0 = 0; i0 < N; i0 += BC) {
        for (int i = tid; i < BC * D / 4; i += NT) {
            int k = i / (D / 4), c = i % (D / 4);
            bool ok = i0 + k < N;
            float4 qv = ok ? reinterpret_cast<const float4*>(Q)[(size_t)(i0 + k) * (D / 4) + c]  : make_float4(0.f, 0.f, 0.f, 0.f);
            float4 ov = ok ? reinterpret_cast<const float4*>(dO)[(size_t)(i0 + k) * (D / 4) + c] : make_float4(0.f, 0.f, 0.f, 0.f);
            reinterpret_cast<float4*>(Qs + k * KS)[c]  = qv;
            reinterpret_cast<float4*>(dOs + k * KS)[c] = ov;
        }
        if (tid < BC) {
            bool ok = i0 + tid < N;
            Ls[tid] = ok ? lse[i0 + tid] : INFINITY;          // exp(s - inf) = 0: padded queries contribute nothing
            Ds[tid] = ok ? Dv[i0 + tid] : 0.f;
        }
        __syncthreads();

        float s[TM][4], dp[TM][4];
        scores(Kown, Vown, Qs, dOs, ty, tx, s, dp);           // s = k.q,  dp = v.dO   (rows = my keys, columns = queries)
        #pragma unroll
        for (int i = 0; i < TM; i++)
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                float p = __expf(s[i][j] * scale - Ls[tx + 8 * j]);
                Ps[(tx + 8 * j) * PS + ty * TM + i]  = p;
                DSs[(tx + 8 * j) * PS + ty * TM + i] = p * (dp[i][j] - Ds[tx + 8 * j]);
            }
        __syncthreads();
        accumulate(Ps, dOs, ty, tx, dv);                      // dv += p^T dO
        accumulate(DSs, Qs, ty, tx, dk);                      // dk += ds^T Q
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < TM; i++) {
        int key = key0 + ty * TM + i;
        if (key < N)
            #pragma unroll
            for (int c = 0; c < NC; c++) {
                reinterpret_cast<float4*>(dV)[(size_t)key * (D / 4) + c * 8 + tx] =
                    make_float4(dv[i][4 * c], dv[i][4 * c + 1], dv[i][4 * c + 2], dv[i][4 * c + 3]);
                reinterpret_cast<float4*>(dK)[(size_t)key * (D / 4) + c * 8 + tx] =
                    make_float4(scale * dk[i][4 * c], scale * dk[i][4 * c + 1], scale * dk[i][4 * c + 2], scale * dk[i][4 * c + 3]);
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
    FA_ALLOW_SMEM(bwd3_dkdv, SM_DKDV);
    bwd3_dkdv<<<grid, NT, SM_DKDV, stream>>>(Q.data_ptr<float>(), K.data_ptr<float>(), V.data_ptr<float>(), dO.data_ptr<float>(),
                                             lse.data_ptr<float>(), Dv.data_ptr<float>(), dK.data_ptr<float>(), dV.data_ptr<float>(), N);
    FA_ALLOW_SMEM(bwd3_dq, SM_DQ);
    bwd3_dq<<<grid, NT, SM_DQ, stream>>>(Q.data_ptr<float>(), K.data_ptr<float>(), V.data_ptr<float>(), dO.data_ptr<float>(),
                                         lse.data_ptr<float>(), Dv.data_ptr<float>(), dQ.data_ptr<float>(), N);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dQ, dK, dV};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("backward", &run_backward); }
