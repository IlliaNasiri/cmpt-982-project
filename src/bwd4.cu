// Backward v4 = v3 with ONE kernel instead of two (this is what the FlashAttention-2 paper does).
//   The dK/dV kernel already computes ds for (my keys x 32 queries). Instead of recomputing it in a second kernel,
//   it also adds this tile's contribution to dQ with atomicAdd:  dQ[q] += scale * sum_over_my_keys ds[q][key] * K[key].
//   Cost: dQ must be zeroed first, and the float additions happen in a different order each run (results can differ in the last bits).
//   Benefit: the S and dP matmuls are done once, not twice (5 matmuls instead of 7), and one less launch.
//   Compile with -DBWD_BR=64 for 64 key rows per block (d=64 only).
#include "bwd_common.cuh"

#ifndef BWD_BR
#define BWD_BR 32                                  // owned rows per block: 32 or 64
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

__global__ void __launch_bounds__(NT) bwd4_fused(const float* __restrict__ Q, const float* __restrict__ K,
                                                const float* __restrict__ V, const float* __restrict__ dO,
                                                const float* __restrict__ lse, const float* __restrict__ Dv,
                                                float* __restrict__ dQ, float* __restrict__ dK, float* __restrict__ dV, int N) {
    DYN_SMEM;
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
        for (int t = tid; t < BC * D / 4; t += NT) {          // dQ rows of this query tile (float4 columns)
            int q = t / (D / 4), c = t % (D / 4);
            if (i0 + q < N) {
                float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
                for (int k = 0; k < BR; k++) {                // sum over my keys
                    float w = DSs[q * PS + k];
                    float4 kv = reinterpret_cast<const float4*>(Kown + k * D)[c];
                    acc.x += w * kv.x; acc.y += w * kv.y; acc.z += w * kv.z; acc.w += w * kv.w;
                }
                float* dst = dQ + (size_t)(i0 + q) * D + 4 * c;
                atomicAdd(dst + 0, scale * acc.x); atomicAdd(dst + 1, scale * acc.y);
                atomicAdd(dst + 2, scale * acc.z); atomicAdd(dst + 3, scale * acc.w);
            }
        }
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

#ifndef EMU
static std::vector<torch::Tensor> run_backward(torch::Tensor Q, torch::Tensor K, torch::Tensor V,
                                               torch::Tensor O, torch::Tensor lse, torch::Tensor dO) {
    check_inputs(Q, "Q"); check_inputs(K, "K"); check_inputs(V, "V"); check_inputs(O, "O"); check_inputs(dO, "dO");
    int N = (int)Q.size(0);
    auto Dv = run_rowdot(dO, O);
    auto dQ = torch::zeros_like(Q);                           // accumulated with atomicAdd, so it must start at 0
    auto dK = torch::empty_like(Q), dV = torch::empty_like(Q);
    SET_SMEM(bwd4_fused, SM_DKDV);
    bwd4_fused<<<(N + BR - 1) / BR, NT, SM_DKDV, c10::cuda::getCurrentCUDAStream()>>>(
        Q.data_ptr<float>(), K.data_ptr<float>(), V.data_ptr<float>(), dO.data_ptr<float>(), lse.data_ptr<float>(),
        Dv.data_ptr<float>(), dQ.data_ptr<float>(), dK.data_ptr<float>(), dV.data_ptr<float>(), N);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dQ, dK, dV};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("forward", &run_forward); m.def("backward", &run_backward); }
#endif
