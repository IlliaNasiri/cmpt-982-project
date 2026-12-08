// Library backward: one fused kernel per key block (FlashAttention-2 style), dense or block-sparse.
//
// Math (scale c = 1/sqrt(d), lse and O saved by the forward, Dv[i] = dO_i . O_i from rowdot_kernel):
//   p = exp(c q.k - lse_q),  dp = dO_q . v,  ds = p (dp - Dv_q)
//   dV_k += p dO_q,   dK_k += c ds q,   dQ_q += c ds k
// Each block owns BR key rows (K, V in shared memory, dK, dV in registers) and streams the queries in tiles of 32.
// dQ needs a sum over all keys, i.e. over blocks, so each block adds its share with atomicAdd (dQ starts at zero).
// This does the S and dP matmuls once instead of twice (two-kernel design: 7 matmuls, fused: 5) -> faster.
//
// Thread layout (128 threads): tx = tid & 7, ty = tid >> 3. Thread owns key rows ty*TM + i (i < TM) and, in the
// 32-query score tiles, query columns tx + 8j (j < 4). Its dK/dV rows hold float4 columns c*8 + tx (c < D/32).
// p and ds are written transposed to shared memory and read back as broadcasts for the dV/dK updates
// (the same pattern as "O += P V" in the forward).
//
// Sparse mode: the block reads the query blocks that keep its 64-key mask block from the CSC list (k_ptr, k_idx);
// each 64-query mask block is two 32-query tiles. Skipped query tiles are never loaded. A key block kept by nobody
// runs no iteration and writes dK = dV = 0; a query row kept by nobody is never touched, so its dQ stays 0
// (and its lse = -inf is never read, so no exp(+inf) can occur).
#include "common.cuh"

// Backward preprocessing: Dv[i] = dot(dO[i], O[i]).
// This is the "small o" trick: sum_j P_ij dP_ij = dO_i . O_i, so ds = p * (dp - Dv[i]) needs no extra pass over keys.
// One warp per row, 4 rows per 128-thread block.
namespace fa {

template <int D>
__global__ void __launch_bounds__(NT) rowdot_kernel(const float* __restrict__ dO, const float* __restrict__ O,
                                                    float* __restrict__ Dv, int N) {
    const int lane = threadIdx.x & 31, row = blockIdx.x * 4 + (threadIdx.x >> 5);
    float acc = 0.f;
    if (row < N)
        for (int d = lane; d < D; d += 32) acc += dO[(size_t)row * D + d] * O[(size_t)row * D + d];
    acc = warp_sum(acc);
    if (row < N && lane == 0) Dv[row] = acc;
}

template <int D>
at::Tensor rowdot(const at::Tensor& dO, const at::Tensor& O) {
    const int N = (int)O.size(0);
    auto Dv = at::empty({N}, O.options());
    rowdot_kernel<D><<<(N + 3) / 4, NT, 0, c10::cuda::getCurrentCUDAStream()>>>(
        dO.data_ptr<float>(), O.data_ptr<float>(), Dv.data_ptr<float>(), N);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return Dv;
}

}  // namespace fa


namespace {

using fa::NT;

template <int D>
struct BwdCfg {
    static constexpr int BR = D <= 64 ? 64 : 32;   // owned key rows per block (64 at d=128 does not fit in smem)
    static constexpr int BC = 32;                  // streamed queries per step
    static constexpr int TM = BR / 16;             // key rows per thread
    static constexpr int NC = D / 32;              // float4 columns per thread in dK/dV rows
    static constexpr int KS = D + 4;               // padded row stride of streamed tiles (conflict-free float4 reads)
    static constexpr int PS = BR + 4;              // row stride of the transposed p / ds tiles
    static constexpr int SMEM = (2 * BR * D + 2 * BC * KS + 2 * BC * PS + 2 * BC) * (int)sizeof(float);
    static_assert(TM == 2 || TM == 4, "BR must be 32 or 64");
    static_assert(fa::MASK_BLOCK == 2 * BC && fa::MASK_BLOCK % BR == 0, "a mask block = 2 query tiles = 1 or 2 key blocks");
};

// out[i][4c..4c+3] += W[k][ty*TM+i] * X[k][(c*8+tx)*4 ..]  for k < BC   (W: transposed [BC][PS], X: [BC][KS])
template <int D>
__device__ __forceinline__ void accumulate(const float* W, const float* X, int ty, int tx,
                                           float (&out)[BwdCfg<D>::TM][BwdCfg<D>::NC * 4]) {
    using C = BwdCfg<D>;
    #pragma unroll 8
    for (int k = 0; k < C::BC; k++) {
        float w[C::TM];
        if constexpr (C::TM == 4) {
            float4 t = *reinterpret_cast<const float4*>(W + k * C::PS + ty * C::TM);
            w[0] = t.x; w[1] = t.y; w[2] = t.z; w[3] = t.w;
        } else {
            float2 t = *reinterpret_cast<const float2*>(W + k * C::PS + ty * C::TM);
            w[0] = t.x; w[1] = t.y;
        }
        float4 x[C::NC];
        #pragma unroll
        for (int c = 0; c < C::NC; c++) x[c] = reinterpret_cast<const float4*>(X + k * C::KS)[c * 8 + tx];
        #pragma unroll
        for (int i = 0; i < C::TM; i++)
            #pragma unroll
            for (int c = 0; c < C::NC; c++) {
                out[i][4 * c + 0] += w[i] * x[c].x;
                out[i][4 * c + 1] += w[i] * x[c].y;
                out[i][4 * c + 2] += w[i] * x[c].z;
                out[i][4 * c + 3] += w[i] * x[c].w;
            }
    }
}

// a[i][j] = A row (ty*TM+i) . X row (tx+8j)  and  b[i][j] = B row . Y row     (A, B: [BR][D]; X, Y: [BC][KS])
template <int D>
__device__ __forceinline__ void scores(const float* A, const float* B, const float* X, const float* Y, int ty, int tx,
                                       float (&a)[BwdCfg<D>::TM][4], float (&b)[BwdCfg<D>::TM][4]) {
    using C = BwdCfg<D>;
    #pragma unroll
    for (int i = 0; i < C::TM; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) { a[i][j] = 0.f; b[i][j] = 0.f; }
    #pragma unroll 4
    for (int c = 0; c < D / 4; c++) {
        float4 u[C::TM], w[C::TM], x[4], y[4];
        #pragma unroll
        for (int i = 0; i < C::TM; i++) {
            u[i] = reinterpret_cast<const float4*>(A + (ty * C::TM + i) * D)[c];
            w[i] = reinterpret_cast<const float4*>(B + (ty * C::TM + i) * D)[c];
        }
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            x[j] = reinterpret_cast<const float4*>(X + (tx + 8 * j) * C::KS)[c];
            y[j] = reinterpret_cast<const float4*>(Y + (tx + 8 * j) * C::KS)[c];
        }
        #pragma unroll
        for (int i = 0; i < C::TM; i++)
            #pragma unroll
            for (int j = 0; j < 4; j++) { a[i][j] += fa::dot4(u[i], x[j]); b[i][j] += fa::dot4(w[i], y[j]); }
    }
}

template <int D, bool SPARSE>
__global__ void __launch_bounds__(NT) bwd_kernel(const float* __restrict__ Q, const float* __restrict__ K,
                                                 const float* __restrict__ V, const float* __restrict__ dO,
                                                 const float* __restrict__ lse, const float* __restrict__ Dv,
                                                 const int* __restrict__ k_ptr, const int* __restrict__ k_idx,
                                                 float* __restrict__ dQ, float* __restrict__ dK, float* __restrict__ dV, int N) {
    using C = BwdCfg<D>;
    constexpr int BR = C::BR, BC = C::BC, TM = C::TM, NC = C::NC, KS = C::KS, PS = C::PS;
    extern __shared__ __align__(16) float smem[];
    float* Kown = smem;               // [BR][D]    my key rows
    float* Vown = Kown + BR * D;      // [BR][D]
    float* Qs   = Vown + BR * D;      // [BC][KS]   streamed query tile
    float* dOs  = Qs + BC * KS;       // [BC][KS]
    float* Ps   = dOs + BC * KS;      // [BC][PS]   p,  transposed (query-major)
    float* DSs  = Ps + BC * PS;       // [BC][PS]   ds, transposed
    float* Ls   = DSs + BC * PS;      // [BC]       lse of the tile's queries
    float* Ds   = Ls + BC;            // [BC]       Dv of the tile's queries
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

    // Query tiles to visit: dense = all; sparse = 2 per kept mask block of my key block's column in the CSC list.
    // A tile starting at or past N (2nd half of a partial last mask block) is all padding and contributes nothing.
    int t = 0, t_end = (N + BC - 1) / BC;
    if constexpr (SPARSE) {
        const int col = key0 / fa::MASK_BLOCK;
        t = 2 * k_ptr[col];
        t_end = 2 * k_ptr[col + 1];
    }
    for (; t < t_end; t++) {
        const int i0 = SPARSE ? k_idx[t >> 1] * fa::MASK_BLOCK + (t & 1) * BC : t * BC;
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
        scores<D>(Kown, Vown, Qs, dOs, ty, tx, s, dp);        // s = k.q,  dp = v.dO   (rows = my keys, columns = queries)
        #pragma unroll
        for (int i = 0; i < TM; i++)
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                float p = __expf(s[i][j] * scale - Ls[tx + 8 * j]);
                Ps[(tx + 8 * j) * PS + ty * TM + i]  = p;
                DSs[(tx + 8 * j) * PS + ty * TM + i] = p * (dp[i][j] - Ds[tx + 8 * j]);
            }
        __syncthreads();
        accumulate<D>(Ps, dOs, ty, tx, dv);                   // dv += p^T dO
        accumulate<D>(DSs, Qs, ty, tx, dk);                   // dk += ds^T Q
        for (int e = tid; e < BC * D / 4; e += NT) {          // dQ[tile row q, float4 column c] += scale * sum_k ds[q][k] K[k]
            int q = e / (D / 4), c = e % (D / 4);
            if (i0 + q < N) {
                float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
                for (int k = 0; k < BR; k++) {                // padded keys (>= N) have a zero K row: no contribution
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

template <int D, bool SPARSE>
void launch(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, const at::Tensor& lse, const at::Tensor& dout,
            const at::Tensor& Dv, const int* k_ptr, const int* k_idx, at::Tensor& dq, at::Tensor& dk, at::Tensor& dv) {
    using C = BwdCfg<D>;
    const int N = (int)q.size(0);
    auto kernel = bwd_kernel<D, SPARSE>;
    FA_ALLOW_SMEM(kernel, C::SMEM);
    kernel<<<(N + C::BR - 1) / C::BR, NT, C::SMEM, c10::cuda::getCurrentCUDAStream()>>>(
        q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(), dout.data_ptr<float>(), lse.data_ptr<float>(),
        Dv.data_ptr<float>(), k_ptr, k_idx, dq.data_ptr<float>(), dk.data_ptr<float>(), dv.data_ptr<float>(), N);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int D>
void run(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, const at::Tensor& o, const at::Tensor& lse,
         const at::Tensor& dout, const int* k_ptr, const int* k_idx, at::Tensor& dq, at::Tensor& dk, at::Tensor& dv) {
    auto Dv = fa::rowdot<D>(dout, o);
    if (k_ptr) launch<D, true>(q, k, v, lse, dout, Dv, k_ptr, k_idx, dq, dk, dv);
    else       launch<D, false>(q, k, v, lse, dout, Dv, nullptr, nullptr, dq, dk, dv);
}

}  // namespace

std::vector<at::Tensor> bwd(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
                            const at::Tensor& o, const at::Tensor& lse, const at::Tensor& dout,
                            const OptT& q_ptr, const OptT& q_idx, const OptT& k_ptr, const OptT& k_idx) {
    TORCH_CHECK(q.dim() == 2, "q must have shape (N, d)");
    const int64_t N = q.size(0), d = q.size(1);
    TORCH_CHECK(d == 64 || d == 128, "head dim must be 64 or 128, got ", d);
    fa::check_mat(q, "q", N, d); fa::check_mat(k, "k", N, d); fa::check_mat(v, "v", N, d);
    fa::check_mat(o, "o", N, d); fa::check_mat(dout, "dout", N, d);
    TORCH_CHECK(lse.is_cuda() && lse.scalar_type() == at::kFloat && lse.is_contiguous() && lse.dim() == 1 && lse.size(0) == N,
                "lse must be a contiguous fp32 CUDA tensor of shape (N,)");
    const int n_lists = q_ptr.has_value() + q_idx.has_value() + k_ptr.has_value() + k_idx.has_value();
    TORCH_CHECK(n_lists == 0 || n_lists == 4, "block-sparse backward needs all of q_ptr, q_idx, k_ptr, k_idx");
    if (n_lists) {
        const int64_t nB = (N + fa::MASK_BLOCK - 1) / fa::MASK_BLOCK;
        fa::check_block_list(*q_ptr, *q_idx, nB);
        fa::check_block_list(*k_ptr, *k_idx, nB);
    }

    auto dq = at::zeros_like(q);                     // accumulated with atomicAdd; rows kept by nobody stay 0
    auto dk = at::empty_like(k), dv = at::empty_like(v);
    if (N == 0) return {dq, dk, dv};
    const int* kp = n_lists ? k_ptr->data_ptr<int>() : nullptr;
    const int* ki = n_lists ? k_idx->data_ptr<int>() : nullptr;
    if (d == 64) run<64>(q, k, v, o, lse, dout, kp, ki, dq, dk, dv);
    else         run<128>(q, k, v, o, lse, dout, kp, ki, dq, dk, dv);
    return {dq, dk, dv};
}
