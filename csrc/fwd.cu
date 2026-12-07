// Library forward: register-tiled FP32 FlashAttention (FA2-style), dense or 64x64 block-sparse, saves lse for backward.
//
// One CTA (128 threads) owns BR query rows and streams over BK = 32-key tiles of K and V.
// Thread layout:  tx = tid & 7  -> keys  tx + 8*j      (j = 0..3)      of each key tile
//                 ty = tid >> 3 -> rows  ty*TM + i     (i = 0..TM-1)   of the query tile
// Each thread keeps a TM x 4 tile of S and a TM x D/8 tile of O in registers, so every 128-bit shared load
// feeds many FMAs (v1/v2 were bound by the shared-memory pipe, see experiments/). A row's 32 scores sit in
// 8 consecutive lanes, so the row max is a 3-step shuffle; the row sum stays per-lane until the end.
// Shared memory: Q tile (pre-scaled, resident), K tile (padded rows -> conflict-free float4 loads), V tile;
// P is written transposed over the K tile once S is done.
// BR = 64 rows for d=64 (BR = 32 measured ~25% slower: twice the K/V traffic), 32 for d=128 (registers/smem).
//
// SPARSE: query tile row0 lies in mask block b = row0/64 (BR divides 64); the loop visits only the two 32-key
// tiles of each kept key block in q_idx[q_ptr[b] .. q_ptr[b+1]). Dense and sparse share one loop over a tile
// counter t = 0..n_tiles-1 that differs only in how t maps to the key offset j0, so the dense instance compiles
// to the old v3 kernel (same registers, same time). The loop shape matters: a sparse loop starting at a
// loaded t_begin, or with a skip branch, was 5-12% slower at d=128 than this one (~2-3%).
#include "flash_attn.h"
#include "common.cuh"

namespace {

template <int D>
struct FwdCfg {
    static constexpr int BR = D <= 64 ? 64 : 32;     // query rows per CTA
    static constexpr int BK = 32;                    // keys per tile
    static constexpr int TM = BR / 16;               // query rows per thread (16 row groups)
    static constexpr int NC = D / 32;                // float4 chunks of O columns per thread
    static constexpr int KS = D + 4;                 // padded row stride of the K tile
    static constexpr int PS = BR + 4;                // padded row stride of the transposed P tile
    static constexpr int SMEM = (BR * D + BK * KS + BK * D) * (int)sizeof(float);
    static_assert(BK * PS <= BK * KS, "P tile must fit inside the K tile it reuses");
    static_assert(fa::MASK_BLOCK % BR == 0 && fa::MASK_BLOCK == 2 * BK, "tiles must nest in mask blocks");
};

template <int D, bool SPARSE>
__global__ void __launch_bounds__(fa::NT) fwd_kernel(const float* __restrict__ Q, const float* __restrict__ K,
                                                     const float* __restrict__ V, float* __restrict__ O,
                                                     float* __restrict__ LSE, int N,
                                                     const int* __restrict__ q_ptr, const int* __restrict__ q_idx) {
    using C = FwdCfg<D>;
    constexpr int BR = C::BR, BK = C::BK, TM = C::TM, NC = C::NC, KS = C::KS, PS = C::PS;
    extern __shared__ __align__(16) float smem[];
    float* Qs = smem;              // [BR][D]   query tile, scaled, stays for the whole kernel
    float* Ks = Qs + BR * D;       // [BK][KS]  key tile
    float* Vs = Ks + BK * KS;      // [BK][D]   value tile
    float* Ps = Ks;                // [BK][PS]  probabilities, transposed; reuses Ks once S is computed

    const int tid = threadIdx.x, tx = tid & 7, ty = tid >> 3;
    const int row0 = blockIdx.x * BR;
    const float scale = rsqrtf((float)D);

    // key tiles to visit: dense -> all of them; sparse -> 2 per kept 64-key block
    int n_tiles = (N + BK - 1) / BK;
    const int* kept = nullptr;                                         // this query block's kept key blocks
    if constexpr (SPARSE) {
        const int b = row0 / fa::MASK_BLOCK;
        kept = q_idx + q_ptr[b];
        n_tiles = 2 * (q_ptr[b + 1] - q_ptr[b]);
    }

    for (int i = tid; i < BR * D / 4; i += fa::NT) {                  // load Q tile (float4)
        int r = i / (D / 4), c = i % (D / 4);
        float4 v = (row0 + r < N) ? reinterpret_cast<const float4*>(Q)[(size_t)(row0 + r) * (D / 4) + c]
                                  : make_float4(0.f, 0.f, 0.f, 0.f);
        v.x *= scale; v.y *= scale; v.z *= scale; v.w *= scale;
        reinterpret_cast<float4*>(Qs)[r * (D / 4) + c] = v;
    }

    float m[TM], l[TM], o[TM][NC * 4];       // running max, running (per-lane partial) sum, running output
    #pragma unroll
    for (int i = 0; i < TM; i++) {
        m[i] = -INFINITY; l[i] = 0.f;
        #pragma unroll
        for (int c = 0; c < NC * 4; c++) o[i][c] = 0.f;
    }

    for (int t = 0; t < n_tiles; t++) {
        int j0 = t * BK;
        // A 2nd half-tile at/after N is still visited: its keys are all masked to -inf below, which leaves m, l, o
        // unchanged (the 1st half already made m finite). Skipping it with a branch cost ~5% at d=128.
        if constexpr (SPARSE) j0 = kept[t >> 1] * fa::MASK_BLOCK + (t & 1) * BK;
        for (int i = tid; i < BK * D / 4; i += fa::NT) {               // load K, V tile (float4)
            int k = i / (D / 4), c = i % (D / 4);
            bool ok = j0 + k < N;
            float4 kv = ok ? reinterpret_cast<const float4*>(K)[(size_t)(j0 + k) * (D / 4) + c] : make_float4(0.f, 0.f, 0.f, 0.f);
            float4 vv = ok ? reinterpret_cast<const float4*>(V)[(size_t)(j0 + k) * (D / 4) + c] : make_float4(0.f, 0.f, 0.f, 0.f);
            reinterpret_cast<float4*>(Ks + k * KS)[c] = kv;
            reinterpret_cast<float4*>(Vs + k * D)[c]  = vv;
        }
        __syncthreads();

        // ---- S = Q K^T : each thread computes a TM x 4 block ----
        float s[TM][4];
        #pragma unroll
        for (int i = 0; i < TM; i++)
            #pragma unroll
            for (int j = 0; j < 4; j++) s[i][j] = 0.f;
        #pragma unroll 4
        for (int c = 0; c < D / 4; c++) {
            float4 q[TM], kk[4];
            #pragma unroll
            for (int i = 0; i < TM; i++) q[i]  = reinterpret_cast<const float4*>(Qs + (ty * TM + i) * D)[c];
            #pragma unroll
            for (int j = 0; j < 4; j++)  kk[j] = reinterpret_cast<const float4*>(Ks + (tx + 8 * j) * KS)[c];
            #pragma unroll
            for (int i = 0; i < TM; i++)
                #pragma unroll
                for (int j = 0; j < 4; j++) s[i][j] += fa::dot4(q[i], kk[j]);
        }

        // ---- online softmax per row (mn is finite: the first tile visited always has a valid key) ----
        #pragma unroll
        for (int i = 0; i < TM; i++) {
            float mx = -INFINITY;
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                if (j0 + tx + 8 * j >= N) s[i][j] = -INFINITY;         // keys past the end
                mx = fmaxf(mx, s[i][j]);
            }
            mx = fmaxf(mx, __shfl_xor_sync(fa::FULL, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(fa::FULL, mx, 2));
            mx = fmaxf(mx, __shfl_xor_sync(fa::FULL, mx, 4));
            float mn = fmaxf(m[i], mx);
            float alpha = __expf(m[i] - mn);
            float ps = 0.f;
            #pragma unroll
            for (int j = 0; j < 4; j++) { s[i][j] = __expf(s[i][j] - mn); ps += s[i][j]; }
            l[i] = l[i] * alpha + ps;
            m[i] = mn;
            #pragma unroll
            for (int c = 0; c < NC * 4; c++) o[i][c] *= alpha;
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
                float4 t4 = *reinterpret_cast<const float4*>(Ps + k * PS + ty * TM);
                p[0] = t4.x; p[1] = t4.y; p[2] = t4.z; p[3] = t4.w;
            } else {
                float2 t2 = *reinterpret_cast<const float2*>(Ps + k * PS + ty * TM);
                p[0] = t2.x; p[1] = t2.y;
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
        l[i] += __shfl_xor_sync(fa::FULL, l[i], 1);                    // finish the row sum across the 8 lanes
        l[i] += __shfl_xor_sync(fa::FULL, l[i], 2);
        l[i] += __shfl_xor_sync(fa::FULL, l[i], 4);
        int row = row0 + ty * TM + i;
        if (row < N) {
            float inv = l[i] > 0.f ? 1.f / l[i] : 0.f;                 // l = 0 only for a row with no kept block
            #pragma unroll
            for (int c = 0; c < NC; c++)
                reinterpret_cast<float4*>(O)[(size_t)row * (D / 4) + c * 8 + tx] =
                    make_float4(o[i][4 * c] * inv, o[i][4 * c + 1] * inv, o[i][4 * c + 2] * inv, o[i][4 * c + 3] * inv);
            if (tx == 0) LSE[row] = l[i] > 0.f ? m[i] + logf(l[i]) : -INFINITY;
        }
    }
}

template <int D, bool SPARSE>
void launch(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, at::Tensor& o, at::Tensor& lse,
            const int* q_ptr, const int* q_idx) {
    using C = FwdCfg<D>;
    const int N = (int)q.size(0);
    auto kernel = fwd_kernel<D, SPARSE>;
    FA_ALLOW_SMEM(kernel, C::SMEM);
    kernel<<<(N + C::BR - 1) / C::BR, fa::NT, C::SMEM, c10::cuda::getCurrentCUDAStream()>>>(
        q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(), o.data_ptr<float>(), lse.data_ptr<float>(),
        N, q_ptr, q_idx);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int D>
void dispatch(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, at::Tensor& o, at::Tensor& lse,
              const OptT& q_ptr, const OptT& q_idx) {
    if (q_ptr) launch<D, true>(q, k, v, o, lse, q_ptr->data_ptr<int>(), q_idx->data_ptr<int>());
    else       launch<D, false>(q, k, v, o, lse, nullptr, nullptr);
}

}  // namespace

std::vector<at::Tensor> fwd(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
                            const OptT& q_ptr, const OptT& q_idx) {
    TORCH_CHECK(q.dim() == 2, "q must be 2-D (N, d)");
    const int64_t N = q.size(0), D = q.size(1);
    TORCH_CHECK(D == 64 || D == 128, "head dim must be 64 or 128, got ", D);
    fa::check_mat(q, "q", N, D); fa::check_mat(k, "k", N, D); fa::check_mat(v, "v", N, D);
    TORCH_CHECK(q_ptr.has_value() == q_idx.has_value(), "q_ptr and q_idx must be given together");
    if (q_ptr) fa::check_block_list(*q_ptr, *q_idx, (N + fa::MASK_BLOCK - 1) / fa::MASK_BLOCK);

    auto o = torch::empty_like(q);
    auto lse = torch::empty({N}, q.options());
    if (N == 0) return {o, lse};
    if (D == 64) dispatch<64>(q, k, v, o, lse, q_ptr, q_idx);
    else         dispatch<128>(q, k, v, o, lse, q_ptr, q_idx);
    return {o, lse};
}
