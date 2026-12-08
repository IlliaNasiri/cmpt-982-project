// Tensor-core FlashAttention backward (3xTF32, CuTe): bwd_v4.cu's fused algorithm with all five matmuls on the
// tensor cores. A block owns BR = 64 key rows (4 warps x 16) and streams the queries in tiles of BC:
//   S = K Q^T, dP = V dO^T            (rows = my keys, cols = queries; K, V and the Q, dO tiles in smem)
//   p = exp(c s - lse), ds = p (dp - Dv)
//   dV += P dO, dK += dS Q            (P, dS: the S / dP accumulators reused as A operands, as fwd_cute does for P V)
//   dQ^T += K^T dS^T                  (dS staged through smem; rows = d, cols = queries; atomicAdd into dQ)
// Every product is 3xTF32 (big = hi*hi, small = lo*hi + hi*lo) and every tile's dV/dK/dQ share starts from a fresh
// accumulator that is added in FP32, since the tensor core truncates as it accumulates.
// Sparse: BR = one 64-key mask column; the block visits the query tiles of its kept blocks from the CSC list.
#include "util.cuh"
#include "common.cuh"
#include "rowdot.cuh"
#include "flash_attn.h"

#include <cute/tensor.hpp>

namespace r3tcb
{
using namespace cute;

constexpr int WARPS = 4, BR = 16 * WARPS, THREADS = 32 * WARPS;
static_assert(BR == MASK_BLOCK, "a block is one mask column");

// same MMA and k-permutation as fwd_cute.cu: an accumulator's columns are exactly the k-values of the A operand
using PermK = Layout<Shape<_4, _2>, Stride<_2, _1>>;
using Mma = decltype(make_tiled_mma(SM80_16x8x8_F32TF32TF32F32_TN{}, Layout<Shape<Int<WARPS>, _1, _1>>{},
                                    Tile<Int<BR>, _8, PermK>{}));

template <int D, int BC, int NBUF, bool VG>
struct Smem
{
    static constexpr int KS = D + 8;               // row stride of K, V, Q, dO
    static constexpr int SS = BR + 8;              // row stride of dS^T
    static constexpr int TILE = 2 * BC * KS + 2 * BC;  // one buffer: Q, dO, lse, Dv
    using KV = Layout<Shape<Int<BR>, Int<D>>, Stride<Int<KS>, _1>>;                         // (key, d)
    using Kt = Layout<Shape<_64, Int<BR>, Int<D / 64>>, Stride<_1, Int<KS>, _64>>;            // (d, key, group)
    using Qt = Layout<Shape<Int<BC>, Int<D>, Int<NBUF>>, Stride<Int<KS>, _1, Int<TILE>>>;    // (query, d, buf)
    // (d, query, group, buf): B operand of dV += P dO and dK += dS Q, 32 output columns per group
    using QtT = Layout<Shape<_32, Int<BC>, Int<D / 32>, Int<NBUF>>, Stride<_1, Int<KS>, _32, Int<TILE>>>;
    using dS = Layout<Shape<Int<BC>, Int<BR>>, Stride<Int<SS>, _1>>;                          // (query, key)
    using dSc = Layout<Shape<Int<BR>, Int<BC>>, Stride<_1, Int<SS>>>;                         // same, as (key, query)
    static constexpr int OWN = (VG ? 1 : 2) * BR * KS;  // K, and V unless it is read from global
    static constexpr int floats = OWN + NBUF * TILE + BC * SS;
    static constexpr size_t bytes = floats * sizeof(float);
};

template <int D, int NTH>
using GmemCopy = decltype(make_tiled_copy(Copy_Atom<SM80_CP_ASYNC_CACHEGLOBAL_ZFILL<uint128_t>, float>{},
                                          Layout<Shape<Int<NTH / (D / 4)>, Int<D / 4>>, Stride<Int<D / 4>, _1>>{},
                                          Layout<Shape<_1, _4>>{}));

CUTE_DEVICE void tf32_split(float x, tfloat32_t& hi, tfloat32_t& lo)
{
    hi = tfloat32_t::bitcast((__float_as_uint(x) + 0x1000u) & 0xffffe000u);
    lo = tfloat32_t::bitcast(__float_as_uint(x - __uint_as_float(hi.raw())) & 0xffffe000u);
}

template <class TF, class TH, class TL>
CUTE_DEVICE void split(TF const& f, TH&& hi, TL&& lo)
{
    CUTE_UNROLL
    for (int i = 0; i < size(f); ++i)
        tf32_split(f(i), hi(i), lo(i));
}

// FRESH: the big product of this k-step goes to a zeroed accumulator and is added to big in FP32 (the tensor core
// truncates as it accumulates). Used for dP: ds = p (dp - Dv) cancels, and with a running big accumulator dK and dQ
// at N = 1 (exactly 0) came out ~4x less accurate than bwd_v4's (with it: on par; costs ~4% at d = 128)
template <bool FRESH = false, class AccB, class AccS, class AH, class AL, class BH, class BL>
CUTE_DEVICE void gemm_3x(AccB& big, AccS& small, AH const& ah, AL const& al, BH const& bh, BL const& bl)
{
    Mma mma;
    gemm(mma, small, al, bh, small);
    if constexpr (FRESH)
    {
        Tensor f = make_fragment_like(big);
        clear(f);
        gemm(mma, f, ah, bh, f);
        CUTE_UNROLL
        for (int i = 0; i < size(f); ++i)
            big(i) += f(i);
    }
    else
        gemm(mma, big, ah, bh, big);
    gemm(mma, small, ah, bl, small);
}

// big/small += A B with both operands read from shared memory
template <bool FRESH = false, class AccB, class AccS, class TA, class TB>
CUTE_DEVICE void mma_smem(AccB& big, AccS& small, TA const& sa, TB const& sb)
{
    Tensor a = make_fragment_like<float>(sa);
    copy(sa, a);
    Tensor ah = make_fragment_like<tfloat32_t>(a), al = make_fragment_like<tfloat32_t>(a);
    split(a, ah, al);
    Tensor b = make_fragment_like<float>(sb);
    copy(sb, b);
    Tensor bh = make_fragment_like<tfloat32_t>(b), bl = make_fragment_like<tfloat32_t>(b);
    split(b, bh, bl);
    gemm_3x<FRESH>(big, small, ah, al, bh, bl);
}

// big/small += A B with A already split in registers and B read from shared memory
template <bool FRESH = false, class AccB, class AccS, class AH, class AL, class TB>
CUTE_DEVICE void mma_reg(AccB& big, AccS& small, AH const& ah, AL const& al, TB const& sb)
{
    Tensor b = make_fragment_like<float>(sb);
    copy(sb, b);
    Tensor bh = make_fragment_like<tfloat32_t>(b), bl = make_fragment_like<tfloat32_t>(b);
    split(b, bh, bl);
    gemm_3x<FRESH>(big, small, ah, al, bh, bl);
}

// an accumulator's registers in the A operand's value order: swap the two value modes
template <class T>
CUTE_DEVICE auto as_a(T&& acc)
{
    auto l = acc.layout();
    return make_tensor(acc.data(), make_layout(make_layout(get<0, 1>(l), get<0, 0>(l)), get<1>(l), get<2>(l)));
}

// VG: V's fragments are read from global (L1) every tile instead of smem, which frees smem for a second block per SM
template <int D, int BC, int NBUF, bool VG, bool SPARSE>
__global__ void __launch_bounds__(THREADS)
bwd_r3tcb_kernel(const float* Q, const float* K, const float* V, const float* dO, const float* L, const float* Dv,
                 const int* k_ptr, const int* k_idx, float* dQ, float* dK, float* dV, int N, float scale)
{
    using S = Smem<D, BC, NBUF, VG>;
    constexpr int KS = S::KS, PER = MASK_BLOCK / BC;
    extern __shared__ __align__(16) float smem[];
    const float sl2 = scale * 1.4426950408889634f;
    const int key0 = blockIdx.x * BR;

    auto rowmajor = make_stride(Int<D>{}, _1{});
    Tensor gQ = local_tile(make_tensor(make_gmem_ptr(Q), make_shape(N, Int<D>{}), rowmajor),
                           Shape<Int<BC>, Int<D>>{}, make_coord(_, 0));                    // (BC, D, tile)
    Tensor gdO = local_tile(make_tensor(make_gmem_ptr(dO), make_shape(N, Int<D>{}), rowmajor),
                            Shape<Int<BC>, Int<D>>{}, make_coord(_, 0));
    Tensor gK = local_tile(make_tensor(make_gmem_ptr(K), make_shape(N, Int<D>{}), rowmajor),
                           Shape<Int<BR>, Int<D>>{}, make_coord(blockIdx.x, 0));          // (BR, D)
    Tensor gV = local_tile(make_tensor(make_gmem_ptr(V), make_shape(N, Int<D>{}), rowmajor),
                           Shape<Int<BR>, Int<D>>{}, make_coord(blockIdx.x, 0));

    float* tiles = smem + S::OWN;
    float* sdS_p = tiles + NBUF * S::TILE;
    Tensor sK = make_tensor(make_smem_ptr(smem), typename S::KV{});
    Tensor sV = make_tensor(make_smem_ptr(smem + BR * KS), typename S::KV{});
    Tensor sKt = make_tensor(make_smem_ptr(smem), typename S::Kt{});
    Tensor sQ = make_tensor(make_smem_ptr(tiles), typename S::Qt{});
    Tensor sdO = make_tensor(make_smem_ptr(tiles + BC * KS), typename S::Qt{});
    Tensor sQt = make_tensor(make_smem_ptr(tiles), typename S::QtT{});
    Tensor sdOt = make_tensor(make_smem_ptr(tiles + BC * KS), typename S::QtT{});
    Tensor sdS = make_tensor(make_smem_ptr(sdS_p), typename S::dS{});
    Tensor sdSc = make_tensor(make_smem_ptr(sdS_p), typename S::dSc{});

    // loads; rows past N are zero-filled (zero K/V rows add nothing to dQ, padded queries get p = 0)
    GmemCopy<D, THREADS> gcopy;
    auto tcopy = gcopy.get_thread_slice(threadIdx.x);
    {
        Tensor tKgK = tcopy.partition_S(gK);
        Tensor tKsK = tcopy.partition_D(sK);
        Tensor tKgV = tcopy.partition_S(gV);
        Tensor tKsV = tcopy.partition_D(sV);
        Tensor tKc = tcopy.partition_S(make_identity_tensor(Shape<Int<BR>, Int<D>>{}));
        CUTE_UNROLL
        for (int m = 0; m < size<1>(tKsK); ++m)
        {
            bool ok = key0 + get<0>(tKc(0, m, 0)) < N;
            copy(gcopy.with(ok), tKgK(_, m, _), tKsK(_, m, _));
            if (!VG)
                copy(gcopy.with(ok), tKgV(_, m, _), tKsV(_, m, _));
        }
    }
    Tensor tQgQ = tcopy.partition_S(gQ);
    Tensor tQsQ = tcopy.partition_D(sQ);
    Tensor tQgO = tcopy.partition_S(gdO);
    Tensor tQsO = tcopy.partition_D(sdO);
    Tensor tQc = tcopy.partition_S(make_identity_tensor(Shape<Int<BC>, Int<D>>{}));
    auto load_tile = [&](int j, int buf)
    {
        CUTE_UNROLL
        for (int m = 0; m < size<1>(tQsQ); ++m)
        {
            bool ok = j * BC + get<0>(tQc(0, m, 0)) < N;
            copy(gcopy.with(ok), tQgQ(_, m, _, j), tQsQ(_, m, _, buf));
            copy(gcopy.with(ok), tQgO(_, m, _, j), tQsO(_, m, _, buf));
        }
        if (threadIdx.x < BC)
        {
            int q = j * BC + threadIdx.x;
            float* ld = tiles + buf * S::TILE + 2 * BC * KS;
            ld[threadIdx.x] = q < N ? L[q] * 1.4426950408889634f : INFINITY;  // log2 units; padded: p = 0
            ld[BC + threadIdx.x] = q < N ? Dv[q] : 0.0f;
        }
    };

    Mma mma;
    auto tmma = mma.get_thread_slice(threadIdx.x);
    Tensor tSsK = tmma.partition_A(sK);    // (MMA, 1, D/8)
    Tensor tSsV = tmma.partition_A(sV);
    Tensor tSgV = tmma.partition_A(gV);
    Tensor tScV = tmma.partition_A(make_identity_tensor(Shape<Int<BR>, Int<D>>{}));
    Tensor tSsQ = tmma.partition_B(sQ);    // (MMA, BC/8, D/8, buf)
    Tensor tSsO = tmma.partition_B(sdO);
    Tensor tSc = tmma.partition_C(make_identity_tensor(Shape<Int<BR>, Int<BC>>{}));  // (key, query)
    Tensor tdSs = tmma.partition_C(sdSc);  // where this thread's dS values go
    Tensor tGsO = tmma.partition_B(sdOt);  // (MMA, 4, BC/8, D/32, buf)
    Tensor tGsQ = tmma.partition_B(sQt);
    Tensor tRsK = tmma.partition_A(sKt);   // (MMA, 1, BR/8, D/64)
    Tensor tRsS = tmma.partition_B(sdS);   // (MMA, BC/8, BR/8)
    Tensor tRc = tmma.partition_C(make_identity_tensor(Shape<_64, Int<BC>>{}));      // (d, query)

    Tensor dv = partition_fragment_C(mma, Shape<Int<BR>, Int<D>>{});  // (MMA, 1, D/8)
    Tensor dk = make_fragment_like(dv);
    clear(dv);
    clear(dk);

    // query tiles: all, or PER per kept mask block of this key column
    int t0 = 0, t1 = (N + BC - 1) / BC;
    if (SPARSE)
    {
        t0 = k_ptr[blockIdx.x] * PER;
        t1 = k_ptr[blockIdx.x + 1] * PER;
    }
    auto tile = [&](int t) { return SPARSE ? k_idx[t / PER] * PER + t % PER : t; };

    if (NBUF == 2 && t0 < t1)
        load_tile(tile(t0), 0);
    cp_async_fence();

    for (int t = t0; t < t1; ++t)
    {
        const int j = tile(t), buf = NBUF == 2 ? (t - t0) & 1 : 0;
        if (NBUF == 1)
        {
            load_tile(j, 0);
            cp_async_fence();
        }
        cp_async_wait<0>();
        __syncthreads();
        const float* ls = tiles + buf * S::TILE + 2 * BC * KS;
        const float* dvs = ls + BC;

        // S = K Q^T, dP = V dO^T
        Tensor s = partition_fragment_C(mma, Shape<Int<BR>, Int<BC>>{});  // (MMA, 1, BC/8)
        Tensor dp = make_fragment_like(s);
        {
            Tensor bs = make_fragment_like(s), ss = make_fragment_like(s);
            Tensor bp = make_fragment_like(s), sp = make_fragment_like(s);
            clear(bs);
            clear(ss);
            clear(bp);
            clear(sp);
            CUTE_UNROLL
            for (int k = 0; k < D / 8; ++k)
            {
                mma_smem(bs, ss, tSsK(_, _, k), tSsQ(_, _, k, buf));
                if constexpr (VG)
                {
                    // a row's two values are neighbours (PermK): one 64-bit load; rows past N read as zero
                    Tensor a = make_fragment_like<float>(tSgV(_, _, 0));
                    CUTE_UNROLL
                    for (int r = 0; r < 2; ++r)
                    {
                        float2 x = make_float2(0.0f, 0.0f);
                        if (key0 + get<0>(tScV(make_coord(r, 0), 0, k)) < N)
                            x = __ldg(reinterpret_cast<const float2*>(&tSgV(make_coord(r, 0), 0, k)));
                        a(make_coord(r, 0), 0) = x.x;
                        a(make_coord(r, 1), 0) = x.y;
                    }
                    Tensor ah = make_fragment_like<tfloat32_t>(a), al = make_fragment_like<tfloat32_t>(a);
                    split(a, ah, al);
                    mma_reg<true>(bp, sp, ah, al, tSsO(_, _, k, buf));
                }
                else
                    mma_smem<true>(bp, sp, tSsV(_, _, k), tSsO(_, _, k, buf));
            }
            CUTE_UNROLL
            for (int i = 0; i < size(s); ++i)
            {
                s(i) = bs(i) + ss(i);
                dp(i) = bp(i) + sp(i);
            }
        }
        // the next tile loads into the other buffer (last read in tile t - 1) under the rest of this one
        if (NBUF == 2)
        {
            if (t + 1 < t1)
                load_tile(tile(t + 1), buf ^ 1);
            cp_async_fence();
        }

        // p and ds in place; ds also goes to smem for dQ
        CUTE_UNROLL
        for (int i = 0; i < size(s); ++i)
        {
            int c = get<1>(tSc(i));
            float p = ex2(s(i) * sl2 - ls[c]);
            s(i) = p;
            dp(i) = p * (dp(i) - dvs[c]);
            tdSs(i) = dp(i);
        }

        // dV += P dO, then dK += dS Q, 32 output columns at a time (one product at a time keeps d = 128 in registers)
        auto product = [&](auto& total, auto& acc, auto const& tB)
        {
            Tensor a = as_a(acc);
            Tensor ah = make_fragment_like<tfloat32_t>(a), al = make_fragment_like<tfloat32_t>(a);
            split(a, ah, al);
            CUTE_UNROLL
            for (int h = 0; h < D / 32; ++h)
            {
                Tensor big = partition_fragment_C(mma, Shape<Int<BR>, _32>{});  // (MMA, 1, 4)
                Tensor small = make_fragment_like(big);
                clear(big);
                clear(small);
                CUTE_UNROLL
                for (int k = 0; k < BC / 8; ++k)
                    mma_reg(big, small, ah(_, _, k), al(_, _, k), tB(_, _, k, h, buf));
                CUTE_UNROLL
                for (int u = 0; u < 4; ++u)
                    CUTE_UNROLL
                    for (int i = 0; i < size<0>(total); ++i)
                        total(i, 0, 4 * h + u) += big(i, 0, u) + small(i, 0, u);
            }
        };
        product(dv, s, tGsO);
        product(dk, dp, tGsQ);
        __syncthreads();  // dS^T complete

        // dQ^T = K^T dS^T, 64 rows of d at a time, added to dQ (other key blocks add theirs)
        CUTE_UNROLL
        for (int g = 0; g < D / 64; ++g)
        {
            Tensor bq = partition_fragment_C(mma, Shape<_64, Int<BC>>{});  // (MMA, 1, BC/8)
            Tensor sq = make_fragment_like(bq);
            clear(bq);
            clear(sq);
            CUTE_UNROLL
            for (int k = 0; k < BR / 8; ++k)
                mma_smem(bq, sq, tRsK(_, _, k, g), tRsS(_, _, k));
            CUTE_UNROLL
            for (int i = 0; i < size(bq); ++i)
            {
                int q = j * BC + get<1>(tRc(i));
                if (q < N)
                    atomicAdd(dQ + (size_t)q * D + g * 64 + get<0>(tRc(i)), scale * (bq(i) + sq(i)));
            }
        }
        __syncthreads();  // done with this buffer and with dS^T
    }

    Tensor gdK = local_tile(make_tensor(make_gmem_ptr(dK), make_shape(N, Int<D>{}), rowmajor),
                            Shape<Int<BR>, Int<D>>{}, make_coord(blockIdx.x, 0));
    Tensor gdV = local_tile(make_tensor(make_gmem_ptr(dV), make_shape(N, Int<D>{}), rowmajor),
                            Shape<Int<BR>, Int<D>>{}, make_coord(blockIdx.x, 0));
    Tensor tgK = tmma.partition_C(gdK);
    Tensor tgV = tmma.partition_C(gdV);
    Tensor tc = tmma.partition_C(make_identity_tensor(Shape<Int<BR>, Int<D>>{}));
    CUTE_UNROLL
    for (int i = 0; i < size(dk); ++i)
        if (key0 + get<0>(tc(i)) < N)
        {
            tgK(i) = scale * dk(i);
            tgV(i) = dv(i);
        }
}

template <int D, int BC, int NBUF, bool VG, bool SPARSE>
void launch(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, const at::Tensor& lse,
            const at::Tensor& dout, const at::Tensor& Dv, const int* k_ptr, const int* k_idx, at::Tensor& dq,
            at::Tensor& dk, at::Tensor& dv)
{
    const int N = (int)q.size(0);
    auto kernel = bwd_r3tcb_kernel<D, BC, NBUF, VG, SPARSE>;
    constexpr int smem = (int)Smem<D, BC, NBUF, VG>::bytes;
    FA_ALLOW_SMEM(kernel, smem);
    kernel<<<cdiv(N, BR), THREADS, smem, cur_stream()>>>(
        q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(), dout.data_ptr<float>(), lse.data_ptr<float>(),
        Dv.data_ptr<float>(), k_ptr, k_idx, dq.data_ptr<float>(), dk.data_ptr<float>(), dv.data_ptr<float>(), N,
        1.0f / sqrtf((float)D));
    CUDA_CHECK(cudaGetLastError());
}

// d = 64: 32-query tiles, V from global: 46 KB of smem, two blocks per SM. d = 128: 16-query tiles, one buffer.
// RTX 2000 Ada, N = 16384, these were the best of the variants tried (within ~1 ms of each other at d = 64): double-
// buffered tiles, 64-query tiles, 8- or 16-query tiles at d = 128, K also from global, and Q/dO/dS split once into
// hi/lo planes in smem (slower: twice the smem reads). For scale: 5 products to fwd_cute's 2, and d = 64 takes ~3x
// fwd_cute's time (d = 128: ~3.5x).
template <int D, bool SPARSE>
void run(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, const at::Tensor& lse, const at::Tensor& dout,
         const at::Tensor& Dv, const int* k_ptr, const int* k_idx, at::Tensor& dq, at::Tensor& dk, at::Tensor& dv)
{
    if constexpr (D == 64)
        launch<64, 32, 1, true, SPARSE>(q, k, v, lse, dout, Dv, k_ptr, k_idx, dq, dk, dv);
    else
        launch<128, 16, 1, false, SPARSE>(q, k, v, lse, dout, Dv, k_ptr, k_idx, dq, dk, dv);
}
}  // namespace r3tcb

// same contract as bwd() in bwd_v4.cu
std::vector<at::Tensor> bwd_cute(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
                                 const at::Tensor& o, const at::Tensor& lse, const at::Tensor& dout,
                                 const OptT& q_ptr, const OptT& q_idx, const OptT& k_ptr, const OptT& k_idx)
{
    TORCH_CHECK(q.dim() == 2, "q must have shape (N, d)");
    const int64_t N = q.size(0), d = q.size(1);
    TORCH_CHECK(d == 64 || d == 128, "head dim must be 64 or 128, got ", d);
    fa::check_mat(q, "q", N, d); fa::check_mat(k, "k", N, d); fa::check_mat(v, "v", N, d);
    fa::check_mat(o, "o", N, d); fa::check_mat(dout, "dout", N, d);
    TORCH_CHECK(lse.is_cuda() && lse.scalar_type() == at::kFloat && lse.is_contiguous() && lse.dim() == 1 && lse.size(0) == N,
                "lse must be a contiguous fp32 CUDA tensor of shape (N,)");
    for (const at::Tensor* t : {&q, &k, &v, &dout})
        TORCH_CHECK(reinterpret_cast<uintptr_t>(t->data_ptr()) % 16 == 0, "bwd_cute: q, k, v, dout must be 16-byte aligned");
    const int n_lists = q_ptr.has_value() + q_idx.has_value() + k_ptr.has_value() + k_idx.has_value();
    TORCH_CHECK(n_lists == 0 || n_lists == 4, "block-sparse backward needs all of q_ptr, q_idx, k_ptr, k_idx");
    if (n_lists) {
        const int64_t nB = (N + fa::MASK_BLOCK - 1) / fa::MASK_BLOCK;
        fa::check_block_list(*q_ptr, *q_idx, nB);
        fa::check_block_list(*k_ptr, *k_idx, nB);
    }

    auto dq = at::zeros_like(q);  // accumulated with atomicAdd; rows kept by nobody stay 0
    auto dk = at::empty_like(k), dv = at::empty_like(v);
    if (N == 0) return {dq, dk, dv};
    const int* kp = n_lists ? k_ptr->data_ptr<int>() : nullptr;
    const int* ki = n_lists ? k_idx->data_ptr<int>() : nullptr;
    if (d == 64) {
        auto Dv = fa::rowdot<64>(dout, o);
        if (kp) r3tcb::run<64, true>(q, k, v, lse, dout, Dv, kp, ki, dq, dk, dv);
        else    r3tcb::run<64, false>(q, k, v, lse, dout, Dv, kp, ki, dq, dk, dv);
    } else {
        auto Dv = fa::rowdot<128>(dout, o);
        if (kp) r3tcb::run<128, true>(q, k, v, lse, dout, Dv, kp, ki, dq, dk, dv);
        else    r3tcb::run<128, false>(q, k, v, lse, dout, Dv, kp, ki, dq, dk, dv);
    }
    return {dq, dk, dv};
}
