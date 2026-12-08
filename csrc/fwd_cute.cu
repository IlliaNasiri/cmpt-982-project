// K5_CuTe (course repo name "r3tc"): tensor-core FlashAttention forward written with CuTe, the tensor/layout
// library inside CUTLASS that FlashAttention-2/3 are written in. 3xTF32 (FP32 accuracy and range): every FP32
// value is split into a TF32 big and small part and each product is big*big + big*small + small*big. The tiles,
// the cp.async copies and the tensor-core MMAs are CuTe objects. Optimizations on top of K4 (fwd_k4_ablate.cu
// switches them off one at a time): cp.async double buffering, Q kept in registers (d = 64), split-KV for
// short sequences, padded K/V rows.
// Block-sparse: the same kernel with SPARSE = true visits only the kept key tiles. With 4 warps a block is exactly
// one 64-row mask row (key_tiles in util.cuh); with 8 warps it is two mask rows and walks the union of their kept
// blocks (PairTiles), each warp skipping the tiles its row does not keep.
#include "util.cuh"    // CUDA_CHECK, cdiv, key_tiles, split-KV (r3x_pick_splits, r3x_combine_kernel)
#include "common.cuh"     // fa::check_mat, fa::check_block_list
#include "flash_attn.h"

#include <cute/tensor.hpp>
#include <climits>

namespace r3tc
{
using namespace cute;

constexpr int WARPS = 8, ROWS = 16 * WARPS, THREADS = 32 * WARPS;  // dense; sparse uses 4 warps

// 8 warps stacked along the query rows, each MMA 16x8x8 in TF32. PermK reorders the 8 k-indices of every MMA
// (k = t -> 2t, t + 4 -> 2t + 1). The sums do not change, but each thread's two A (and B) values in a row
// become neighbours in memory, and S's accumulator holds exactly the keys of P's A operand.
using PermK = Layout<Shape<_4, _2>, Stride<_2, _1>>;
template <int W>
using TiledMma = decltype(make_tiled_mma(SM80_16x8x8_F32TF32TF32F32_TN{}, Layout<Shape<Int<W>, _1, _1>>{},
                                         Tile<Int<16 * W>, _8, PermK>{}));

template <int Bc, int D>
struct Smem
{
    // two buffers of [K tile | V tile]; rows padded (D + 8, D + 4) so the fragment reads have no bank conflicts
    static constexpr int TILE = Bc * (D + 8) + Bc * (D + 4);
    using K = Layout<Shape<Int<Bc>, Int<D>, _2>, Stride<Int<D + 8>, _1, Int<TILE>>>;      // (key, d, buffer)
    using V = Layout<Shape<Int<Bc>, Int<D>, _2>, Stride<Int<D + 4>, _1, Int<TILE>>>;      // (key, d, buffer)
    // P V runs over 32 output columns at a time: (col, key, group, buffer)
    using Vg = Layout<Shape<_32, Int<Bc>, Int<D / 32>, _2>, Stride<_1, Int<D + 4>, _32, Int<TILE>>>;
    static constexpr size_t bytes = 2 * TILE * sizeof(float);
};

// global -> shared tile copy: 16-byte cp.async per thread, D / 4 threads per row; false = zero-fill
template <int D, int NTH>
using GmemCopy = decltype(make_tiled_copy(Copy_Atom<SM80_CP_ASYNC_CACHEGLOBAL_ZFILL<uint128_t>, float>{},
                                          Layout<Shape<Int<NTH / (D / 4)>, Int<D / 4>>, Stride<Int<D / 4>, _1>>{},
                                          Layout<Shape<_1, _4>>{}));

// x = hi + lo in TF32 (low 13 mantissa bits zero); hi rounded to nearest, lo is the exact rest truncated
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

// 3xTF32: big += a_hi b_hi, small += a_lo b_hi + a_hi b_lo. The small terms have their own accumulator so they
// are not rounded away against the big one
template <class Mma, class AccB, class AccS, class AH, class AL, class BH, class BL>
CUTE_DEVICE void gemm_3x(AccB& big, AccS& small, AH const& ah, AL const& al, BH const& bh, BL const& bl)
{
    Mma mma;
    gemm(mma, small, al, bh, small);
    gemm(mma, big, ah, bh, big);
    gemm(mma, small, ah, bl, small);
}

// an MMA accumulator (value = (col, row), MMA_M, MMA_N) viewed as (rows, cols), as FlashAttention-2 does
template <class T>
CUTE_DEVICE auto rowcol(T&& acc)
{
    auto l = acc.layout();
    return make_tensor(acc.data(), make_layout(make_layout(get<0, 1>(l), get<1>(l)), make_layout(get<0, 0>(l), get<2>(l))));
}

// a row of an accumulator is spread over the 4 threads of a quad
CUTE_DEVICE float quad_max(float x)
{
    x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, 1));
    return fmaxf(x, __shfl_xor_sync(0xffffffff, x, 2));
}

CUTE_DEVICE float quad_sum(float x)
{
    x += __shfl_xor_sync(0xffffffff, x, 1);
    return x + __shfl_xor_sync(0xffffffff, x, 2);
}

// key tiles of an 8-warp sparse block = mask rows r0 = 2b (warps 0-3) and r1 = 2b + 1 (warps 4-7): the union of
// the two ascending CSR lists, merged on the fly. Every thread walks it the same way, so the loop stays uniform.
// The current tile is blk * PER + sub; in0 / in1 say whether r0 / r1 keep blk
template <int Bc>
struct PairTiles
{
    static constexpr int PER = MASK_BLOCK / Bc;
    const int* idx;
    int a, ea, b, eb;  // positions in r0's and r1's lists
    int last, nlast;   // last mask block, its tiles that hold keys < N
    int blk, sub, nsub;
    bool in0, in1;

    __device__ __forceinline__ PairTiles(int N, int pair, const int* q_ptr, const int* kv_idx) : idx(kv_idx)
    {
        int nrows = (N + MASK_BLOCK - 1) / MASK_BLOCK;
        int r0 = 2 * pair, r1 = 2 * pair + 1;
        a = q_ptr[r0];
        ea = q_ptr[r0 + 1];
        b = r1 < nrows ? q_ptr[r1] : 0;  // odd number of mask rows: the last block has no r1
        eb = r1 < nrows ? q_ptr[r1 + 1] : 0;
        last = nrows - 1;
        nlast = (N - last * MASK_BLOCK + Bc - 1) / Bc;  // tiles past N have no valid key: dropped, as in key_tiles
        if (!done())
            pick();
    }
    __device__ __forceinline__ bool done() const { return a >= ea && b >= eb; }
    __device__ __forceinline__ int tile() const { return blk * PER + sub; }
    __device__ __forceinline__ void pick()
    {
        int x = a < ea ? idx[a] : INT_MAX, y = b < eb ? idx[b] : INT_MAX;
        blk = min(x, y);
        in0 = x == blk;
        in1 = y == blk;
        sub = 0;
        nsub = blk == last ? nlast : PER;
    }
    __device__ __forceinline__ void next()
    {
        if (++sub < nsub)
            return;
        a += in0;
        b += in1;
        if (!done())
            pick();
    }
};

// QREG: Q fragments stay in registers for the whole key loop (d = 64); else they are read from L1 every tile.
// SPLIT: write unnormalized O, m (log2 units) and l to the split-KV workspace for r3x_combine_kernel
// SPARSE: q_ptr/kv_idx is the CSR block mask; a block (16 W rows) is one mask row (W = 4) or two (W = 8)
template <int W, int Bc, int D, bool QREG, bool SPLIT, bool SPARSE>
__global__ void __launch_bounds__(32 * W)
fwd_r3tc_kernel(const float* Q, const float* K, const float* V, float* O, float* L, int N, float scale,
                const int* q_ptr, const int* kv_idx, int heavy_first)
{
    constexpr int ROWS = 16 * W, THREADS = 32 * W;
    constexpr bool PAIR = SPARSE && W == 8;
    static_assert(!SPARSE || ROWS == MASK_BLOCK || PAIR, "sparse blocks are one or two mask rows");
    using Mma = TiledMma<W>;
    using S = Smem<Bc, D>;
    extern __shared__ float smem[];
    float sl2 = scale * 1.4426950408889634f;  // exp(scale * x) = 2^(sl2 * x)
    // sparse, heavy_first: launch the last mask rows first (under a causal mask they keep the most blocks), so the
    // longest blocks start in the first wave instead of forming a tail at the end; 0 = natural order
    int qblk = SPARSE && heavy_first ? gridDim.x - 1 - blockIdx.x : blockIdx.x;
    int row0 = qblk * ROWS;

    auto rowmajor = make_stride(Int<D>{}, _1{});
    Tensor gQ = local_tile(make_tensor(make_gmem_ptr(Q), make_shape(N, Int<D>{}), rowmajor),
                           Shape<Int<ROWS>, Int<D>>{}, make_coord(qblk, 0));  // (ROWS, D)
    Tensor gK = local_tile(make_tensor(make_gmem_ptr(K), make_shape(N, Int<D>{}), rowmajor),
                           Shape<Int<Bc>, Int<D>>{}, make_coord(_, 0));             // (Bc, D, tile)
    Tensor gV = local_tile(make_tensor(make_gmem_ptr(V), make_shape(N, Int<D>{}), rowmajor),
                           Shape<Int<Bc>, Int<D>>{}, make_coord(_, 0));
    Tensor sK = make_tensor(make_smem_ptr(smem), typename S::K{});
    Tensor sV = make_tensor(make_smem_ptr(smem + Bc * (D + 8)), typename S::V{});
    Tensor sVg = make_tensor(make_smem_ptr(smem + Bc * (D + 8)), typename S::Vg{});

    // K/V tile loads; rows past N are zero-filled
    GmemCopy<D, THREADS> gcopy;
    auto tcopy = gcopy.get_thread_slice(threadIdx.x);
    Tensor tKgK = tcopy.partition_S(gK);
    Tensor tKsK = tcopy.partition_D(sK);
    Tensor tVgV = tcopy.partition_S(gV);
    Tensor tVsV = tcopy.partition_D(sV);
    Tensor tKc = tcopy.partition_S(make_identity_tensor(Shape<Int<Bc>, Int<D>>{}));
    auto load_kv = [&](int j, int buf)
    {
        CUTE_UNROLL
        for (int m = 0; m < size<1>(tKsK); ++m)
        {
            bool ok = j * Bc + get<0>(tKc(0, m, 0)) < N;
            copy(gcopy.with(ok), tKgK(_, m, _, j), tKsK(_, m, _, buf));
            copy(gcopy.with(ok), tVgV(_, m, _, j), tVsV(_, m, _, buf));
        }
    };

    Mma mma;
    auto tmma = mma.get_thread_slice(threadIdx.x);
    // S = Q K^T: A = Q (ROWS, D), B = K tile (Bc, D)
    Tensor tSgQ = tmma.partition_A(gQ);                                               // (MMA, 1, D/8)
    Tensor tScQ = tmma.partition_A(make_identity_tensor(Shape<Int<ROWS>, Int<D>>{}));
    Tensor tSsK = tmma.partition_B(sK);                                               // (MMA, Bc/8, D/8, buf)
    Tensor tSrS = partition_fragment_C(mma, Shape<Int<ROWS>, Int<Bc>>{});            // (MMA, 1, Bc/8)
    Tensor tScS = tmma.partition_C(make_identity_tensor(Shape<Int<ROWS>, Int<Bc>>{}));
    // O += P V: A = P (ROWS, Bc), B = V^T (32 output columns, Bc) per group
    Tensor tOsV = tmma.partition_B(sVg);                                              // (MMA, 4, Bc/8, D/32, buf)
    Tensor tOrO = partition_fragment_C(mma, Shape<Int<ROWS>, Int<D>>{});             // (MMA, 1, D/8)
    Tensor tOcO = tmma.partition_C(make_identity_tensor(Shape<Int<ROWS>, Int<D>>{}));

    // Q fragment of k-step k; rows past N read as zero. The two values of a row are neighbours in memory
    // (PermK), so each row is one 64-bit load through the read-only cache
    auto load_q = [&](auto&& rq, int k)
    {
        CUTE_UNROLL
        for (int r = 0; r < 2; ++r)
        {
            float2 x = make_float2(0.0f, 0.0f);
            if (row0 + get<0>(tScQ(make_coord(r, 0), 0, k)) < N)
                x = __ldg(reinterpret_cast<const float2*>(&tSgQ(make_coord(r, 0), 0, k)));
            rq(make_coord(r, 0), 0) = x.x;
            rq(make_coord(r, 1), 0) = x.y;
        }
    };
    Tensor rQ = make_fragment_like<float>(tSgQ);  // (MMA, 1, D/8); unused (optimized away) when !QREG
    if (QREG)
    {
        CUTE_UNROLL
        for (int k = 0; k < D / 8; ++k)
            load_q(rQ(_, _, k), k);
    }

    clear(tOrO);
    Tensor m = make_tensor<float>(Shape<_2>{});  // per thread: rows g and g + 8 of its warp
    Tensor l = make_tensor<float>(Shape<_2>{});
    fill(m, -INFINITY);
    clear(l);

    // one key tile j from buffer buf; nxt (-1 = none) is prefetched into the other buffer. mine = false: this
    // warp's rows do not keep the tile (8-warp sparse), it only does its share of the loads and the barriers
    auto step = [&](int j, int buf, int nxt, bool mine)
    {
        cp_async_wait<0>();
        __syncthreads();
        if (mine)
        {
            // S = Q K^T, one 8-wide k-step of d at a time
            Tensor big = make_fragment_like(tSrS), small = make_fragment_like(tSrS);
            clear(big);
            clear(small);
            CUTE_UNROLL
            for (int k = 0; k < D / 8; ++k)
            {
                Tensor a = make_fragment_like<float>(tSgQ(_, _, 0));
                if (QREG)
                    copy(rQ(_, _, k), a);
                else
                    load_q(a, k);
                Tensor ah = make_fragment_like<tfloat32_t>(a), al = make_fragment_like<tfloat32_t>(a);
                split(a, ah, al);
                Tensor b = make_fragment_like<float>(tSsK(_, _, k, buf));
                copy(tSsK(_, _, k, buf), b);
                Tensor bh = make_fragment_like<tfloat32_t>(b), bl = make_fragment_like<tfloat32_t>(b);
                split(b, bh, bl);
                gemm_3x<Mma>(big, small, ah, al, bh, bl);
            }
            CUTE_UNROLL
            for (int i = 0; i < size(tSrS); ++i)
                tSrS(i) = big(i) + small(i);
        }

        // the next tile goes to the other buffer (last read in tile j - 1) and loads under the softmax and P V
        if (nxt >= 0)
            load_kv(nxt, buf ^ 1);
        cp_async_fence();
        if (mine)
        {
            // online softmax on (row, key) views of S and O
            Tensor s = rowcol(tSrS);
            Tensor sc = rowcol(tScS);
            Tensor o = rowcol(tOrO);
            if ((j + 1) * Bc > N)
            {
                CUTE_UNROLL
                for (int i = 0; i < size(s); ++i)
                    if (j * Bc + get<1>(sc(i)) >= N)
                        s(i) = -INFINITY;
            }
            float mx[2], ms[2];
            CUTE_UNROLL
            for (int r = 0; r < 2; ++r)
            {
                mx[r] = m(r);
                CUTE_UNROLL
                for (int c = 0; c < size<1>(s); ++c)
                    mx[r] = fmaxf(mx[r], s(r, c));
            }
            CUTE_UNROLL
            for (int r = 0; r < 2; ++r)
            {
                mx[r] = quad_max(mx[r]);
                float a = ex2((m(r) - mx[r]) * sl2);
                l(r) *= a;
                CUTE_UNROLL
                for (int c = 0; c < size<1>(o); ++c)
                    o(r, c) *= a;
                m(r) = mx[r];
                ms[r] = mx[r] * sl2;
            }
            CUTE_UNROLL
            for (int c = 0; c < size<1>(s); c += 2)
                CUTE_UNROLL
                for (int r = 0; r < 2; ++r)
                {
                    s(r, c) = ex2(s(r, c) * sl2 - ms[r]);
                    s(r, c + 1) = ex2(s(r, c + 1) * sl2 - ms[r]);
                    l(r) += s(r, c) + s(r, c + 1);
                }

            // P = S's registers viewed in the A operand's value order (rows, keys): swap the two value modes
            auto ls = tSrS.layout();
            Tensor p = make_tensor(tSrS.data(), make_layout(make_layout(get<0, 1>(ls), get<0, 0>(ls)), get<1>(ls), get<2>(ls)));
            Tensor ph = make_fragment_like<tfloat32_t>(p), pl = make_fragment_like<tfloat32_t>(p);
            split(p, ph, pl);

            // O += P V, 32 output columns at a time. Each tile's product starts from zero and is added to O in FP32:
            // the tensor core truncates as it accumulates, so one running sum over all keys loses accuracy
            CUTE_UNROLL
            for (int h = 0; h < D / 32; ++h)
            {
                Tensor big_o = partition_fragment_C(mma, Shape<Int<ROWS>, _32>{});  // (MMA, 1, 4)
                Tensor small_o = make_fragment_like(big_o);
                clear(big_o);
                clear(small_o);
                CUTE_UNROLL
                for (int k = 0; k < Bc / 8; ++k)
                {
                    Tensor b = make_fragment_like<float>(tOsV(_, _, k, h, buf));
                    copy(tOsV(_, _, k, h, buf), b);
                    Tensor bh = make_fragment_like<tfloat32_t>(b), bl = make_fragment_like<tfloat32_t>(b);
                    split(b, bh, bl);
                    gemm_3x<Mma>(big_o, small_o, ph(_, _, k), pl(_, _, k), bh, bl);
                }
                CUTE_UNROLL
                for (int u = 0; u < 4; ++u)
                    CUTE_UNROLL
                    for (int i = 0; i < size<0>(tOrO); ++i)
                        tOrO(i, 0, 4 * h + u) += big_o(i, 0, u) + small_o(i, 0, u);
            }
        }
        __syncthreads();  // every warp is done with this buffer before it is refilled
    };

    if constexpr (PAIR)
    {
        PairTiles<Bc> pt(N, qblk, q_ptr, kv_idx);
        bool hi = threadIdx.x >= 4 * 32;  // warps 4-7: mask row r1
        if (!pt.done())
            load_kv(pt.tile(), 0);
        cp_async_fence();
        for (int it = 0; !pt.done(); ++it)
        {
            int j = pt.tile();
            bool mine = hi ? pt.in1 : pt.in0;
            pt.next();
            step(j, it & 1, pt.done() ? -1 : pt.tile(), mine);
        }
    }
    else
    {
        // key tiles of this block: all of them or the kept ones; with split-KV the blockIdx.y-th slice of those
        auto kt = key_tiles<SPLIT, SPARSE, Bc>(N, qblk, q_ptr, kv_idx);
        if (kt.beg < kt.end)
            load_kv(kt.tile(kt.beg), 0);
        cp_async_fence();
        for (int i = kt.beg; i < kt.end; ++i)
            step(kt.tile(i), (i - kt.beg) & 1, i + 1 < kt.end ? kt.tile(i + 1) : -1, true);
    }

    // O = acc / l and L = ln(sum exp(scale * s)); with split-KV the unnormalized pieces go to the workspace
    float* Op = SPLIT ? O + (size_t)blockIdx.y * N * D : O;
    Tensor gO = local_tile(make_tensor(make_gmem_ptr(Op), make_shape(N, Int<D>{}), rowmajor),
                           Shape<Int<ROWS>, Int<D>>{}, make_coord(qblk, 0));
    Tensor o = rowcol(tOrO);
    Tensor oc = rowcol(tOcO);
    Tensor og = rowcol(tmma.partition_C(gO));
    CUTE_UNROLL
    for (int r = 0; r < 2; ++r)
    {
        l(r) = quad_sum(l(r));
        // l = 0 only for a row with no kept key (masks.check rules it out): o = 0, L = -inf
        float inv = SPLIT ? 1.0f : (l(r) > 0.0f ? 1.0f / l(r) : 0.0f);
        int row = row0 + get<0>(oc(r, 0));
        if (row >= N)
            continue;
        CUTE_UNROLL
        for (int c = 0; c < size<1>(o); c += 2)  // columns c, c + 1 are neighbours: one 64-bit store
            *reinterpret_cast<float2*>(&og(r, c)) = make_float2(o(r, c) * inv, o(r, c + 1) * inv);
        if (get<1>(oc(r, 0)) != 0)  // the thread that holds column 0 of the row writes its m, l or L
            continue;
        float mm = m(r) * sl2;
        if (SPLIT)
        {
            float* Mp = O + (size_t)gridDim.y * N * D + (size_t)blockIdx.y * N;
            Mp[row] = mm;
            Mp[(size_t)gridDim.y * N + row] = l(r);
        }
        else
            L[row] = (mm + log2f(l(r))) * 0.6931471805599453f;
    }
}

// d = 64: Bc = 64, Q in registers. d = 128: Bc = 32, Q from L1 every tile (registers run out)
// SPARSE: q_ptr/kv_idx (device) is the CSR block mask, nullptr for dense
template <int W, int Bc, int D, bool QREG, bool SPARSE>
void launch(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor o, torch::Tensor L,
            const int* q_ptr = nullptr, const int* kv_idx = nullptr, int n_kept = 0, int heavy_first = 1)
{
    constexpr int ROWS = 16 * W, THREADS = 32 * W;
    auto k1 = fwd_r3tc_kernel<W, Bc, D, QREG, false, SPARSE>;
    auto ks = fwd_r3tc_kernel<W, Bc, D, QREG, true, SPARSE>;
    constexpr size_t smem = Smem<Bc, D>::bytes;
    static int resident = 0;  // blocks resident on the whole GPU
    if (!resident)
    {
        CUDA_CHECK(cudaFuncSetAttribute(k1, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
        CUDA_CHECK(cudaFuncSetAttribute(ks, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
        int b = 0, dev = 0, sms = 0;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b, ks, THREADS, smem));
        CUDA_CHECK(cudaGetDevice(&dev));
        CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
        resident = std::max(1, b * sms);
    }
    int N = q.size(0);
    int qb = cdiv(N, ROWS);
    // key tiles per block: all of them, or for sparse the mean number of kept tiles per mask row
    int nt = SPARSE ? std::max(1, cdiv(n_kept * (MASK_BLOCK / Bc), qb)) : cdiv(N, Bc);
    // 8-warp sparse: no split-KV (the dispatch only picks it when there are enough blocks)
    int s = SPARSE && W == 8 ? 1 : r3x_pick_splits(qb, nt, resident);
    if (!SPARSE)
        s = cdiv(nt, cdiv(nt, s));  // every split gets at least one key tile
    const float* Qp = q.data_ptr<float>();
    const float* Kp = k.data_ptr<float>();
    const float* Vp = v.data_ptr<float>();
    float scale = 1.0f / sqrtf((float)D);
    if (s == 1)
    {
        k1<<<qb, THREADS, smem, cur_stream()>>>(Qp, Kp, Vp, o.data_ptr<float>(), L.data_ptr<float>(), N, scale,
                                                q_ptr, kv_idx, heavy_first);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    auto ws = torch::empty({(int64_t)s * N * (D + 2)}, o.options());
    ks<<<dim3(qb, s), THREADS, smem, cur_stream()>>>(Qp, Kp, Vp, ws.data_ptr<float>(), L.data_ptr<float>(), N, scale,
                                                     q_ptr, kv_idx, heavy_first);
    CUDA_CHECK(cudaGetLastError());
    r3x_combine_kernel<D><<<cdiv(N * D / 4, 256), 256, 0, cur_stream()>>>(ws.data_ptr<float>(), o.data_ptr<float>(),
                                                                          L.data_ptr<float>(), N, s);
    CUDA_CHECK(cudaGetLastError());
}
}  // namespace r3tc

// dense forward: 8 warps per block. d = 64: Bc = 64, Q in registers; d = 128: Bc = 32
static void r3tc_forward(at::Tensor q, at::Tensor k, at::Tensor v, at::Tensor o, at::Tensor L)
{
    if (q.size(1) == 64)
        r3tc::launch<r3tc::WARPS, 64, 64, true, false>(q, k, v, o, L);
    else
        r3tc::launch<r3tc::WARPS, 32, 128, false, false>(q, k, v, o, L);
}

// block-sparse forward. Bc = -1: 8 warps = two mask rows per block, with the dense tile configs (d = 64: Bc = 64,
// Q in registers; d = 128: Bc = 32). Bc = 16/32/64: 4 warps = one mask row per block with that key tile.
// Bc = 0 picks the default: 8 warps when pick_8warp says so, else 4 warps with the key tile from the work per row:
// d = 64: Bc = 32 (beats Bc = 64 on every mask of the Dec 7 sweep, by 6-23%). d = 128: Bc = 16 when the mask rows
// keep at most 96 blocks on average, else Bc = 32. Short CTAs gain more from Bc = 16's two CTAs per SM (34 KB of
// shared memory instead of 69 KB); long ones from Bc = 32's fewer, larger tiles. Dec 7 check (N = 4096, 8192, 16384,
// six masks): Bc = 16 is 3-12% faster up to 64 kept blocks per row, Bc = 32 is 2-8% faster from 128 on; the one
// miss is a 2-block window at N = 4096 (Bc = 32 is 6% faster on a 0.08 ms call). The two rules never overlap:
// pick_8warp needs at least 3/4 of all blocks kept.
//
// 8 warps lets each K/V tile serve 128 rows, but a warp idles on the tiles its mask row does not keep, so it only
// pays when adjacent rows share nearly all their blocks. RTX 2000 Ada, d = 128, 8 vs 4 warps: every block kept
// 0.93x (N = 8192), 0.95x (16384); random 90% 0.95x / 0.97x, random 75% 0.97x / 1.00x, random 50% 1.04x (16384),
// causal 0.95x (16384), random 10-25% and 2-block windows 1.03-1.10x. With half as many blocks it also has a
// longer last wave and no split-KV: 1.03x with every block kept at N = 12288 (5 waves of 96 blocks on 22 SMs vs 9
// of 192), 1.2x at N = 4096. At d = 64 it never wins (0.99x kept-all to 1.34x). Density cannot tell causal (wins)
// from random 50% (loses), so the default takes 8 warps only at density >= 3/4 and when its waves do not round up
// worse than 4 warps' (with ~5% to spare)
static bool pick_8warp(int N, int D, int n_kept)
{
    static int sms = 0;
    if (!sms)
    {
        int dev = 0;
        CUDA_CHECK(cudaGetDevice(&dev));
        CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    }
    int rows = cdiv(N, MASK_BLOCK), pairs = cdiv(rows, 2);
    // at d = 128 both configs fit one block per SM (68.6 KB of shared memory), so waves = blocks / SMs
    return D == 128 && pairs >= 2 * sms && 4LL * n_kept >= 3LL * rows * rows &&
           0.95f * 2 * cdiv(pairs, sms) <= cdiv(rows, sms);
}

static void sparse_r3tc_forward(at::Tensor q, at::Tensor k, at::Tensor v, const at::Tensor& q_ptr,
                                const at::Tensor& q_idx, at::Tensor o, at::Tensor L, int Bc, int hf)
{
    const int* qp = q_ptr.data_ptr<int>();
    const int* ki = q_idx.data_ptr<int>();
    int n = q_idx.size(0);
    int D = q.size(1);
    if (Bc == 0)
        Bc = pick_8warp(q.size(0), D, n) ? -1 : D == 128 && n <= 96 * cdiv(q.size(0), MASK_BLOCK) ? 16 : 32;
    if (Bc == -1)
    {
        if (D == 64)
            r3tc::launch<8, 64, 64, true, true>(q, k, v, o, L, qp, ki, n, hf);
        else
            r3tc::launch<8, 32, 128, false, true>(q, k, v, o, L, qp, ki, n, hf);
    }
    else if (D == 64)
    {
        if (Bc == 32)
            r3tc::launch<4, 32, 64, true, true>(q, k, v, o, L, qp, ki, n, hf);
        else if (Bc == 64)
            r3tc::launch<4, 64, 64, true, true>(q, k, v, o, L, qp, ki, n, hf);
        else
            TORCH_CHECK(false, "sparse fwd_cute at d = 64: Bc must be -1, 32 or 64");
    }
    else
    {
        if (Bc == 32)
            r3tc::launch<4, 32, 128, false, true>(q, k, v, o, L, qp, ki, n, hf);
        else if (Bc == 16)
            r3tc::launch<4, 16, 128, false, true>(q, k, v, o, L, qp, ki, n, hf);
        else
            TORCH_CHECK(false, "sparse fwd_cute at d = 128: Bc must be -1, 32 or 16");
    }
}

// returns {O, lse}, the same as fwd(); lse[i] = log sum_j exp(scale * q_i . k_j) over kept keys
std::vector<at::Tensor> fwd_cute(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
                                 const OptT& q_ptr, const OptT& q_idx, int64_t Bc, bool heavy_first)
{
    TORCH_CHECK(q.dim() == 2, "q must be 2-D (N, d)");
    const int64_t N = q.size(0), D = q.size(1);
    TORCH_CHECK(D == 64 || D == 128, "head dim must be 64 or 128, got ", D);
    fa::check_mat(q, "q", N, D); fa::check_mat(k, "k", N, D); fa::check_mat(v, "v", N, D);
    for (const at::Tensor* t : {&q, &k, &v})
        TORCH_CHECK(reinterpret_cast<uintptr_t>(t->data_ptr()) % 16 == 0, "fwd_cute: q, k, v must be 16-byte aligned");
    TORCH_CHECK(q_ptr.has_value() == q_idx.has_value(), "q_ptr and q_idx must be given together");
    if (q_ptr) fa::check_block_list(*q_ptr, *q_idx, (N + fa::MASK_BLOCK - 1) / fa::MASK_BLOCK);
    TORCH_CHECK(q_ptr || Bc == 0, "fwd_cute: Bc is a block-sparse option only");

    auto o = torch::empty_like(q);
    auto lse = torch::empty({N}, q.options());
    if (N == 0) return {o, lse};
    if (q_ptr) sparse_r3tc_forward(q, k, v, *q_ptr, *q_idx, o, lse, (int)Bc, heavy_first ? 1 : 0);
    else       r3tc_forward(q, k, v, o, lse);
    return {o, lse};
}
