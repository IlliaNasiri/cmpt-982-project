#ifndef K4NS
#define K4NS k4ns_default
#endif
// Benchmark-only: K4 -> K5_CuTe ablation builds of the dense tensor-core forward (fwd_cute.cu), compiled once
// per set of switches (bench/report_bench.py). Each switch turns one optimization off:
//   NO_PAD (K, V row strides D), SYNC_LOAD (no prefetch: load tile, wait, compute), NO_QREG (Q from L1 at d = 64),
//   NO_SPLITKV (one split), ONE_PRODUCT (only big += hi*hi: 1xTF32, not FP32-accurate)
// K4 = NO_PAD SYNC_LOAD NO_QREG NO_SPLITKV. With no switch the output is bit-identical to fwd_cute (dense).
// K4NS gives every build its own namespace: two extensions loaded in one process would otherwise share the
// template's static (cudaFuncSetAttribute would run only once).
#ifdef NO_PAD
#define KPADV 0
#define VPADV 0
#else
#define KPADV 8
#define VPADV 4
#endif
#ifdef NO_QREG
#define QREGV false
#else
#define QREGV true
#endif
#include "util.cuh"  // check_qkv, CUDA_CHECK, cdiv, split-KV (r3x_pick_splits, r3x_combine_kernel)

#include <cute/tensor.hpp>

namespace K4NS
{
using namespace cute;

constexpr int WARPS = 8, ROWS = 16 * WARPS, THREADS = 32 * WARPS;

// 8 warps stacked along the query rows, each MMA 16x8x8 in TF32. PermK reorders the 8 k-indices of every MMA
// (k = t -> 2t, t + 4 -> 2t + 1). The sums do not change, but each thread's two A (and B) values in a row
// become neighbours in memory, and S's accumulator holds exactly the keys of P's A operand.
using PermK = Layout<Shape<_4, _2>, Stride<_2, _1>>;
using TiledMma = decltype(make_tiled_mma(SM80_16x8x8_F32TF32TF32F32_TN{}, Layout<Shape<Int<WARPS>, _1, _1>>{},
                                         Tile<Int<ROWS>, _8, PermK>{}));

template <int Bc, int D>
struct Smem
{
    // two buffers of [K tile | V tile]; rows padded (D + KPADV, D + VPADV) so the fragment reads have no bank conflicts
    static constexpr int TILE = Bc * (D + KPADV) + Bc * (D + VPADV);
    using K = Layout<Shape<Int<Bc>, Int<D>, _2>, Stride<Int<D + KPADV>, _1, Int<TILE>>>;      // (key, d, buffer)
    using V = Layout<Shape<Int<Bc>, Int<D>, _2>, Stride<Int<D + VPADV>, _1, Int<TILE>>>;      // (key, d, buffer)
    // P V runs over 32 output columns at a time: (col, key, group, buffer)
    using Vg = Layout<Shape<_32, Int<Bc>, Int<D / 32>, _2>, Stride<_1, Int<D + VPADV>, _32, Int<TILE>>>;
    static constexpr size_t bytes = 2 * TILE * sizeof(float);
};

// global -> shared tile copy: 16-byte cp.async per thread, D / 4 threads per row; false = zero-fill
template <int D>
using GmemCopy = decltype(make_tiled_copy(Copy_Atom<SM80_CP_ASYNC_CACHEGLOBAL_ZFILL<uint128_t>, float>{},
                                          Layout<Shape<Int<THREADS / (D / 4)>, Int<D / 4>>, Stride<Int<D / 4>, _1>>{},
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
template <class AccB, class AccS, class AH, class AL, class BH, class BL>
CUTE_DEVICE void gemm_3x(AccB& big, AccS& small, AH const& ah, AL const& al, BH const& bh, BL const& bl)
{
    TiledMma mma;
#ifndef ONE_PRODUCT
    gemm(mma, small, al, bh, small);
#endif
    gemm(mma, big, ah, bh, big);
#ifndef ONE_PRODUCT
    gemm(mma, small, ah, bl, small);
#endif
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

// QREG: Q fragments stay in registers for the whole key loop (d = 64); else they are read from L1 every tile.
// SPLIT: write unnormalized O, m (log2 units) and l to the split-KV workspace for r3x_combine_kernel
template <int Bc, int D, bool QREG, bool SPLIT>
__global__ void __launch_bounds__(THREADS)
fwd_K4NS_kernel(const float* Q, const float* K, const float* V, float* O, float* L, int N, float scale)
{
    using S = Smem<Bc, D>;
    extern __shared__ float smem[];
    float sl2 = scale * 1.4426950408889634f;  // exp(scale * x) = 2^(sl2 * x)
    int row0 = blockIdx.x * ROWS;

    // key tiles of this block: all of them, or with split-KV the blockIdx.y-th slice
    int j0 = 0, j1 = (N + Bc - 1) / Bc;
    if (SPLIT)
    {
        int per = (j1 + gridDim.y - 1) / gridDim.y;
        j0 = blockIdx.y * per;
        j1 = min(j1, j0 + per);
    }

    auto rowmajor = make_stride(Int<D>{}, _1{});
    Tensor gQ = local_tile(make_tensor(make_gmem_ptr(Q), make_shape(N, Int<D>{}), rowmajor),
                           Shape<Int<ROWS>, Int<D>>{}, make_coord(blockIdx.x, 0));  // (ROWS, D)
    Tensor gK = local_tile(make_tensor(make_gmem_ptr(K), make_shape(N, Int<D>{}), rowmajor),
                           Shape<Int<Bc>, Int<D>>{}, make_coord(_, 0));             // (Bc, D, tile)
    Tensor gV = local_tile(make_tensor(make_gmem_ptr(V), make_shape(N, Int<D>{}), rowmajor),
                           Shape<Int<Bc>, Int<D>>{}, make_coord(_, 0));
    Tensor sK = make_tensor(make_smem_ptr(smem), typename S::K{});
    Tensor sV = make_tensor(make_smem_ptr(smem + Bc * (D + KPADV)), typename S::V{});
    Tensor sVg = make_tensor(make_smem_ptr(smem + Bc * (D + KPADV)), typename S::Vg{});

    // K/V tile loads; rows past N are zero-filled
    GmemCopy<D> gcopy;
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

    TiledMma mma;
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

    if (j0 < j1)
        load_kv(j0, 0);
    cp_async_fence();

    for (int j = j0; j < j1; ++j)
    {
        int buf = (j - j0) & 1;
#ifdef SYNC_LOAD
        if (j > j0)
            load_kv(j, buf);
        cp_async_fence();
#endif
        cp_async_wait<0>();
        __syncthreads();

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
            gemm_3x(big, small, ah, al, bh, bl);
        }
        CUTE_UNROLL
        for (int i = 0; i < size(tSrS); ++i)
            tSrS(i) = big(i) + small(i);

        // the next tile goes to the other buffer (last read in tile j - 1) and loads under the softmax and P V
#ifndef SYNC_LOAD
        if (j + 1 < j1)
            load_kv(j + 1, buf ^ 1);
        cp_async_fence();
#endif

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
                gemm_3x(big_o, small_o, ph(_, _, k), pl(_, _, k), bh, bl);
            }
            CUTE_UNROLL
            for (int u = 0; u < 4; ++u)
                CUTE_UNROLL
                for (int i = 0; i < size<0>(tOrO); ++i)
                    tOrO(i, 0, 4 * h + u) += big_o(i, 0, u) + small_o(i, 0, u);
        }
        __syncthreads();  // every warp is done with this buffer before it is refilled
    }

    // O = acc / l and L = ln(sum exp(scale * s)); with split-KV the unnormalized pieces go to the workspace
    float* Op = SPLIT ? O + (size_t)blockIdx.y * N * D : O;
    Tensor gO = local_tile(make_tensor(make_gmem_ptr(Op), make_shape(N, Int<D>{}), rowmajor),
                           Shape<Int<ROWS>, Int<D>>{}, make_coord(blockIdx.x, 0));
    Tensor o = rowcol(tOrO);
    Tensor oc = rowcol(tOcO);
    Tensor og = rowcol(tmma.partition_C(gO));
    CUTE_UNROLL
    for (int r = 0; r < 2; ++r)
    {
        l(r) = quad_sum(l(r));
        float inv = SPLIT ? 1.0f : 1.0f / l(r);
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
template <int Bc, int D, bool QREG>
void launch(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor o, torch::Tensor L)
{
    auto k1 = fwd_K4NS_kernel<Bc, D, QREG, false>;
    auto ks = fwd_K4NS_kernel<Bc, D, QREG, true>;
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
    int nt = cdiv(N, Bc);
    int s = r3x_pick_splits(qb, nt, resident);
    s = cdiv(nt, cdiv(nt, s));  // every split gets at least one key tile
#ifdef NO_SPLITKV
    s = 1;
#endif
    const float* Qp = q.data_ptr<float>();
    const float* Kp = k.data_ptr<float>();
    const float* Vp = v.data_ptr<float>();
    float scale = 1.0f / sqrtf((float)D);
    if (s == 1)
    {
        k1<<<qb, THREADS, smem, cur_stream()>>>(Qp, Kp, Vp, o.data_ptr<float>(), L.data_ptr<float>(), N, scale);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    auto ws = torch::empty({(int64_t)s * N * (D + 2)}, o.options());
    ks<<<dim3(qb, s), THREADS, smem, cur_stream()>>>(Qp, Kp, Vp, ws.data_ptr<float>(), L.data_ptr<float>(), N, scale);
    CUDA_CHECK(cudaGetLastError());
    r3x_combine_kernel<D><<<cdiv(N * D / 4, 256), 256, 0, cur_stream()>>>(ws.data_ptr<float>(), o.data_ptr<float>(),
                                                                          L.data_ptr<float>(), N, s);
    CUDA_CHECK(cudaGetLastError());
}
}  // namespace K4NS

void K4NS_forward(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor o, torch::Tensor L)
{
    if (q.size(1) == 64)
        K4NS::launch<64, 64, QREGV>(q, k, v, o, L);
    else
        K4NS::launch<32, 128, false>(q, k, v, o, L);
}

torch::Tensor k4_forward(torch::Tensor q, torch::Tensor k, torch::Tensor v)
{
    check_qkv(q, k, v);
    auto o = torch::empty_like(q);
    auto L = torch::empty({q.size(0)}, q.options());
    K4NS_forward(q, k, v, o, L);
    return o;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("forward", &k4_forward); }
