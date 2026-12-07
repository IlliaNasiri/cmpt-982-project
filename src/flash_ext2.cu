// v2 = v1 with three small edits, each aimed at the profile (shared-memory pipe ~90% busy, FMAs only 1/3 of instructions):
//   1. QK^T: read Q and K from shared memory 4 floats at a time (float4)      -> ~4x fewer load instructions
//   2. P V : write P to shared memory once, then loop over keys on the OUTSIDE so each V value is loaded
//            once and reused for all rows (v1 reloaded V per row and used 1 shuffle per row per key)
//   3. softmax sum: keep a per-lane partial sum and add the lanes up once at the end (v1 did it every tile)
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>

#ifndef HEAD_DIM
#define HEAD_DIM 64
#endif

constexpr int D   = HEAD_DIM;
constexpr int RPW = (D <= 64) ? 8 : 4;   // query rows per warp
constexpr int BR  = 4 * RPW;             // query rows per block (4 warps)
constexpr int BK  = 32;                  // keys per tile (= lanes per warp)
constexpr int DPL = D / 32;              // output columns owned by each lane
constexpr int KS  = D + 4;               // padded K row: keeps float4 loads of K conflict-free
constexpr unsigned FULL = 0xffffffffu;

__device__ float warp_max(float x) { for (int o = 16; o; o >>= 1) x = fmaxf(x, __shfl_xor_sync(FULL, x, o)); return x; }
__device__ float warp_sum(float x) { for (int o = 16; o; o >>= 1) x += __shfl_xor_sync(FULL, x, o); return x; }

__global__ void flash_fwd2(const float* __restrict__ Q, const float* __restrict__ K,
                           const float* __restrict__ V, float* __restrict__ O, int N) {
    __shared__ __align__(16) float Qs[BR][D];
    __shared__ __align__(16) float Ks[BK][KS];
    __shared__ __align__(16) float Vs[BK][D];
    __shared__ __align__(16) float Ps[4][BK][RPW];        // per-warp probabilities, [key][row]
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

        // S = Q K^T  (lane = key). Edit 1: float4 loads, 4 values of d per instruction.
        float s[RPW];
        #pragma unroll
        for (int r = 0; r < RPW; r++) s[r] = 0.f;
        #pragma unroll 4
        for (int d = 0; d < D; d += 4) {
            float4 kv = *reinterpret_cast<const float4*>(&Ks[lane][d]);
            #pragma unroll
            for (int r = 0; r < RPW; r++) {
                float4 qv = *reinterpret_cast<const float4*>(&Qs[warp * RPW + r][d]);
                s[r] += qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w;
            }
        }

        // online softmax, one row at a time; each lane ends up with p = exp(score of its key - running max)
        float p[RPW];
        #pragma unroll
        for (int r = 0; r < RPW; r++) {
            if (j0 + lane >= N) s[r] = -INFINITY;
            float mn    = fmaxf(m[r], warp_max(s[r]));
            float alpha = __expf(m[r] - mn);
            p[r] = __expf(s[r] - mn);
            l[r] = l[r] * alpha + p[r];                   // Edit 3: per-lane partial sum, no reduction here
            #pragma unroll
            for (int c = 0; c < DPL; c++) o[r][c] *= alpha;
            m[r] = mn;
        }

        // O += P V.  Edit 2: stage P in shared memory, then keys on the outside, rows on the inside.
        #pragma unroll
        for (int q = 0; q < RPW / 4; q++)
            *reinterpret_cast<float4*>(&Ps[warp][lane][4 * q]) = make_float4(p[4*q], p[4*q+1], p[4*q+2], p[4*q+3]);
        __syncwarp();
        #pragma unroll 8
        for (int k = 0; k < BK; k++) {
            float v[DPL];
            #pragma unroll
            for (int c = 0; c < DPL; c++) v[c] = Vs[k][lane + 32 * c];       // loaded once, used for all RPW rows
            #pragma unroll
            for (int q = 0; q < RPW / 4; q++) {
                float4 pp = *reinterpret_cast<const float4*>(&Ps[warp][k][4 * q]);
                #pragma unroll
                for (int c = 0; c < DPL; c++) {
                    o[4*q+0][c] += pp.x * v[c];
                    o[4*q+1][c] += pp.y * v[c];
                    o[4*q+2][c] += pp.z * v[c];
                    o[4*q+3][c] += pp.w * v[c];
                }
            }
        }
        __syncthreads();                                  // before the next tile overwrites Ks / Vs / Ps
    }
    #pragma unroll
    for (int r = 0; r < RPW; r++) {
        float lr = warp_sum(l[r]);                        // finish the row sum once
        int row = row0 + warp * RPW + r;
        if (row < N)
            #pragma unroll
            for (int c = 0; c < DPL; c++) O[(size_t)row * D + lane + 32 * c] = o[r][c] / lr;
    }
}

torch::Tensor forward(torch::Tensor Q, torch::Tensor K, torch::Tensor V) {
    TORCH_CHECK(Q.is_cuda() && Q.scalar_type() == torch::kFloat32 && Q.is_contiguous(), "Q must be contiguous fp32 CUDA");
    TORCH_CHECK(K.is_contiguous() && V.is_contiguous(), "K, V must be contiguous");
    TORCH_CHECK(Q.dim() == 2 && Q.size(1) == D, "expected shape (N, ", D, ")");
    int N = (int)Q.size(0);
    auto O = torch::empty_like(Q);
    flash_fwd2<<<(N + BR - 1) / BR, 128, 0, c10::cuda::getCurrentCUDAStream()>>>(
        Q.data_ptr<float>(), K.data_ptr<float>(), V.data_ptr<float>(), O.data_ptr<float>(), N);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return O;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("forward", &forward); }
