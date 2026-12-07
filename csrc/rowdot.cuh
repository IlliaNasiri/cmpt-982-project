// Backward preprocessing: Dv[i] = dot(dO[i], O[i]).
// This is the "small o" trick: sum_j P_ij dP_ij = dO_i . O_i, so ds = p * (dp - Dv[i]) needs no extra pass over keys.
// One warp per row, 4 rows per 128-thread block. Shared by the library backward and the experiments.
#pragma once
#include "common.cuh"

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
