// Benchmark-only: the materialized baseline. Three kernels: S = scale Q K^T (shared-memory tiled matmul), a
// row-wise stable softmax in place (also writes L = logsumexp), O = P V. S is N x N in GPU memory.
// python binding: forward(Q, K, V) -> O
#include "util.cuh"

#define TILE_WIDTH 16
#define SOFTMAX_THREADS 256

// S = scale * Q K^T, Q and K are [N, d], S is [N, N]
__global__
void naive_scores_kernel(const float* Q, const float* K, float* S, int N, int d, float scale)
{
    __shared__ float Qds[TILE_WIDTH][TILE_WIDTH];
    __shared__ float Kds[TILE_WIDTH][TILE_WIDTH + 1];

    int bx = blockIdx.x;
    int by = blockIdx.y;

    int tx = threadIdx.x;
    int ty = threadIdx.y;

    int Row = by * TILE_WIDTH + ty;
    int Col = bx * TILE_WIDTH + tx;
    int Krow = bx * TILE_WIDTH + ty;

    float Svalue = 0.0f;

    int numPhases = d / TILE_WIDTH;

    for (int ph = 0; ph < numPhases; ++ph)
    {
        if (Row < N)
            Qds[ty][tx] = Q[Row * d + ph * TILE_WIDTH + tx];
        else
            Qds[ty][tx] = 0.0f;

        if (Krow < N)
            Kds[ty][tx] = K[Krow * d + ph * TILE_WIDTH + tx];
        else
            Kds[ty][tx] = 0.0f;

        __syncthreads();

        for (int k = 0; k < TILE_WIDTH; ++k)
        {
            Svalue += Qds[ty][k] * Kds[tx][k];
        }

        __syncthreads();
    }

    if (Row < N && Col < N)
        S[(size_t)Row * N + Col] = Svalue * scale;
}

// one block per row: P = softmax(S) in place, L = m + log(l)
__global__
void naive_softmax_kernel(float* S, float* L, int N)
{
    __shared__ float red[SOFTMAX_THREADS];

    int row = blockIdx.x;
    int t = threadIdx.x;
    float* s = S + (size_t)row * N;

    float m = -INFINITY;
    for (int j = t; j < N; j += blockDim.x)
        m = fmaxf(m, s[j]);
    red[t] = m;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2)
    {
        if (t < stride)
            red[t] = fmaxf(red[t], red[t + stride]);
        __syncthreads();
    }
    m = red[0];
    __syncthreads();

    float l = 0.0f;
    for (int j = t; j < N; j += blockDim.x)
        l += expf(s[j] - m);
    red[t] = l;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2)
    {
        if (t < stride)
            red[t] += red[t + stride];
        __syncthreads();
    }
    l = red[0];

    for (int j = t; j < N; j += blockDim.x)
        s[j] = expf(s[j] - m) / l;

    if (t == 0)
        L[row] = m + logf(l);
}

// O = P V, P is [N, N], V is [N, d], O is [N, d]
__global__
void naive_pv_kernel(const float* P, const float* V, float* O, int N, int d)
{
    __shared__ float Pds[TILE_WIDTH][TILE_WIDTH];
    __shared__ float Vds[TILE_WIDTH][TILE_WIDTH];

    int bx = blockIdx.x;
    int by = blockIdx.y;

    int tx = threadIdx.x;
    int ty = threadIdx.y;

    int Row = by * TILE_WIDTH + ty;
    int Col = bx * TILE_WIDTH + tx;

    float Ovalue = 0.0f;

    int numPhases = (N + TILE_WIDTH - 1) / TILE_WIDTH;

    for (int ph = 0; ph < numPhases; ++ph)
    {
        int Pcol = ph * TILE_WIDTH + tx;
        int Vrow = ph * TILE_WIDTH + ty;

        if (Row < N && Pcol < N)
            Pds[ty][tx] = P[(size_t)Row * N + Pcol];
        else
            Pds[ty][tx] = 0.0f;

        if (Vrow < N)
            Vds[ty][tx] = V[Vrow * d + Col];
        else
            Vds[ty][tx] = 0.0f;

        __syncthreads();

        for (int k = 0; k < TILE_WIDTH; ++k)
        {
            Ovalue += Pds[ty][k] * Vds[k][tx];
        }

        __syncthreads();
    }

    if (Row < N)
        O[Row * d + Col] = Ovalue;
}

std::vector<torch::Tensor> naive_forward(torch::Tensor q, torch::Tensor k, torch::Tensor v)
{
    check_qkv(q, k, v);
    int N = q.size(0);
    int d = q.size(1);
    float scale = 1.0f / sqrtf((float)d);

    auto o = torch::empty_like(q);
    auto L = torch::empty({N}, q.options());
    auto S = torch::empty({N, N}, q.options());

    dim3 block(TILE_WIDTH, TILE_WIDTH);
    dim3 gridS(cdiv(N, TILE_WIDTH), cdiv(N, TILE_WIDTH));
    naive_scores_kernel<<<gridS, block>>>(q.data_ptr<float>(), k.data_ptr<float>(), S.data_ptr<float>(), N, d, scale);
    CUDA_CHECK(cudaGetLastError());

    naive_softmax_kernel<<<N, SOFTMAX_THREADS>>>(S.data_ptr<float>(), L.data_ptr<float>(), N);
    CUDA_CHECK(cudaGetLastError());

    dim3 gridO(d / TILE_WIDTH, cdiv(N, TILE_WIDTH));
    naive_pv_kernel<<<gridO, block>>>(S.data_ptr<float>(), v.data_ptr<float>(), o.data_ptr<float>(), N, d);
    CUDA_CHECK(cudaGetLastError());

    return {o, L};
}

torch::Tensor naive_forward_o(torch::Tensor q, torch::Tensor k, torch::Tensor v) { return naive_forward(q, k, v)[0]; }

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("forward", &naive_forward_o); }
