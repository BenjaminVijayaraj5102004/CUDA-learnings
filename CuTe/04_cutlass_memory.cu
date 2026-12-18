#include <cstdio>
#include <vector>
#include <cuda_runtime.h>
#include <cute/tensor.hpp>
#include <cutlass/gemm/device/gemm.h>

using namespace cute;

#define CUDA_CHECK(call) do {                                      \
    cudaError_t err = (call);                                      \
    if (err != cudaSuccess) {                                      \
        fprintf(stderr, "CUDA error at %s:%d: %s\n",               \
                __FILE__, __LINE__, cudaGetErrorString(err));      \
        exit(EXIT_FAILURE);                                        \
    }                                                              \
} while (0)

// Your CuTe kernel from 08_cute_gemm.cu
template <int bM, int bN, int bK, class TLayoutA, class TLayoutB, class TLayoutC>
__global__ void cute_gemm_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    int M, int N, int K,
    TLayoutA tA, TLayoutB tB, TLayoutC tC)
{
    Tensor mA = make_tensor(make_gmem_ptr(A), make_shape(M, K), make_stride(Int<1>{}, M));
    Tensor mB = make_tensor(make_gmem_ptr(B), make_shape(N, K), make_stride(Int<1>{}, N));
    Tensor mC = make_tensor(make_gmem_ptr(C), make_shape(M, N), make_stride(Int<1>{}, M));

    auto cta_tiler = make_shape(Int<bM>{}, Int<bN>{}, Int<bK>{});
    auto cta_coord = make_coord(blockIdx.x, blockIdx.y, _);

    Tensor gA = local_tile(mA, cta_tiler, cta_coord, Step<_1, X, _1>{});
    Tensor gB = local_tile(mB, cta_tiler, cta_coord, Step< X,_1, _1>{});
    Tensor gC = local_tile(mC, cta_tiler, cta_coord, Step<_1,_1,  X>{});

    __shared__ float smemA[bM * bK];
    __shared__ float smemB[bN * bK];
    Tensor sA = make_tensor(make_smem_ptr(smemA), make_shape(Int<bM>{}, Int<bK>{}), make_stride(Int<1>{}, Int<bM>{}));
    Tensor sB = make_tensor(make_smem_ptr(smemB), make_shape(Int<bN>{}, Int<bK>{}), make_stride(Int<1>{}, Int<bN>{}));

    int tid = threadIdx.x;
    Tensor tAgA = local_partition(gA, tA, tid);
    Tensor tAsA = local_partition(sA, tA, tid);
    Tensor tBgB = local_partition(gB, tB, tid);
    Tensor tBsB = local_partition(sB, tB, tid);

    Tensor tCsA = local_partition(sA, tC, tid, Step<_1, X>{});
    Tensor tCsB = local_partition(sB, tC, tid, Step< X,_1>{});
    Tensor tCgC = local_partition(gC, tC, tid, Step<_1,_1>{});

    Tensor tCrC = make_tensor_like(tCgC);
    clear(tCrC);

    int k_tile_max = size<2>(tAgA);
    for (int k_tile = 0; k_tile < k_tile_max; ++k_tile) {
        copy(tAgA(_, _, k_tile), tAsA);
        copy(tBgB(_, _, k_tile), tBsB);
        __syncthreads();
        gemm(tCsA, tCsB, tCrC);
        __syncthreads();
    }
    copy(tCrC, tCgC);
}

int main() {
    constexpr int M = 1024, N = 1024, K = 512;
    constexpr int bM = 32, bN = 32, bK = 16;
    constexpr int ITERS = 20;

    double flops = 2.0 * double(M) * double(N) * double(K);

    auto tA = make_layout(make_shape(Int<16>{}, Int<8>{}));
    auto tB = make_layout(make_shape(Int<16>{}, Int<8>{}));
    auto tC = make_layout(make_shape(Int<16>{}, Int<8>{}));

    std::vector<float> hA(M * K, 1.0f), hB(N * K, 1.0f);
    float *dA, *dB, *dC;
    CUDA_CHECK(cudaMalloc(&dA, hA.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dB, hB.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dC, M * N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dA, hA.data(), hA.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, hB.data(), hB.size() * sizeof(float), cudaMemcpyHostToDevice));

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    // --- 1. Benchmark Your CuTe GEMM ---
    dim3 block(size(tC));
    dim3 grid(M / bM, N / bN);
    cute_gemm_kernel<bM, bN, bK><<<grid, block>>>(dA, dB, dC, M, N, K, tA, tB, tC); // warmup
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < ITERS; ++i)
        cute_gemm_kernel<bM, bN, bK><<<grid, block>>>(dA, dB, dC, M, N, K, tA, tB, tC);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float ms_cute = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms_cute, start, stop));
    ms_cute /= ITERS;
    printf("CuTe GEMM (yours):    %.3f ms | %.1f GFLOP/s\n", ms_cute, (flops / (ms_cute * 1e-3)) / 1e9);

    // --- 2. Benchmark CUTLASS FP32 Simt GEMM (C = A * B^T, Column-Major) ---
    using CutlassGemm = cutlass::gemm::device::Gemm<
        float, cutlass::layout::ColumnMajor,
        float, cutlass::layout::RowMajor,     // RowMajor B^T matches ColumnMajor B(N,K)
        float, cutlass::layout::ColumnMajor
    >;

    CutlassGemm gemm_op;
    CutlassGemm::Arguments args(
        {M, N, K},
        {dA, M},
        {dB, K},
        {dC, M},
        {dC, M},
        {1.0f, 0.0f}
    );

    gemm_op(args); // warmup
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < ITERS; ++i)
        gemm_op(args);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float ms_cutlass = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms_cutlass, start, stop));
    ms_cutlass /= ITERS;
    printf("CUTLASS Simt GEMM:    %.3f ms | %.1f GFLOP/s\n", ms_cutlass, (flops / (ms_cutlass * 1e-3)) / 1e9);

    CUDA_CHECK(cudaFree(dA));
    CUDA_CHECK(cudaFree(dB));
    CUDA_CHECK(cudaFree(dC));
    return 0;
}
