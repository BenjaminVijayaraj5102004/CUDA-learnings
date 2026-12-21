#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>
#include <cute/tensor.hpp>

using namespace cute;

// Simple CUDA error check macro
#define CUDA_CHECK(call) do {                                      \
    cudaError_t err = (call);                                      \
    if (err != cudaSuccess) {                                      \
        fprintf(stderr, "CUDA error at %s:%d: %s\n",               \
                __FILE__, __LINE__, cudaGetErrorString(err));      \
        exit(EXIT_FAILURE);                                        \
    }                                                              \
} while (0)

template <int bM, int bN, int bK, class TLayoutA, class TLayoutB, class TLayoutC>
__global__ void cute_gemm_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    int M, int N, int K,
    TLayoutA tA, TLayoutB tB, TLayoutC tC)
{
    // 1. Wrap global memory pointers into column-major Tensors
    //    mA: (M, K), mB: (N, K), mC: (M, N)  [computes C = A * B^T]
    Tensor mA = make_tensor(make_gmem_ptr(A), make_shape(M, K), make_stride(Int<1>{}, M));
    Tensor mB = make_tensor(make_gmem_ptr(B), make_shape(N, K), make_stride(Int<1>{}, N));
    Tensor mC = make_tensor(make_gmem_ptr(C), make_shape(M, N), make_stride(Int<1>{}, M));

    // 2. Slice out this block's CTA tile using local_tile
    auto cta_tiler = make_shape(Int<bM>{}, Int<bN>{}, Int<bK>{});
    auto cta_coord = make_coord(blockIdx.x, blockIdx.y, _);

    Tensor gA = local_tile(mA, cta_tiler, cta_coord, Step<_1, X, _1>{}); // (bM, bK, k_tiles)
    Tensor gB = local_tile(mB, cta_tiler, cta_coord, Step< X,_1, _1>{}); // (bN, bK, k_tiles)
    Tensor gC = local_tile(mC, cta_tiler, cta_coord, Step<_1,_1,  X>{}); // (bM, bN)

    // 3. Allocate shared memory tiles for A and B
    __shared__ float smemA[bM * bK];
    __shared__ float smemB[bN * bK];

    Tensor sA = make_tensor(make_smem_ptr(smemA),
                            make_shape(Int<bM>{}, Int<bK>{}),
                            make_stride(Int<1>{}, Int<bM>{}));
    Tensor sB = make_tensor(make_smem_ptr(smemB),
                            make_shape(Int<bN>{}, Int<bK>{}),
                            make_stride(Int<1>{}, Int<bN>{}));

    // 4. Partition GMEM and SMEM tiles across threads for copying
    int tid = threadIdx.x;
    Tensor tAgA = local_partition(gA, tA, tid);
    Tensor tAsA = local_partition(sA, tA, tid);

    Tensor tBgB = local_partition(gB, tB, tid);
    Tensor tBsB = local_partition(sB, tB, tid);

    // 5. Partition SMEM and GMEM C across threads for GEMM compute
    Tensor tCsA = local_partition(sA, tC, tid, Step<_1, X>{}); // (THR_M, bK)
    Tensor tCsB = local_partition(sB, tC, tid, Step< X,_1>{}); // (THR_N, bK)
    Tensor tCgC = local_partition(gC, tC, tid, Step<_1,_1>{}); // (THR_M, THR_N)

    // Register accumulator matching tCgC's shape
    Tensor tCrC = make_tensor_like(tCgC);
    clear(tCrC);

    // 6. Main K-loop
    int k_tile_max = size<2>(tAgA);
    for (int k_tile = 0; k_tile < k_tile_max; ++k_tile) {
        copy(tAgA(_, _, k_tile), tAsA);
        copy(tBgB(_, _, k_tile), tBsB);
        __syncthreads();

        gemm(tCsA, tCsB, tCrC);
        __syncthreads();
    }

    // 7. Write accumulated registers back to global memory
    copy(tCrC, tCgC);
}

int main() {
    // Problem size (multiples of tile sizes for minimal code)
    constexpr int M = 256;
    constexpr int N = 256;
    constexpr int K = 128;

    // CTA tile size
    constexpr int bM = 32;
    constexpr int bN = 32;
    constexpr int bK = 16;

    // Thread layouts (128 threads total per block)
    // tA / tB: 16x8 = 128 threads loading A (32x16) and B (32x16)
    auto tA = make_layout(make_shape(Int<16>{}, Int<8>{}));
    auto tB = make_layout(make_shape(Int<16>{}, Int<8>{}));
    // tC: 16x8 = 128 threads computing C (32x32) -> each thread computes a 2x4 tile
    auto tC = make_layout(make_shape(Int<16>{}, Int<8>{}));

    // Host buffers
    std::vector<float> hA(M * K), hB(N * K), hC(M * N, 0.0f), hRef(M * N, 0.0f);
    for (int i = 0; i < M * K; ++i) hA[i] = static_cast<float>((i % 7) - 3) * 0.5f;
    for (int i = 0; i < N * K; ++i) hB[i] = static_cast<float>((i % 5) - 2) * 0.5f;

    // Device buffers
    float *dA = nullptr, *dB = nullptr, *dC = nullptr;
    CUDA_CHECK(cudaMalloc(&dA, hA.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dB, hB.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dC, hC.size() * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(dA, hA.data(), hA.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, hB.data(), hB.size() * sizeof(float), cudaMemcpyHostToDevice));

    // Launch grid: (M / bM, N / bN) blocks of 128 threads
    dim3 block(size(tC));          // 128 threads
    dim3 grid(M / bM, N / bN);     // (8, 8) blocks

    cute_gemm_kernel<bM, bN, bK><<<grid, block>>>(dA, dB, dC, M, N, K, tA, tB, tC);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(hC.data(), dC, hC.size() * sizeof(float), cudaMemcpyDeviceToHost));

    // CPU reference check: C(m, n) = sum_k A(m, k) * B(n, k)  (column-major)
    float max_err = 0.0f;
    for (int n = 0; n < N; ++n) {
        for (int m = 0; m < M; ++m) {
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) {
                acc += hA[m + k * M] * hB[n + k * N];
            }
            hRef[m + n * M] = acc;
            float err = std::fabs(hC[m + n * M] - acc);
            if (err > max_err) max_err = err;
        }
    }

    printf("CuTe GEMM (%dx%dx%d) finished.\n", M, N, K);
    printf("Max absolute error vs CPU: %e\n", max_err);
    printf("Status: %s\n", (max_err < 1e-4f) ? "PASS" : "FAIL");

    CUDA_CHECK(cudaFree(dA));
    CUDA_CHECK(cudaFree(dB));
    CUDA_CHECK(cudaFree(dC));
    return 0;
}
