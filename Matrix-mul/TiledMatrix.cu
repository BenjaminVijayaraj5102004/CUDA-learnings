#include <iostream>
#include <vector>
#include <cmath>
#include <cuda_runtime.h>

#define TILE_SIZE 16

#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            std::cerr << "CUDA Error: " << cudaGetErrorString(err) \
                      << " at line " << __LINE__ << std::endl; \
            exit(EXIT_FAILURE); \
        } \
    } while (0)

// 1. Naive Matrix Multiplication: Every thread reads row A and col B directly from Global Memory (VRAM)
__global__ void normal_matrix(const float* __restrict__ A,
                             const float* __restrict__ B,
                             float* __restrict__ C,
                             int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < N && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < N; ++k) {
            sum += A[row * N + k] * B[k * N + col];
        }
        C[row * N + col] = sum;
    }
}

// 2. Shared-Memory Tiled Matrix Multiplication: Loads TILE_SIZE x TILE_SIZE blocks into fast on-chip SRAM
__global__ void tiled_matrix(const float* __restrict__ A,
                             const float* __restrict__ B,
                             float* __restrict__ C,
                             int N) {
    __shared__ float sA[TILE_SIZE][TILE_SIZE];
    __shared__ float sB[TILE_SIZE][TILE_SIZE];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int row = blockIdx.y * TILE_SIZE + ty;
    int col = blockIdx.x * TILE_SIZE + tx;

    float sum = 0.0f;
    int numTiles = (N + TILE_SIZE - 1) / TILE_SIZE;

    for (int t = 0; t < numTiles; ++t) {
        int tiledCol = t * TILE_SIZE + tx;
        int tiledRow = t * TILE_SIZE + ty;

        // Cooperative coalesced load into shared memory
        sA[ty][tx] = (row < N && tiledCol < N) ? A[row * N + tiledCol] : 0.0f;
        sB[ty][tx] = (tiledRow < N && col < N) ? B[tiledRow * N + col] : 0.0f;

        __syncthreads(); // Wait until full tile is loaded in SRAM

        #pragma unroll
        for (int k = 0; k < TILE_SIZE; ++k) {
            sum += sA[ty][k] * sB[k][tx];
        }

        __syncthreads(); // Wait before overwriting tile in next iteration
    }

    if (row < N && col < N) {
        C[row * N + col] = sum;
    }
}

int main() {
    const int N = 1024; // 1024 x 1024 matrix (~12 MB total VRAM for A, B, C)
    const size_t bytes = N * N * sizeof(float);

    std::vector<float> h_A(N * N, 1.0f);
    std::vector<float> h_B(N * N, 2.0f);
    std::vector<float> h_C_naive(N * N, 0.0f);
    std::vector<float> h_C_tiled(N * N, 0.0f);

    float *d_A, *d_B, *d_C;
    CUDA_CHECK(cudaMalloc(&d_A, bytes));
    CUDA_CHECK(cudaMalloc(&d_B, bytes));
    CUDA_CHECK(cudaMalloc(&d_C, bytes));

    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), bytes, cudaMemcpyHostToDevice));

    dim3 block(TILE_SIZE, TILE_SIZE);
    dim3 grid((N + TILE_SIZE - 1) / TILE_SIZE, (N + TILE_SIZE - 1) / TILE_SIZE);

    // Warmup GPU clocks
    tiled_matrix<<<grid, block>>>(d_A, d_B, d_C, N);
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    // Benchmark Naive
    CUDA_CHECK(cudaEventRecord(start));
    normal_matrix<<<grid, block>>>(d_A, d_B, d_C, N);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms_naive = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms_naive, start, stop));
    CUDA_CHECK(cudaMemcpy(h_C_naive.data(), d_C, bytes, cudaMemcpyDeviceToHost));

    // Benchmark Tiled
    CUDA_CHECK(cudaEventRecord(start));
    tiled_matrix<<<grid, block>>>(d_A, d_B, d_C, N);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms_tiled = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms_tiled, start, stop));
    CUDA_CHECK(cudaMemcpy(h_C_tiled.data(), d_C, bytes, cudaMemcpyDeviceToHost));

    // Verify correctness (expected value = 1.0 * 2.0 * 1024 = 2048.0)
    float max_err = 0.0f;
    for (int i = 0; i < N * N; ++i) {
        max_err = std::max(max_err, std::fabs(h_C_naive[i] - h_C_tiled[i]));
    }

    double flops = 2.0 * static_cast<double>(N) * N * N;
    std::cout << "Matrix Size: " << N << "x" << N << " | Max Error: " << max_err << "\n";
    std::cout << "Naive MatMul: " << ms_naive << " ms (" << (flops / (ms_naive * 1e6)) << " GFLOPS)\n";
    std::cout << "Tiled MatMul: " << ms_tiled << " ms (" << (flops / (ms_tiled * 1e6)) << " GFLOPS)\n";
    std::cout << "Speedup:      " << (ms_naive / ms_tiled) << "x\n";

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
    return 0;
}