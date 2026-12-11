#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>

#define TILE_SIZE 32

// Step 1: Naive SGEMM (Baseline)
__global__ void naive_gemm_kernel(const float* __restrict__ A,
                                  const float* __restrict__ B,
                                  float* __restrict__ C,
                                  int M, int N, int K) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) {
            acc = fmaf(A[row * K + k], B[k * N + col], acc);
        }
        C[row * N + col] = acc;
    }
}

// Step 2: Shared-Memory Tiled SGEMM (32x32 tiles)
__global__ void smem_tiled_gemm_kernel(const float* __restrict__ A,
                                       const float* __restrict__ B,
                                       float* __restrict__ C,
                                       int M, int N, int K) {
    __shared__ float As[TILE_SIZE][TILE_SIZE];
    __shared__ float Bs[TILE_SIZE][TILE_SIZE];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int row = blockIdx.y * TILE_SIZE + ty;
    int col = blockIdx.x * TILE_SIZE + tx;

    float acc = 0.0f;
    int num_tiles = (K + TILE_SIZE - 1) / TILE_SIZE;

    for (int t = 0; t < num_tiles; ++t) {
        int a_col = t * TILE_SIZE + tx;
        int b_row = t * TILE_SIZE + ty;

        As[ty][tx] = (row < M && a_col < K) ? A[row * K + a_col] : 0.0f;
        Bs[ty][tx] = (b_row < K && col < N) ? B[b_row * N + col] : 0.0f;
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < TILE_SIZE; ++k) {
            acc = fmaf(As[ty][k], Bs[k][tx], acc);
        }
        __syncthreads();
    }

    if (row < M && col < N) {
        C[row * N + col] = acc;
    }
}

void check_cuda(cudaError_t err, const char* msg) {
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA Error (%s): %s\n", msg, cudaGetErrorString(err));
        exit(EXIT_FAILURE);
    }
}

int main() {
    // Typical LLM prefill projection shape: M=2048, N=2048, K=2048
    const int M = 2048, N = 2048, K = 2048;
    size_t bytes_A = M * K * sizeof(float);
    size_t bytes_B = K * N * sizeof(float);
    size_t bytes_C = M * N * sizeof(float);

    float *h_A = (float*)malloc(bytes_A);
    float *h_B = (float*)malloc(bytes_B);
    float *h_C_naive = (float*)malloc(bytes_C);
    float *h_C_smem  = (float*)malloc(bytes_C);

    for (int i = 0; i < M * K; ++i) h_A[i] = (i % 13) * 0.01f;
    for (int i = 0; i < K * N; ++i) h_B[i] = (i % 7)  * 0.01f;

    float *d_A, *d_B, *d_C;
    check_cuda(cudaMalloc(&d_A, bytes_A), "malloc A");
    check_cuda(cudaMalloc(&d_B, bytes_B), "malloc B");
    check_cuda(cudaMalloc(&d_C, bytes_C), "malloc C");

    check_cuda(cudaMemcpy(d_A, h_A, bytes_A, cudaMemcpyHostToDevice), "copy A");
    check_cuda(cudaMemcpy(d_B, h_B, bytes_B, cudaMemcpyHostToDevice), "copy B");

    dim3 block(TILE_SIZE, TILE_SIZE);
    dim3 grid((N + TILE_SIZE - 1) / TILE_SIZE, (M + TILE_SIZE - 1) / TILE_SIZE);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // Warmup + Benchmark Naive
    naive_gemm_kernel<<<grid, block>>>(d_A, d_B, d_C, M, N, K);
    cudaDeviceSynchronize();

    cudaEventRecord(start);
    for (int i = 0; i < 20; ++i)
        naive_gemm_kernel<<<grid, block>>>(d_A, d_B, d_C, M, N, K);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms_naive = 0.0f;
    cudaEventElapsedTime(&ms_naive, start, stop);
    ms_naive /= 20.0f;
    check_cuda(cudaMemcpy(h_C_naive, d_C, bytes_C, cudaMemcpyDeviceToHost), "copy C naive");

    // Warmup + Benchmark SMEM Tiled
    smem_tiled_gemm_kernel<<<grid, block>>>(d_A, d_B, d_C, M, N, K);
    cudaDeviceSynchronize();

    cudaEventRecord(start);
    for (int i = 0; i < 20; ++i)
        smem_tiled_gemm_kernel<<<grid, block>>>(d_A, d_B, d_C, M, N, K);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms_smem = 0.0f;
    cudaEventElapsedTime(&ms_smem, start, stop);
    ms_smem /= 20.0f;
    check_cuda(cudaMemcpy(h_C_smem, d_C, bytes_C, cudaMemcpyDeviceToHost), "copy C smem");

    float max_err = 0.0f;
    for (int i = 0; i < M * N; ++i)
        max_err = fmaxf(max_err, fabsf(h_C_naive[i] - h_C_smem[i]));

    double flops = 2.0 * M * N * K;
    printf("[01_naive_gemm]      2048^3 | Avg: %.4f ms | %.2f GFLOPS\n",
           ms_naive, (flops / (ms_naive * 1e-3)) / 1e9);
    printf("[02_smem_tiled_gemm] 2048^3 | Avg: %.4f ms | %.2f GFLOPS | Max Err: %.2e\n",
           ms_smem,  (flops / (ms_smem  * 1e-3)) / 1e9, max_err);

    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
    free(h_A); free(h_B); free(h_C_naive); free(h_C_smem);
    return 0;
}