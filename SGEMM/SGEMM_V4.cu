#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>

// Block and Register Tile Dimensions
// Each block computes a 128x128 tile of C using 256 threads (16x16)
// Each thread computes an 8x8 sub-tile of C in registers
#define BM 128
#define BN 128
#define BK 8
#define TM 8
#define TN 8

// Reference Shared-Memory Tiled Kernel (Step 2 Baseline: 419.47 GFLOPS)
#define TILE_SIZE 32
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
    for (int t = 0; t < K / TILE_SIZE; ++t) {
        As[ty][tx] = A[row * K + (t * TILE_SIZE + tx)];
        Bs[ty][tx] = B[(t * TILE_SIZE + ty) * N + col];
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < TILE_SIZE; ++k) {
            acc = fmaf(As[ty][k], Bs[k][tx], acc);
        }
        __syncthreads();
    }
    C[row * N + col] = acc;
}

// Step 3: 2D Register-Tiled SGEMM with Vectorized float4 (128-bit) Loads
// Launch config: dim3 block(BN / TN, BM / TM) -> (16, 16) = 256 threads/block
__global__ void __launch_bounds__(256)
sgemm_v4_kernel(const float* __restrict__ A,
                const float* __restrict__ B,
                float* __restrict__ C,
                int M, int N, int K) {
    // Shared memory tiles (+4 padding on As avoids 32-way bank conflicts during frag_a reads)
    __shared__ float As[BK][BM + 4];
    __shared__ float Bs[BK][BN];

    const int tid = threadIdx.y * blockDim.x + threadIdx.x; // 0 .. 255
    const int thread_row = threadIdx.y * TM;                // 0, 8, ..., 120
    const int thread_col = threadIdx.x * TN;                // 0, 8, ..., 120

    // Registers for 8x8 output sub-tile (64 registers/thread)
    float accum[TM][TN] = {0.0f};
    float frag_a[TM];
    float frag_b[TN];

    // Global memory load mapping for 256 threads loading 128x8 (A) and 8x128 (B) via float4
    // A tile: 128 rows x 8 cols = 1024 floats = 256 float4s (1 float4 per thread)
    const int a_tile_row = tid / 2;         // 0 .. 127
    const int a_tile_col = (tid % 2) * 4;   // 0 or 4

    // B tile: 8 rows x 128 cols = 1024 floats = 256 float4s (1 float4 per thread)
    const int b_tile_row = tid / 32;        // 0 .. 7
    const int b_tile_col = (tid % 32) * 4;  // 0, 4, ..., 124

    // Base pointers for this block
    const float* A_block = A + (blockIdx.y * BM) * K;
    const float* B_block = B + (blockIdx.x * BN);
    float* C_block       = C + (blockIdx.y * BM + thread_row) * N + (blockIdx.x * BN + thread_col);

    for (int bk = 0; bk < K; bk += BK) {
        // 1. Vectorized 128-bit load of A into transposed shared memory As[k][m]
        float4 a_vec = *reinterpret_cast<const float4*>(
            &A_block[a_tile_row * K + (bk + a_tile_col)]
        );
        As[a_tile_col + 0][a_tile_row] = a_vec.x;
        As[a_tile_col + 1][a_tile_row] = a_vec.y;
        As[a_tile_col + 2][a_tile_row] = a_vec.z;
        As[a_tile_col + 3][a_tile_row] = a_vec.w;

        // 2. Vectorized 128-bit load of B into shared memory Bs[k][n]
        float4 b_vec = *reinterpret_cast<const float4*>(
            &B_block[(bk + b_tile_row) * N + b_tile_col]
        );
        *reinterpret_cast<float4*>(&Bs[b_tile_row][b_tile_col]) = b_vec;

        __syncthreads();

        // 3. Outer product in registers over BK=8
        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            #pragma unroll
            for (int m = 0; m < TM; ++m) {
                frag_a[m] = As[k][thread_row + m];
            }
            #pragma unroll
            for (int n = 0; n < TN; ++n) {
                frag_b[n] = Bs[k][thread_col + n];
            }

            #pragma unroll
            for (int m = 0; m < TM; ++m) {
                #pragma unroll
                for (int n = 0; n < TN; ++n) {
                    accum[m][n] = fmaf(frag_a[m], frag_b[n], accum[m][n]);
                }
            }
        }

        __syncthreads();
    }

    // 4. Vectorized 128-bit stores back to Global Memory (each row of 8 floats = 2 float4s)
    #pragma unroll
    for (int m = 0; m < TM; ++m) {
        float4 c0 = make_float4(accum[m][0], accum[m][1], accum[m][2], accum[m][3]);
        float4 c1 = make_float4(accum[m][4], accum[m][5], accum[m][6], accum[m][7]);
        *reinterpret_cast<float4*>(&C_block[m * N + 0]) = c0;
        *reinterpret_cast<float4*>(&C_block[m * N + 4]) = c1;
    }
}

void check_cuda(cudaError_t err, const char* msg) {
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA Error (%s): %s\n", msg, cudaGetErrorString(err));
        exit(EXIT_FAILURE);
    }
}

int main() {
    // M, N, K must be multiples of 128 for this aligned float4 kernel
    const int M = 1 << 14, N = 1 << 14, K = 1 << 14;
    size_t bytes_A = M * K * sizeof(float);
    size_t bytes_B = K * N * sizeof(float);
    size_t bytes_C = M * N * sizeof(float);

    float *h_A = (float*)malloc(bytes_A);
    float *h_B = (float*)malloc(bytes_B);
    float *h_C_ref = (float*)malloc(bytes_C);
    float *h_C_v4  = (float*)malloc(bytes_C);

    for (int i = 0; i < M * K; ++i) h_A[i] = (i % 13) * 0.01f;
    for (int i = 0; i < K * N; ++i) h_B[i] = (i % 7)  * 0.01f;

    float *d_A, *d_B, *d_C;
    check_cuda(cudaMalloc(&d_A, bytes_A), "malloc A");
    check_cuda(cudaMalloc(&d_B, bytes_B), "malloc B");
    check_cuda(cudaMalloc(&d_C, bytes_C), "malloc C");

    check_cuda(cudaMemcpy(d_A, h_A, bytes_A, cudaMemcpyHostToDevice), "copy A");
    check_cuda(cudaMemcpy(d_B, h_B, bytes_B, cudaMemcpyHostToDevice), "copy B");

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // 1. Run Step 2 SMEM Tiled Reference
    dim3 block_ref(TILE_SIZE, TILE_SIZE);
    dim3 grid_ref(N / TILE_SIZE, M / TILE_SIZE);
    smem_tiled_gemm_kernel<<<grid_ref, block_ref>>>(d_A, d_B, d_C, M, N, K);
    cudaDeviceSynchronize();

    cudaEventRecord(start);
    for (int i = 0; i < 20; ++i)
        smem_tiled_gemm_kernel<<<grid_ref, block_ref>>>(d_A, d_B, d_C, M, N, K);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms_ref = 0.0f;
    cudaEventElapsedTime(&ms_ref, start, stop);
    ms_ref /= 20.0f;
    check_cuda(cudaMemcpy(h_C_ref, d_C, bytes_C, cudaMemcpyDeviceToHost), "copy C ref");

    // 2. Run Step 3 Register-Tiled + float4 Kernel
    dim3 block_v4(BN / TN, BM / TM); // (16, 16) = 256 threads
    dim3 grid_v4(N / BN, M / BM);    // (16, 16) = 256 blocks
    sgemm_v4_kernel<<<grid_v4, block_v4>>>(d_A, d_B, d_C, M, N, K);
    cudaDeviceSynchronize();

    cudaEventRecord(start);
    for (int i = 0; i < 20; ++i)
        sgemm_v4_kernel<<<grid_v4, block_v4>>>(d_A, d_B, d_C, M, N, K);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms_v4 = 0.0f;
    cudaEventElapsedTime(&ms_v4, start, stop);
    ms_v4 /= 20.0f;
    check_cuda(cudaMemcpy(h_C_v4, d_C, bytes_C, cudaMemcpyDeviceToHost), "copy C v4");

    // Verify correctness
    float max_err = 0.0f;
    for (int i = 0; i < M * N; ++i)
        max_err = fmaxf(max_err, fabsf(h_C_ref[i] - h_C_v4[i]));

    double flops = 2.0 * M * N * K;
    printf("[02_smem_tiled] 2048^3 | Avg: %.4f ms | %.2f GFLOPS\n",
           ms_ref, (flops / (ms_ref * 1e-3)) / 1e9);
    printf("[03_sgemm_v4]   2048^3 | Avg: %.4f ms | %.2f GFLOPS | Max Err: %.2e\n",
           ms_v4,  (flops / (ms_v4  * 1e-3)) / 1e9, max_err);

    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
    free(h_A); free(h_B); free(h_C_ref); free(h_C_v4);
    return 0;
}