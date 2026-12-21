#include "common.cuh"

namespace lw {

// ---------------------------------------------------------------------------
// Turing sm_75 Quantized Prefill GEMM: C[M, N] = A[M, K] * W[N, K]^T
// Optimized for GTX 1650 (no Tensor Cores -> uses native __dp4a + register tiling)
// Block Tile: BM=64, BN=64, BK=32 (= QK4 = QK8)
// Thread Tile: 256 threads (16x16), each computes TM=4 x TN=4 outputs
// ---------------------------------------------------------------------------

constexpr int GEMM_BM = 64;
constexpr int GEMM_BN = 64;
constexpr int GEMM_BK = 32;
constexpr int GEMM_TM = 4;
constexpr int GEMM_TN = 4;

// 1. W8A8 Tiled __dp4a GEMM (group size = 32)
__global__ void gemm_w8a8_dp4a_kernel(
    const int8_t* __restrict__ A_data,
    const half*   __restrict__ A_scales,
    const int8_t* __restrict__ W_data,
    const half*   __restrict__ W_scales,
    float*        __restrict__ C,
    int M,
    int N,
    int K
) {
    int m0  = blockIdx.y * GEMM_BM;
    int n0  = blockIdx.x * GEMM_BN;
    int tid = threadIdx.x; // 0..255
    int ty  = tid >> 4;    // 0..15
    int tx  = tid & 15;    // 0..15

    // Pad stride by 1 int32 word (9 words) to minimize shared-memory bank conflicts
    __shared__ int   As[GEMM_BM][9];
    __shared__ int   Ws[GEMM_BN][9];
    __shared__ float As_scale[GEMM_BM];
    __shared__ float Ws_scale[GEMM_BN];

    float acc[GEMM_TM][GEMM_TN];
    #pragma unroll
    for (int i = 0; i < GEMM_TM; ++i) {
        #pragma unroll
        for (int j = 0; j < GEMM_TN; ++j) {
            acc[i][j] = 0.0f;
        }
    }

    int groups = K / QK8;
    for (int g = 0; g < groups; ++g) {
        int k0 = g * GEMM_BK;

        // Cooperatively load 64x32 int8s (= 512 int32 words) for A and W
        #pragma unroll
        for (int step = 0; step < 2; ++step) {
            int idx   = tid + step * 256;
            int r     = idx >> 3; // 0..63
            int col_w = idx & 7;  // 0..7

            int gm = m0 + r;
            if (gm < M) {
                const int* a_ptr = reinterpret_cast<const int*>(A_data + static_cast<size_t>(gm) * K + k0);
                As[r][col_w] = __ldg(&a_ptr[col_w]);
            } else {
                As[r][col_w] = 0;
            }

            int gn = n0 + r;
            if (gn < N) {
                const int* w_ptr = reinterpret_cast<const int*>(W_data + static_cast<size_t>(gn) * K + k0);
                Ws[r][col_w] = __ldg(&w_ptr[col_w]);
            } else {
                Ws[r][col_w] = 0;
            }
        }

        if (tid < GEMM_BM) {
            int gm = m0 + tid;
            As_scale[tid] = (gm < M) ? __half2float(__ldg(&A_scales[static_cast<size_t>(gm) * groups + g])) : 0.0f;
            int gn = n0 + tid;
            Ws_scale[tid] = (gn < N) ? __half2float(__ldg(&W_scales[static_cast<size_t>(gn) * groups + g])) : 0.0f;
        }

        __syncthreads();

        int iacc[GEMM_TM][GEMM_TN];
        #pragma unroll
        for (int i = 0; i < GEMM_TM; ++i) {
            #pragma unroll
            for (int j = 0; j < GEMM_TN; ++j) {
                iacc[i][j] = 0;
            }
        }

        #pragma unroll
        for (int kw = 0; kw < 8; ++kw) {
            int a_vec[GEMM_TM];
            int w_vec[GEMM_TN];
            #pragma unroll
            for (int i = 0; i < GEMM_TM; ++i) a_vec[i] = As[ty * GEMM_TM + i][kw];
            #pragma unroll
            for (int j = 0; j < GEMM_TN; ++j) w_vec[j] = Ws[tx * GEMM_TN + j][kw];

            #pragma unroll
            for (int i = 0; i < GEMM_TM; ++i) {
                #pragma unroll
                for (int j = 0; j < GEMM_TN; ++j) {
                    iacc[i][j] = dp4a(a_vec[i], w_vec[j], iacc[i][j]);
                }
            }
        }

        #pragma unroll
        for (int i = 0; i < GEMM_TM; ++i) {
            float sa = As_scale[ty * GEMM_TM + i];
            #pragma unroll
            for (int j = 0; j < GEMM_TN; ++j) {
                float sw = Ws_scale[tx * GEMM_TN + j];
                acc[i][j] += sa * sw * static_cast<float>(iacc[i][j]);
            }
        }

        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < GEMM_TM; ++i) {
        int gm = m0 + ty * GEMM_TM + i;
        if (gm >= M) continue;
        #pragma unroll
        for (int j = 0; j < GEMM_TN; ++j) {
            int gn = n0 + tx * GEMM_TN + j;
            if (gn < N) {
                C[static_cast<size_t>(gm) * N + gn] = acc[i][j];
            }
        }
    }
}

// 2. W4A8 Tiled __dp4a GEMM (Q4_0 symmetric & Q4_1 asymmetric weights, Q8 activations)
__global__ void gemm_w4a8_dp4a_kernel(
    const int8_t*  __restrict__ A_data,
    const half*    __restrict__ A_scales,
    const int32_t* __restrict__ A_sums,
    const uint8_t* __restrict__ W_qdata,
    const half*    __restrict__ W_scales,
    const half*    __restrict__ W_mins,
    bool is_asym,
    float*         __restrict__ C,
    int M,
    int N,
    int K
) {
    int m0  = blockIdx.y * GEMM_BM;
    int n0  = blockIdx.x * GEMM_BN;
    int tid = threadIdx.x; // 0..255
    int ty  = tid >> 4;
    int tx  = tid & 15;

    __shared__ int      As[GEMM_BM][9];
    __shared__ uint32_t Ws_q4[GEMM_BN][5]; // 64 rows x 4 uint32_t words (stride 5)
    __shared__ float    As_scale[GEMM_BM];
    __shared__ int32_t  As_sum[GEMM_BM];
    __shared__ float    Ws_scale[GEMM_BN];
    __shared__ float    Ws_min[GEMM_BN];

    float acc[GEMM_TM][GEMM_TN];
    #pragma unroll
    for (int i = 0; i < GEMM_TM; ++i) {
        #pragma unroll
        for (int j = 0; j < GEMM_TN; ++j) {
            acc[i][j] = 0.0f;
        }
    }

    int groups = K / QK4;
    for (int g = 0; g < groups; ++g) {
        int k0 = g * GEMM_BK;

        // Load A (512 int32 words -> 2 per thread)
        #pragma unroll
        for (int step = 0; step < 2; ++step) {
            int idx   = tid + step * 256;
            int r     = idx >> 3;
            int col_w = idx & 7;
            int gm    = m0 + r;
            if (gm < M) {
                const int* a_ptr = reinterpret_cast<const int*>(A_data + static_cast<size_t>(gm) * K + k0);
                As[r][col_w] = __ldg(&a_ptr[col_w]);
            } else {
                As[r][col_w] = 0;
            }
        }

        // Load W_q4 (256 uint32 words -> 1 per thread)
        {
            int r     = tid >> 2; // 0..63
            int col_w = tid & 3;  // 0..3
            int gn    = n0 + r;
            if (gn < N) {
                const uint32_t* w_ptr = reinterpret_cast<const uint32_t*>(
                    W_qdata + (static_cast<size_t>(gn) * groups + g) * 16
                );
                Ws_q4[r][col_w] = __ldg(&w_ptr[col_w]);
            } else {
                Ws_q4[r][col_w] = 0u;
            }
        }

        if (tid < GEMM_BM) {
            int gm = m0 + tid;
            if (gm < M) {
                size_t a_idx = static_cast<size_t>(gm) * groups + g;
                As_scale[tid] = __half2float(__ldg(&A_scales[a_idx]));
                As_sum[tid]   = __ldg(&A_sums[a_idx]);
            } else {
                As_scale[tid] = 0.0f;
                As_sum[tid]   = 0;
            }

            int gn = n0 + tid;
            if (gn < N) {
                size_t w_idx = static_cast<size_t>(gn) * groups + g;
                float dw = __half2float(__ldg(&W_scales[w_idx]));
                Ws_scale[tid] = dw;
                Ws_min[tid]   = is_asym ? __half2float(__ldg(&W_mins[w_idx])) : (-8.0f * dw);
            } else {
                Ws_scale[tid] = 0.0f;
                Ws_min[tid]   = 0.0f;
            }
        }

        __syncthreads();

        int iacc[GEMM_TM][GEMM_TN];
        #pragma unroll
        for (int i = 0; i < GEMM_TM; ++i) {
            #pragma unroll
            for (int j = 0; j < GEMM_TN; ++j) {
                iacc[i][j] = 0;
            }
        }

        // Unpack 4 uint32_t words (low nibbles = 0..15, high nibbles = 16..31)
        #pragma unroll
        for (int kw = 0; kw < 4; ++kw) {
            int a_lo[GEMM_TM], a_hi[GEMM_TM];
            int w_lo[GEMM_TN], w_hi[GEMM_TN];

            #pragma unroll
            for (int i = 0; i < GEMM_TM; ++i) {
                a_lo[i] = As[ty * GEMM_TM + i][kw];
                a_hi[i] = As[ty * GEMM_TM + i][kw + 4];
            }
            #pragma unroll
            for (int j = 0; j < GEMM_TN; ++j) {
                uint32_t wq = Ws_q4[tx * GEMM_TN + j][kw];
                w_lo[j] = static_cast<int>(wq & 0x0F0F0F0Fu);
                w_hi[j] = static_cast<int>((wq >> 4) & 0x0F0F0F0Fu);
            }

            #pragma unroll
            for (int i = 0; i < GEMM_TM; ++i) {
                #pragma unroll
                for (int j = 0; j < GEMM_TN; ++j) {
                    iacc[i][j] = dp4a(w_lo[j], a_lo[i], iacc[i][j]);
                    iacc[i][j] = dp4a(w_hi[j], a_hi[i], iacc[i][j]);
                }
            }
        }

        #pragma unroll
        for (int i = 0; i < GEMM_TM; ++i) {
            float da   = As_scale[ty * GEMM_TM + i];
            float asum = static_cast<float>(As_sum[ty * GEMM_TM + i]);
            #pragma unroll
            for (int j = 0; j < GEMM_TN; ++j) {
                float dw = Ws_scale[tx * GEMM_TN + j];
                float mw = Ws_min[tx * GEMM_TN + j];
                acc[i][j] += da * (dw * static_cast<float>(iacc[i][j]) + mw * asum);
            }
        }

        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < GEMM_TM; ++i) {
        int gm = m0 + ty * GEMM_TM + i;
        if (gm >= M) continue;
        #pragma unroll
        for (int j = 0; j < GEMM_TN; ++j) {
            int gn = n0 + tx * GEMM_TN + j;
            if (gn < N) {
                C[static_cast<size_t>(gm) * N + gn] = acc[i][j];
            }
        }
    }
}

// 3. W4A16 Tiled GEMM (FP16 activations x Q4 weights)
__global__ void gemm_w4a16_kernel(
    const half*    __restrict__ A,
    const uint8_t* __restrict__ W_qdata,
    const half*    __restrict__ W_scales,
    const half*    __restrict__ W_mins,
    bool is_asym,
    float*         __restrict__ C,
    int M,
    int N,
    int K
) {
    int m0  = blockIdx.y * GEMM_BM;
    int n0  = blockIdx.x * GEMM_BN;
    int tid = threadIdx.x;
    int ty  = tid >> 4;
    int tx  = tid & 15;

    __shared__ float As_f[GEMM_BM][GEMM_BK + 1];
    __shared__ float Ws_f[GEMM_BN][GEMM_BK + 1];

    float acc[GEMM_TM][GEMM_TN];
    #pragma unroll
    for (int i = 0; i < GEMM_TM; ++i) {
        #pragma unroll
        for (int j = 0; j < GEMM_TN; ++j) {
            acc[i][j] = 0.0f;
        }
    }

    int groups = K / QK4;
    for (int g = 0; g < groups; ++g) {
        int k0 = g * GEMM_BK;

        // 256 threads load 64x32 = 2048 halves (8 elements per thread)
        #pragma unroll
        for (int step = 0; step < 8; ++step) {
            int idx = tid + step * 256;
            int r   = idx >> 5;
            int c   = idx & 31;
            int gm  = m0 + r;
            As_f[r][c] = (gm < M) ? __half2float(__ldg(&A[static_cast<size_t>(gm) * K + k0 + c])) : 0.0f;
        }

        // 256 threads unpack 64x16 bytes (4 steps of 256 bytes; each byte -> 2 floats)
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            int idx  = tid + step * 256;
            int r    = idx >> 4; // 0..63
            int j    = idx & 15; // 0..15
            int gn   = n0 + r;
            if (gn < N) {
                size_t w_idx = static_cast<size_t>(gn) * groups + g;
                float dw = __half2float(__ldg(&W_scales[w_idx]));
                float mw = is_asym ? __half2float(__ldg(&W_mins[w_idx])) : (-8.0f * dw);
                uint8_t packed = __ldg(&W_qdata[w_idx * 16 + j]);
                Ws_f[r][j]      = dw * static_cast<float>(packed & 0xF) + mw;
                Ws_f[r][j + 16] = dw * static_cast<float>((packed >> 4) & 0xF) + mw;
            } else {
                Ws_f[r][j]      = 0.0f;
                Ws_f[r][j + 16] = 0.0f;
            }
        }

        __syncthreads();

        #pragma unroll
        for (int k = 0; k < GEMM_BK; ++k) {
            float a_reg[GEMM_TM];
            float w_reg[GEMM_TN];
            #pragma unroll
            for (int i = 0; i < GEMM_TM; ++i) a_reg[i] = As_f[ty * GEMM_TM + i][k];
            #pragma unroll
            for (int j = 0; j < GEMM_TN; ++j) w_reg[j] = Ws_f[tx * GEMM_TN + j][k];
            #pragma unroll
            for (int i = 0; i < GEMM_TM; ++i) {
                #pragma unroll
                for (int j = 0; j < GEMM_TN; ++j) {
                    acc[i][j] = fmaf(a_reg[i], w_reg[j], acc[i][j]);
                }
            }
        }

        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < GEMM_TM; ++i) {
        int gm = m0 + ty * GEMM_TM + i;
        if (gm >= M) continue;
        #pragma unroll
        for (int j = 0; j < GEMM_TN; ++j) {
            int gn = n0 + tx * GEMM_TN + j;
            if (gn < N) {
                C[static_cast<size_t>(gm) * N + gn] = acc[i][j];
            }
        }
    }
}

void launch_gemm_w8a8_dp4a(
    const Q8Tensor& A,
    const Q8Tensor& W,
    float* d_C,
    int M,
    int N,
    int K,
    cudaStream_t stream
) {
    dim3 grid((N + GEMM_BN - 1) / GEMM_BN, (M + GEMM_BM - 1) / GEMM_BM);
    gemm_w8a8_dp4a_kernel<<<grid, 256, 0, stream>>>(
        A.data, A.scales, W.data, W.scales, d_C, M, N, K
    );
    CUDA_CHECK_LAST();
}

void launch_gemm_w4a8_dp4a(
    const Q8Tensor& A,
    const Q4Tensor& W,
    float* d_C,
    int M,
    int N,
    int K,
    cudaStream_t stream
) {
    dim3 grid((N + GEMM_BN - 1) / GEMM_BN, (M + GEMM_BM - 1) / GEMM_BM);
    gemm_w4a8_dp4a_kernel<<<grid, 256, 0, stream>>>(
        A.data, A.scales, A.group_sums,
        W.data, W.scales, W.mins, W.is_asym,
        d_C, M, N, K
    );
    CUDA_CHECK_LAST();
}

void launch_gemm_w4a16(
    const half* d_A,
    const Q4Tensor& W,
    float* d_C,
    int M,
    int N,
    int K,
    cudaStream_t stream
) {
    dim3 grid((N + GEMM_BN - 1) / GEMM_BN, (M + GEMM_BM - 1) / GEMM_BM);
    gemm_w4a16_kernel<<<grid, 256, 0, stream>>>(
        d_A, W.data, W.scales, W.mins, W.is_asym, d_C, M, N, K
    );
    CUDA_CHECK_LAST();
}

} // namespace lw

#ifndef ENGINE_LIB
static void gemm_cpu_ref(
    const std::vector<float>& A,
    const std::vector<float>& W,
    std::vector<float>& C,
    int M,
    int N,
    int K
) {
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k) {
                acc += static_cast<double>(A[m * K + k]) * W[n * K + k];
            }
            C[m * N + n] = static_cast<float>(acc);
        }
    }
}

int main() {
    using namespace lw;

    // Non-tile-multiple test dimensions to verify boundary handling + realistic LLM K
    const int M = 137;
    const int N = 517;
    const int K = 1024;

    std::vector<float> h_A(M * K), h_W(N * K), h_C_ref(M * N);
    for (size_t i = 0; i < h_A.size(); ++i) h_A[i] = std::sin(static_cast<float>(i % 193) * 0.031f);
    for (size_t i = 0; i < h_W.size(); ++i) h_W[i] = std::cos(static_cast<float>(i % 257) * 0.023f) * 0.5f;

    gemm_cpu_ref(h_A, h_W, h_C_ref, M, N, K);

    Q8Tensor A_q8   = alloc_q8_device(M, K, true);
    Q8Tensor W_q8   = alloc_q8_device(N, K, false);
    Q4Tensor W_q4_0 = alloc_q4_device(N, K, false);
    Q4Tensor W_q4_1 = alloc_q4_device(N, K, true);

    upload_q8_host_to_device(h_A.data(), A_q8);
    upload_q8_host_to_device(h_W.data(), W_q8);
    upload_q4_host_to_device(h_W.data(), W_q4_0);
    upload_q4_host_to_device(h_W.data(), W_q4_1);

    std::vector<half> h_A16(h_A.size());
    for (size_t i = 0; i < h_A.size(); ++i) h_A16[i] = __float2half(h_A[i]);
    half* d_A16 = nullptr;
    float* d_C  = nullptr;
    CUDA_CHECK(cudaMalloc(&d_A16, h_A16.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_C, h_C_ref.size() * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_A16, h_A16.data(), h_A16.size() * sizeof(half), cudaMemcpyHostToDevice));

    auto run_and_check = [&](const char* label, auto launcher) {
        launcher();
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> h_C(h_C_ref.size());
        CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, h_C.size() * sizeof(float), cudaMemcpyDeviceToHost));
        float cos = cosine_similarity(h_C_ref, h_C);
        float err = max_abs_diff(h_C_ref, h_C);

        GpuTimer timer;
        timer.start();
        for (int it = 0; it < 20; ++it) launcher();
        float ms = timer.stop_ms() / 20.0f;
        double gops = (2.0 * M * N * K) / (ms * 1e6);
        std::cout << "[GEMM " << label << "] cos_sim=" << cos
                  << " | max_err=" << err
                  << " | " << ms << " ms (" << gops << " GOPS)\n";
        return cos;
    };

    float cos_w8a8  = run_and_check("W8A8 dp4a", [&]() { launch_gemm_w8a8_dp4a(A_q8, W_q8, d_C, M, N, K); });
    float cos_w4a8s = run_and_check("W4_0xA8 dp4a", [&]() { launch_gemm_w4a8_dp4a(A_q8, W_q4_0, d_C, M, N, K); });
    float cos_w4a8a = run_and_check("W4_1xA8 dp4a", [&]() { launch_gemm_w4a8_dp4a(A_q8, W_q4_1, d_C, M, N, K); });
    float cos_w4a16 = run_and_check("W4_0xA16", [&]() { launch_gemm_w4a16(d_A16, W_q4_0, d_C, M, N, K); });

    // Benchmark realistic prefill shape M=256, N=2048, K=2048
    const int BM_B = 256, BN_B = 2048, BK_B = 2048;
    Q8Tensor Ab = alloc_q8_device(BM_B, BK_B, true);
    Q4Tensor Wb = alloc_q4_device(BN_B, BK_B, false);
    float* d_Cb = nullptr;
    CUDA_CHECK(cudaMalloc(&d_Cb, static_cast<size_t>(BM_B) * BN_B * sizeof(float)));
    CUDA_CHECK(cudaMemset(Ab.data, 1, static_cast<size_t>(BM_B) * BK_B));
    CUDA_CHECK(cudaMemset(Wb.data, 0x88, static_cast<size_t>(BN_B) * (BK_B / 2)));
    launch_gemm_w4a8_dp4a(Ab, Wb, d_Cb, BM_B, BN_B, BK_B);
    GpuTimer bt;
    bt.start();
    for (int it = 0; it < 10; ++it) {
        launch_gemm_w4a8_dp4a(Ab, Wb, d_Cb, BM_B, BN_B, BK_B);
    }
    float bms = bt.stop_ms() / 10.0f;
    double b_gops = (2.0 * BM_B * BN_B * BK_B) / (bms * 1e6);
    std::cout << "[GEMM W4A8 Bench 256x2048x2048] " << bms << " ms (" << b_gops << " GOPS)\n";

    bool ok = (cos_w8a8 > 0.9995f) && (cos_w4a8s > 0.99f) && (cos_w4a8a > 0.99f) && (cos_w4a16 > 0.99f);
    std::cout << "Result: " << (ok ? "PASS" : "FAIL") << "\n";

    free_q8_device(Ab); free_q4_device(Wb); cudaFree(d_Cb);
    free_q8_device(A_q8); free_q8_device(W_q8);
    free_q4_device(W_q4_0); free_q4_device(W_q4_1);
    cudaFree(d_A16); cudaFree(d_C);
    return ok ? 0 : 1;
}
#endif
