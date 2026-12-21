#include "common.cuh"

namespace lw {

// ---------------------------------------------------------------------------
// Turing sm_75 Numerically Stable Online Softmax (with Optional Causal Mask)
// - Warp-per-row for cols <= 1024 (zero shared memory, __shfl_xor_sync)
// - Block-per-row for large vocab/sequence lengths (vectorized + block reduce)
// ---------------------------------------------------------------------------

template <typename T>
__global__ void softmax_warp_kernel(
    const T* __restrict__ input,
    T*       __restrict__ output,
    int rows,
    int cols,
    float scale,
    bool causal,
    int causal_offset
) {
    int global_warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane        = threadIdx.x & (WARP_SIZE - 1);
    if (global_warp >= rows) return;

    int row = global_warp;
    int valid_cols = causal ? min(cols, row + 1 + causal_offset) : cols;

    const T* row_in  = input  + static_cast<size_t>(row) * cols;
    T*       row_out = output + static_cast<size_t>(row) * cols;

    float local_max = -FLT_MAX;
    for (int c = lane; c < valid_cols; c += WARP_SIZE) {
        float v = 0.0f;
        if constexpr (std::is_same<T, half>::value) {
            v = __half2float(row_in[c]) * scale;
        } else {
            v = static_cast<float>(row_in[c]) * scale;
        }
        local_max = fmaxf(local_max, v);
    }
    float row_max = warp_reduce_max(local_max);

    float local_sum = 0.0f;
    for (int c = lane; c < valid_cols; c += WARP_SIZE) {
        float v = 0.0f;
        if constexpr (std::is_same<T, half>::value) {
            v = __half2float(row_in[c]) * scale;
        } else {
            v = static_cast<float>(row_in[c]) * scale;
        }
        local_sum += __expf(v - row_max);
    }
    float row_sum = warp_reduce_sum(local_sum);
    float inv_sum = (row_sum > 0.0f) ? (1.0f / row_sum) : 0.0f;

    for (int c = lane; c < cols; c += WARP_SIZE) {
        float prob = 0.0f;
        if (c < valid_cols) {
            float v = 0.0f;
            if constexpr (std::is_same<T, half>::value) {
                v = __half2float(row_in[c]) * scale;
            } else {
                v = static_cast<float>(row_in[c]) * scale;
            }
            prob = __expf(v - row_max) * inv_sum;
        }
        if constexpr (std::is_same<T, half>::value) {
            row_out[c] = __float2half(prob);
        } else {
            row_out[c] = prob;
        }
    }
}

template <typename T, int BLOCK_SIZE>
__global__ void softmax_block_kernel(
    const T* __restrict__ input,
    T*       __restrict__ output,
    int cols,
    float scale,
    bool causal,
    int causal_offset
) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int valid_cols = causal ? min(cols, row + 1 + causal_offset) : cols;

    const T* row_in  = input  + static_cast<size_t>(row) * cols;
    T*       row_out = output + static_cast<size_t>(row) * cols;

    float local_max = -FLT_MAX;
    for (int c = tid; c < valid_cols; c += BLOCK_SIZE) {
        float v = 0.0f;
        if constexpr (std::is_same<T, half>::value) {
            v = __half2float(row_in[c]) * scale;
        } else {
            v = static_cast<float>(row_in[c]) * scale;
        }
        local_max = fmaxf(local_max, v);
    }
    float row_max = block_reduce_max<BLOCK_SIZE>(local_max);

    float local_sum = 0.0f;
    for (int c = tid; c < valid_cols; c += BLOCK_SIZE) {
        float v = 0.0f;
        if constexpr (std::is_same<T, half>::value) {
            v = __half2float(row_in[c]) * scale;
        } else {
            v = static_cast<float>(row_in[c]) * scale;
        }
        local_sum += __expf(v - row_max);
    }
    float row_sum = block_reduce_sum<BLOCK_SIZE>(local_sum);
    float inv_sum = (row_sum > 0.0f) ? (1.0f / row_sum) : 0.0f;

    for (int c = tid; c < cols; c += BLOCK_SIZE) {
        float prob = 0.0f;
        if (c < valid_cols) {
            float v = 0.0f;
            if constexpr (std::is_same<T, half>::value) {
                v = __half2float(row_in[c]) * scale;
            } else {
                v = static_cast<float>(row_in[c]) * scale;
            }
            prob = __expf(v - row_max) * inv_sum;
        }
        if constexpr (std::is_same<T, half>::value) {
            row_out[c] = __float2half(prob);
        } else {
            row_out[c] = prob;
        }
    }
}

void launch_softmax_f32(
    const float* d_in,
    float* d_out,
    int rows,
    int cols,
    float scale,
    bool causal,
    int causal_offset,
    cudaStream_t stream
) {
    if (cols <= 1024) {
        int warps_per_block = DEFAULT_BLOCK_SIZE / WARP_SIZE;
        int blocks = (rows + warps_per_block - 1) / warps_per_block;
        softmax_warp_kernel<float><<<blocks, DEFAULT_BLOCK_SIZE, 0, stream>>>(
            d_in, d_out, rows, cols, scale, causal, causal_offset
        );
    } else {
        softmax_block_kernel<float, DEFAULT_BLOCK_SIZE><<<rows, DEFAULT_BLOCK_SIZE, 0, stream>>>(
            d_in, d_out, cols, scale, causal, causal_offset
        );
    }
    CUDA_CHECK_LAST();
}

void launch_softmax_f16(
    const half* d_in,
    half* d_out,
    int rows,
    int cols,
    float scale,
    bool causal,
    int causal_offset,
    cudaStream_t stream
) {
    if (cols <= 1024) {
        int warps_per_block = DEFAULT_BLOCK_SIZE / WARP_SIZE;
        int blocks = (rows + warps_per_block - 1) / warps_per_block;
        softmax_warp_kernel<half><<<blocks, DEFAULT_BLOCK_SIZE, 0, stream>>>(
            d_in, d_out, rows, cols, scale, causal, causal_offset
        );
    } else {
        softmax_block_kernel<half, DEFAULT_BLOCK_SIZE><<<rows, DEFAULT_BLOCK_SIZE, 0, stream>>>(
            d_in, d_out, cols, scale, causal, causal_offset
        );
    }
    CUDA_CHECK_LAST();
}

} // namespace lw

#ifndef ENGINE_LIB
static void softmax_cpu_ref(
    const std::vector<float>& in,
    std::vector<float>& out,
    int rows,
    int cols,
    float scale,
    bool causal
) {
    for (int r = 0; r < rows; ++r) {
        int valid = causal ? std::min(cols, r + 1) : cols;
        float max_v = -FLT_MAX;
        for (int c = 0; c < valid; ++c) {
            max_v = std::max(max_v, in[r * cols + c] * scale);
        }
        double sum_e = 0.0;
        for (int c = 0; c < valid; ++c) {
            sum_e += std::exp(static_cast<double>(in[r * cols + c] * scale - max_v));
        }
        for (int c = 0; c < cols; ++c) {
            out[r * cols + c] = (c < valid)
                ? static_cast<float>(std::exp(static_cast<double>(in[r * cols + c] * scale - max_v)) / sum_e)
                : 0.0f;
        }
    }
}

int main() {
    using namespace lw;

    const int rows_small = 256, cols_small = 512;
    std::vector<float> h_in(rows_small * cols_small), h_ref(rows_small * cols_small);
    for (size_t i = 0; i < h_in.size(); ++i) h_in[i] = std::sin(static_cast<float>(i % 313) * 0.1f) * 3.0f;
    softmax_cpu_ref(h_in, h_ref, rows_small, cols_small, 0.125f, true);

    float *d_in = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, h_in.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, h_in.size() * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), h_in.size() * sizeof(float), cudaMemcpyHostToDevice));

    launch_softmax_f32(d_in, d_out, rows_small, cols_small, 0.125f, true);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> h_gpu(h_in.size());
    CUDA_CHECK(cudaMemcpy(h_gpu.data(), d_out, h_in.size() * sizeof(float), cudaMemcpyDeviceToHost));
    float err_warp = max_abs_diff(h_ref, h_gpu);

    // Large vocab softmax (block path)
    const int rows_big = 32, cols_big = 32000;
    std::vector<float> h_big_in(rows_big * cols_big), h_big_ref(rows_big * cols_big), h_big_gpu(rows_big * cols_big);
    for (size_t i = 0; i < h_big_in.size(); ++i) h_big_in[i] = std::cos(static_cast<float>(i % 509) * 0.07f) * 4.0f;
    softmax_cpu_ref(h_big_in, h_big_ref, rows_big, cols_big, 1.0f, false);

    float *d_big_in = nullptr, *d_big_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_big_in, h_big_in.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_big_out, h_big_in.size() * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_big_in, h_big_in.data(), h_big_in.size() * sizeof(float), cudaMemcpyHostToDevice));

    GpuTimer timer;
    timer.start();
    launch_softmax_f32(d_big_in, d_big_out, rows_big, cols_big, 1.0f, false);
    float ms = timer.stop_ms();
    CUDA_CHECK(cudaMemcpy(h_big_gpu.data(), d_big_out, h_big_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost));
    float err_block = max_abs_diff(h_big_ref, h_big_gpu);

    std::cout << "[Softmax] CausalWarp max_err=" << err_warp
              << " | VocabBlock32k max_err=" << err_block
              << " | time=" << ms << " ms\n";

    bool ok = (err_warp < 1e-5f) && (err_block < 1e-6f);
    std::cout << "Result: " << (ok ? "PASS" : "FAIL") << "\n";

    cudaFree(d_in); cudaFree(d_out);
    cudaFree(d_big_in); cudaFree(d_big_out);
    return ok ? 0 : 1;
}
#endif
