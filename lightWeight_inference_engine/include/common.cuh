#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <chrono>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace lw {

// ---------------------------------------------------------------------------
// Turing sm_75 (GTX 1650 / TU117) Architecture & Quantization Constants
// ---------------------------------------------------------------------------
constexpr int WARP_SIZE = 32;
constexpr unsigned int FULL_WARP_MASK = 0xFFFFFFFFu;
constexpr int TURING_SM_COUNT = 14;
constexpr int DEFAULT_BLOCK_SIZE = 256;

// Quantization group sizes (aligned for 128-bit uint4/int4 coalesced loads)
constexpr int QK4 = 32; // 32 x INT4 = 16 bytes = 1 x uint4
constexpr int QK8 = 32; // 32 x INT8 = 32 bytes = 2 x int4

enum class QuantType : int {
    FP32 = 0,
    FP16 = 1,
    Q8_0 = 2,
    Q4_0 = 3, // Symmetric INT4:  w = d * (u - 8), u in [0, 15]
    Q4_1 = 4  // Asymmetric INT4: w = d * u + m,       u in [0, 15]
};

// ---------------------------------------------------------------------------
// Error Checking Macros
// ---------------------------------------------------------------------------
#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err__ = (call);                                            \
        if (err__ != cudaSuccess) {                                            \
            std::fprintf(stderr, "CUDA Error at %s:%d -> %s (%d)\n",           \
                         __FILE__, __LINE__, cudaGetErrorString(err__),        \
                         static_cast<int>(err__));                             \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                      \
    } while (0)

#define CUDA_CHECK_LAST()                                                      \
    do {                                                                       \
        cudaError_t err__ = cudaGetLastError();                                \
        if (err__ != cudaSuccess) {                                            \
            std::fprintf(stderr, "CUDA Kernel Launch Error at %s:%d -> %s\n",  \
                         __FILE__, __LINE__, cudaGetErrorString(err__));       \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                      \
    } while (0)

// ---------------------------------------------------------------------------
// Device Helper Functions (Optimized for Turing sm_75)
// ---------------------------------------------------------------------------

__device__ __forceinline__ int dp4a(int a, int b, int c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
    return __dp4a(a, b, c);
#else
    int acc = c;
    const int8_t* pa = reinterpret_cast<const int8_t*>(&a);
    const int8_t* pb = reinterpret_cast<const int8_t*>(&b);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        acc += static_cast<int>(pa[i]) * static_cast<int>(pb[i]);
    }
    return acc;
#endif
}

__device__ __forceinline__ int pack_int8x4(int8_t a, int8_t b, int8_t c, int8_t d) {
    uint32_t u = (static_cast<uint32_t>(static_cast<uint8_t>(a))) |
                 (static_cast<uint32_t>(static_cast<uint8_t>(b)) << 8) |
                 (static_cast<uint32_t>(static_cast<uint8_t>(c)) << 16) |
                 (static_cast<uint32_t>(static_cast<uint8_t>(d)) << 24);
    return static_cast<int>(u);
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = WARP_SIZE >> 1; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(FULL_WARP_MASK, val, offset);
    }
    return val;
}

__device__ __forceinline__ int warp_reduce_sum_int(int val) {
    #pragma unroll
    for (int offset = WARP_SIZE >> 1; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(FULL_WARP_MASK, val, offset);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
    #pragma unroll
    for (int offset = WARP_SIZE >> 1; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(FULL_WARP_MASK, val, offset));
    }
    return val;
}

template <int BLOCK_SIZE>
__device__ __forceinline__ float block_reduce_sum(float val) {
    static_assert(BLOCK_SIZE % WARP_SIZE == 0 && BLOCK_SIZE <= 1024,
                  "BLOCK_SIZE must be a multiple of 32 and <= 1024");
    constexpr int NUM_WARPS = BLOCK_SIZE / WARP_SIZE;
    __shared__ float shared[NUM_WARPS];

    int lane = threadIdx.x & (WARP_SIZE - 1);
    int wid  = threadIdx.x >> 5;

    val = warp_reduce_sum(val);
    if (lane == 0) {
        shared[wid] = val;
    }
    __syncthreads();

    float total = (threadIdx.x < NUM_WARPS) ? shared[lane] : 0.0f;
    if (wid == 0) {
        total = warp_reduce_sum(total);
        if (lane == 0) {
            shared[0] = total;
        }
    }
    __syncthreads();
    return shared[0];
}

template <int BLOCK_SIZE>
__device__ __forceinline__ float block_reduce_max(float val) {
    static_assert(BLOCK_SIZE % WARP_SIZE == 0 && BLOCK_SIZE <= 1024,
                  "BLOCK_SIZE must be a multiple of 32 and <= 1024");
    constexpr int NUM_WARPS = BLOCK_SIZE / WARP_SIZE;
    __shared__ float shared[NUM_WARPS];

    int lane = threadIdx.x & (WARP_SIZE - 1);
    int wid  = threadIdx.x >> 5;

    val = warp_reduce_max(val);
    if (lane == 0) {
        shared[wid] = val;
    }
    __syncthreads();

    float max_v = (threadIdx.x < NUM_WARPS) ? shared[lane] : -FLT_MAX;
    if (wid == 0) {
        max_v = warp_reduce_max(max_v);
        if (lane == 0) {
            shared[0] = max_v;
        }
    }
    __syncthreads();
    return shared[0];
}

__device__ __forceinline__ float fast_silu(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ int8_t quantize_val_q8(float val, float inv_scale) {
    int q = __float2int_rn(val * inv_scale);
    q = max(-127, min(127, q));
    return static_cast<int8_t>(q);
}

// ---------------------------------------------------------------------------
// Quantized Tensor Descriptors (SoA Layout for Coalesced 128-bit GPU Loads)
// ---------------------------------------------------------------------------
// Group size is fixed to QK4 = QK8 = 32.
// Q4 nibble packing per 32-element group (16 bytes = 4 x uint32_t = 1 x uint4):
//   byte j (j = 0..15):
//     low  nibble (bits 0..3) = element j
//     high nibble (bits 4..7) = element j + 16
// Thus for word w_i (i = 0..3):
//   (w_i & 0x0F0F0F0Fu)        yields elements {4i+0, 4i+1, 4i+2, 4i+3}
//   ((w_i >> 4) & 0x0F0F0F0Fu) yields elements {16+4i+0 .. 16+4i+3}
// ---------------------------------------------------------------------------

struct Q4Tensor {
    uint8_t* data   = nullptr; // [rows, cols / 2] bytes
    half*    scales = nullptr; // [rows, cols / QK4]
    half*    mins   = nullptr; // [rows, cols / QK4] (nullptr for symmetric Q4_0)
    int      rows   = 0;
    int      cols   = 0;       // Must be multiple of QK4 (32)
    bool     is_asym = false;
};

struct Q8Tensor {
    int8_t*  data       = nullptr; // [rows, cols]
    half*    scales     = nullptr; // [rows, cols / QK8]
    int32_t* group_sums = nullptr; // [rows, cols / QK8] sum of int8 elements in group
    int      rows       = 0;
    int      cols       = 0;       // Must be multiple of QK8 (32)
};

// ---------------------------------------------------------------------------
// Shared GPU Dynamic Activation Quantization Kernel (FP32 / FP16 -> Q8)
// 1 Warp (32 threads) processes 1 group of QK8 = 32 elements.
// ---------------------------------------------------------------------------
template <typename T>
__global__ void quantize_to_q8_kernel(
    const T* __restrict__ input,
    int8_t*  __restrict__ qdata,
    half*    __restrict__ scales,
    int32_t* __restrict__ group_sums,
    int rows,
    int cols
) {
    int groups_per_row = cols / QK8;
    int global_warp    = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane           = threadIdx.x & (WARP_SIZE - 1);

    int total_groups = rows * groups_per_row;
    if (global_warp >= total_groups) return;

    int row   = global_warp / groups_per_row;
    int group = global_warp % groups_per_row;

    int idx = row * cols + group * QK8 + lane;
    float v = 0.0f;
    if constexpr (std::is_same<T, half>::value) {
        v = __half2float(input[idx]);
    } else {
        v = static_cast<float>(input[idx]);
    }

    float amax = warp_reduce_max(fabsf(v));
    float d = amax / 127.0f;
    float inv_d = (d > 0.0f) ? (127.0f / amax) : 0.0f;

    int8_t q = quantize_val_q8(v, inv_d);
    qdata[idx] = q;

    int sum = warp_reduce_sum_int(static_cast<int>(q));
    if (lane == 0) {
        scales[global_warp] = __float2half(d);
        if (group_sums != nullptr) {
            group_sums[global_warp] = sum;
        }
    }
}

inline void launch_quantize_f32_to_q8(
    const float* d_input,
    Q8Tensor& out_q8,
    cudaStream_t stream = nullptr
) {
    int total_groups = out_q8.rows * (out_q8.cols / QK8);
    int warps_per_block = DEFAULT_BLOCK_SIZE / WARP_SIZE; // 8 warps
    int blocks = (total_groups + warps_per_block - 1) / warps_per_block;
    quantize_to_q8_kernel<float><<<blocks, DEFAULT_BLOCK_SIZE, 0, stream>>>(
        d_input, out_q8.data, out_q8.scales, out_q8.group_sums,
        out_q8.rows, out_q8.cols
    );
    CUDA_CHECK_LAST();
}

inline void launch_quantize_f16_to_q8(
    const half* d_input,
    Q8Tensor& out_q8,
    cudaStream_t stream = nullptr
) {
    int total_groups = out_q8.rows * (out_q8.cols / QK8);
    int warps_per_block = DEFAULT_BLOCK_SIZE / WARP_SIZE;
    int blocks = (total_groups + warps_per_block - 1) / warps_per_block;
    quantize_to_q8_kernel<half><<<blocks, DEFAULT_BLOCK_SIZE, 0, stream>>>(
        d_input, out_q8.data, out_q8.scales, out_q8.group_sums,
        out_q8.rows, out_q8.cols
    );
    CUDA_CHECK_LAST();
}

// ---------------------------------------------------------------------------
// Host Memory & Quantization Utilities (Used by Tests & Weight Loaders)
// ---------------------------------------------------------------------------
inline Q4Tensor alloc_q4_device(int rows, int cols, bool is_asym = false) {
    if (cols % QK4 != 0) {
        throw std::invalid_argument("Q4Tensor cols must be a multiple of 32");
    }
    Q4Tensor t;
    t.rows = rows;
    t.cols = cols;
    t.is_asym = is_asym;
    size_t data_bytes  = static_cast<size_t>(rows) * (cols / 2);
    size_t scale_bytes = static_cast<size_t>(rows) * (cols / QK4) * sizeof(half);
    CUDA_CHECK(cudaMalloc(&t.data, data_bytes));
    CUDA_CHECK(cudaMalloc(&t.scales, scale_bytes));
    if (is_asym) {
        CUDA_CHECK(cudaMalloc(&t.mins, scale_bytes));
    }
    return t;
}

inline void free_q4_device(Q4Tensor& t) {
    if (t.data)   cudaFree(t.data);
    if (t.scales) cudaFree(t.scales);
    if (t.mins)   cudaFree(t.mins);
    t.data = nullptr;
    t.scales = nullptr;
    t.mins = nullptr;
}

inline Q8Tensor alloc_q8_device(int rows, int cols, bool alloc_sums = true) {
    if (cols % QK8 != 0) {
        throw std::invalid_argument("Q8Tensor cols must be a multiple of 32");
    }
    Q8Tensor t;
    t.rows = rows;
    t.cols = cols;
    size_t data_bytes  = static_cast<size_t>(rows) * cols * sizeof(int8_t);
    size_t scale_bytes = static_cast<size_t>(rows) * (cols / QK8) * sizeof(half);
    CUDA_CHECK(cudaMalloc(&t.data, data_bytes));
    CUDA_CHECK(cudaMalloc(&t.scales, scale_bytes));
    if (alloc_sums) {
        size_t sum_bytes = static_cast<size_t>(rows) * (cols / QK8) * sizeof(int32_t);
        CUDA_CHECK(cudaMalloc(&t.group_sums, sum_bytes));
    }
    return t;
}

inline void free_q8_device(Q8Tensor& t) {
    if (t.data)       cudaFree(t.data);
    if (t.scales)     cudaFree(t.scales);
    if (t.group_sums) cudaFree(t.group_sums);
    t.data = nullptr;
    t.scales = nullptr;
    t.group_sums = nullptr;
}

inline void quantize_f32_to_q4_host(
    const float* src,
    int rows,
    int cols,
    bool is_asym,
    std::vector<uint8_t>& out_qdata,
    std::vector<half>& out_scales,
    std::vector<half>& out_mins
) {
    int groups_per_row = cols / QK4;
    out_qdata.assign(static_cast<size_t>(rows) * (cols / 2), 0);
    out_scales.resize(static_cast<size_t>(rows) * groups_per_row);
    if (is_asym) {
        out_mins.resize(static_cast<size_t>(rows) * groups_per_row);
    } else {
        out_mins.clear();
    }

    for (int r = 0; r < rows; ++r) {
        for (int g = 0; g < groups_per_row; ++g) {
            const float* grp = src + static_cast<size_t>(r) * cols + g * QK4;
            uint8_t* dst_bytes = out_qdata.data() + (static_cast<size_t>(r) * groups_per_row + g) * 16;
            size_t s_idx = static_cast<size_t>(r) * groups_per_row + g;

            if (!is_asym) {
                float amax = 0.0f;
                for (int i = 0; i < QK4; ++i) {
                    amax = std::max(amax, std::fabs(grp[i]));
                }
                float d = amax / 7.0f;
                float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
                out_scales[s_idx] = __float2half(d);

                for (int j = 0; j < 16; ++j) {
                    int u_lo = std::max(0, std::min(15, static_cast<int>(std::lrintf(grp[j] * inv_d)) + 8));
                    int u_hi = std::max(0, std::min(15, static_cast<int>(std::lrintf(grp[j + 16] * inv_d)) + 8));
                    dst_bytes[j] = static_cast<uint8_t>((u_lo & 0xF) | ((u_hi & 0xF) << 4));
                }
            } else {
                float min_v = grp[0];
                float max_v = grp[0];
                for (int i = 1; i < QK4; ++i) {
                    min_v = std::min(min_v, grp[i]);
                    max_v = std::max(max_v, grp[i]);
                }
                float d = (max_v - min_v) / 15.0f;
                float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
                out_scales[s_idx] = __float2half(d);
                out_mins[s_idx]   = __float2half(min_v);

                for (int j = 0; j < 16; ++j) {
                    int u_lo = (inv_d > 0.0f) ? std::max(0, std::min(15, static_cast<int>(std::lrintf((grp[j] - min_v) * inv_d)))) : 0;
                    int u_hi = (inv_d > 0.0f) ? std::max(0, std::min(15, static_cast<int>(std::lrintf((grp[j + 16] - min_v) * inv_d)))) : 0;
                    dst_bytes[j] = static_cast<uint8_t>((u_lo & 0xF) | ((u_hi & 0xF) << 4));
                }
            }
        }
    }
}

inline void quantize_f32_to_q8_host(
    const float* src,
    int rows,
    int cols,
    std::vector<int8_t>& out_qdata,
    std::vector<half>& out_scales,
    std::vector<int32_t>& out_sums
) {
    int groups_per_row = cols / QK8;
    out_qdata.resize(static_cast<size_t>(rows) * cols);
    out_scales.resize(static_cast<size_t>(rows) * groups_per_row);
    out_sums.resize(static_cast<size_t>(rows) * groups_per_row);

    for (int r = 0; r < rows; ++r) {
        for (int g = 0; g < groups_per_row; ++g) {
            const float* grp = src + static_cast<size_t>(r) * cols + g * QK8;
            int8_t* dst = out_qdata.data() + static_cast<size_t>(r) * cols + g * QK8;
            float amax = 0.0f;
            for (int i = 0; i < QK8; ++i) {
                amax = std::max(amax, std::fabs(grp[i]));
            }
            float d = amax / 127.0f;
            float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
            int32_t sum = 0;
            for (int i = 0; i < QK8; ++i) {
                int q = std::max(-127, std::min(127, static_cast<int>(std::lrintf(grp[i] * inv_d))));
                dst[i] = static_cast<int8_t>(q);
                sum += q;
            }
            size_t s_idx = static_cast<size_t>(r) * groups_per_row + g;
            out_scales[s_idx] = __float2half(d);
            out_sums[s_idx]   = sum;
        }
    }
}

inline void upload_q4_host_to_device(
    const float* src_f32,
    Q4Tensor& dst_dev
) {
    std::vector<uint8_t> h_q;
    std::vector<half> h_s, h_m;
    quantize_f32_to_q4_host(src_f32, dst_dev.rows, dst_dev.cols, dst_dev.is_asym, h_q, h_s, h_m);
    CUDA_CHECK(cudaMemcpy(dst_dev.data, h_q.data(), h_q.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dst_dev.scales, h_s.data(), h_s.size() * sizeof(half), cudaMemcpyHostToDevice));
    if (dst_dev.is_asym && dst_dev.mins) {
        CUDA_CHECK(cudaMemcpy(dst_dev.mins, h_m.data(), h_m.size() * sizeof(half), cudaMemcpyHostToDevice));
    }
}

inline void upload_q8_host_to_device(
    const float* src_f32,
    Q8Tensor& dst_dev
) {
    std::vector<int8_t> h_q;
    std::vector<half> h_s;
    std::vector<int32_t> h_sums;
    quantize_f32_to_q8_host(src_f32, dst_dev.rows, dst_dev.cols, h_q, h_s, h_sums);
    CUDA_CHECK(cudaMemcpy(dst_dev.data, h_q.data(), h_q.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dst_dev.scales, h_s.data(), h_s.size() * sizeof(half), cudaMemcpyHostToDevice));
    if (dst_dev.group_sums) {
        CUDA_CHECK(cudaMemcpy(dst_dev.group_sums, h_sums.data(), h_sums.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    }
}

inline std::vector<float> dequantize_q4_to_f32_host(
    const std::vector<uint8_t>& qdata,
    const std::vector<half>& scales,
    const std::vector<half>& mins,
    int rows,
    int cols,
    bool is_asym
) {
    std::vector<float> out(static_cast<size_t>(rows) * cols);
    int groups_per_row = cols / QK4;
    for (int r = 0; r < rows; ++r) {
        for (int g = 0; g < groups_per_row; ++g) {
            size_t s_idx = static_cast<size_t>(r) * groups_per_row + g;
            float d = __half2float(scales[s_idx]);
            float m = is_asym ? __half2float(mins[s_idx]) : (-8.0f * d);
            const uint8_t* src_b = qdata.data() + s_idx * 16;
            float* dst = out.data() + static_cast<size_t>(r) * cols + g * QK4;
            for (int j = 0; j < 16; ++j) {
                uint8_t b = src_b[j];
                dst[j]      = d * static_cast<float>(b & 0xF) + m;
                dst[j + 16] = d * static_cast<float>((b >> 4) & 0xF) + m;
            }
        }
    }
    return out;
}

inline std::vector<float> dequantize_q8_to_f32_host(
    const std::vector<int8_t>& qdata,
    const std::vector<half>& scales,
    int rows,
    int cols
) {
    std::vector<float> out(static_cast<size_t>(rows) * cols);
    int groups_per_row = cols / QK8;
    for (int r = 0; r < rows; ++r) {
        for (int g = 0; g < groups_per_row; ++g) {
            size_t s_idx = static_cast<size_t>(r) * groups_per_row + g;
            float d = __half2float(scales[s_idx]);
            const int8_t* src = qdata.data() + static_cast<size_t>(r) * cols + g * QK8;
            float* dst = out.data() + static_cast<size_t>(r) * cols + g * QK8;
            for (int i = 0; i < QK8; ++i) {
                dst[i] = d * static_cast<float>(src[i]);
            }
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// Benchmark & Verification Helpers
// ---------------------------------------------------------------------------
class GpuTimer {
public:
    GpuTimer() {
        CUDA_CHECK(cudaEventCreate(&start_));
        CUDA_CHECK(cudaEventCreate(&stop_));
    }
    ~GpuTimer() {
        cudaEventDestroy(start_);
        cudaEventDestroy(stop_);
    }
    void start(cudaStream_t stream = nullptr) {
        CUDA_CHECK(cudaEventRecord(start_, stream));
    }
    float stop_ms(cudaStream_t stream = nullptr) {
        CUDA_CHECK(cudaEventRecord(stop_, stream));
        CUDA_CHECK(cudaEventSynchronize(stop_));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start_, stop_));
        return ms;
    }
private:
    cudaEvent_t start_{};
    cudaEvent_t stop_{};
};

inline float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float m = 0.0f;
    size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        m = std::max(m, std::fabs(a[i] - b[i]));
    }
    return m;
}

inline float cosine_similarity(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    if (na <= 0.0 || nb <= 0.0) return 0.0f;
    return static_cast<float>(dot / (std::sqrt(na) * std::sqrt(nb)));
}

// ---------------------------------------------------------------------------
// Engine Module Launch Declarations (Defined in prefill/*.cu and decode/*.cu)
// ---------------------------------------------------------------------------

// prefill/Embedding.cu
void launch_embedding_f32(const int* d_tokens, const float* d_table, float* d_out, int seq_len, int d_model, int vocab_size, cudaStream_t stream = nullptr);
void launch_embedding_q8(const int* d_tokens, const Q8Tensor& table, float* d_out, int seq_len, cudaStream_t stream = nullptr);
void launch_embedding_q4(const int* d_tokens, const Q4Tensor& table, float* d_out, int seq_len, cudaStream_t stream = nullptr);

// prefill/RMSnorm.cu
void launch_rmsnorm_f32(const float* d_in, float* d_out, const float* d_gamma, float eps, int num_tokens, int hidden_dim, cudaStream_t stream = nullptr);
void launch_rmsnorm_f16(const half* d_in, half* d_out, const half* d_gamma, float eps, int num_tokens, int hidden_dim, cudaStream_t stream = nullptr);
void launch_rmsnorm_quant_q8(const float* d_in, Q8Tensor& out_q8, const float* d_gamma, float eps, int num_tokens, int hidden_dim, cudaStream_t stream = nullptr);

// prefill/Rope.cu
void launch_rope_prefill_f32(float* d_q, float* d_k, const float* d_inv_freq, const int* d_positions, int seq_len, int num_q_heads, int num_kv_heads, int head_dim, int start_pos = 0, bool interleaved = true, cudaStream_t stream = nullptr);
void launch_rope_prefill_f16(half* d_q, half* d_k, const float* d_inv_freq, const int* d_positions, int seq_len, int num_q_heads, int num_kv_heads, int head_dim, int start_pos = 0, bool interleaved = true, cudaStream_t stream = nullptr);

// prefill/resuidal.cu
void launch_residual_add_f32(const float* d_x, const float* d_res, float* d_out, int total_elems, cudaStream_t stream = nullptr);
void launch_residual_add_f16(const half* d_x, const half* d_res, half* d_out, int total_elems, cudaStream_t stream = nullptr);
void launch_fused_add_rmsnorm_f32(float* d_hidden, const float* d_res, float* d_norm_out, const float* d_gamma, float eps, int num_tokens, int hidden_dim, cudaStream_t stream = nullptr);

// prefill/gemm.cu
void launch_gemm_w8a8_dp4a(const Q8Tensor& A, const Q8Tensor& W, float* d_C, int M, int N, int K, cudaStream_t stream = nullptr);
void launch_gemm_w4a8_dp4a(const Q8Tensor& A, const Q4Tensor& W, float* d_C, int M, int N, int K, cudaStream_t stream = nullptr);
void launch_gemm_w4a16(const half* d_A, const Q4Tensor& W, float* d_C, int M, int N, int K, cudaStream_t stream = nullptr);

// prefill/softmax.cu
void launch_softmax_f32(const float* d_in, float* d_out, int rows, int cols, float scale = 1.0f, bool causal = false, int causal_offset = 0, cudaStream_t stream = nullptr);
void launch_softmax_f16(const half* d_in, half* d_out, int rows, int cols, float scale = 1.0f, bool causal = false, int causal_offset = 0, cudaStream_t stream = nullptr);

// prefill/flashattention.cu
void launch_flash_attention_f32(const float* d_Q, const float* d_K, const float* d_V, float* d_O, int seq_len, int num_q_heads, int num_kv_heads, int head_dim, float scale, bool causal = true, cudaStream_t stream = nullptr);
void launch_flash_attention_f16(const half* d_Q, const half* d_K, const half* d_V, half* d_O, int seq_len, int num_q_heads, int num_kv_heads, int head_dim, float scale, bool causal = true, cudaStream_t stream = nullptr);

// prefill/Swiglu.cu
void launch_swiglu_act_f32(const float* d_gate, const float* d_up, float* d_out, int total_elems, cudaStream_t stream = nullptr);
void launch_swiglu_act_f16(const half* d_gate, const half* d_up, half* d_out, int total_elems, cudaStream_t stream = nullptr);
void launch_swiglu_q4_fused(const Q8Tensor& x_q8, const Q4Tensor& W_gate, const Q4Tensor& W_up, float* d_out, int M, int d_ff, int d_model, cudaStream_t stream = nullptr);

// decode/Q4Gemv.cu
void launch_q4_gemv_dp4a(const Q8Tensor& x_q8, const Q4Tensor& W_q4, float* d_y, int N, int K, cudaStream_t stream = nullptr);
void launch_q4_gemv_f16(const half* d_x, const Q4Tensor& W_q4, float* d_y, int N, int K, cudaStream_t stream = nullptr);
void launch_q8_gemv_dp4a(const Q8Tensor& x_q8, const Q8Tensor& W_q8, float* d_y, int N, int K, cudaStream_t stream = nullptr);

// decode/KVCache.cu
struct PagedKVCache {
    int num_blocks   = 0;
    int block_size   = 16;
    int num_kv_heads = 0;
    int head_dim     = 0;
    bool use_int8    = false;

    half*   k_pool_f16 = nullptr;
    half*   v_pool_f16 = nullptr;
    int8_t* k_pool_q8  = nullptr;
    int8_t* v_pool_q8  = nullptr;
    half*   k_scales   = nullptr; // [num_blocks, num_kv_heads, block_size]
    half*   v_scales   = nullptr;
};

inline PagedKVCache alloc_paged_kv_cache(
    int num_blocks,
    int block_size,
    int num_kv_heads,
    int head_dim,
    bool use_int8
) {
    PagedKVCache c;
    c.num_blocks   = num_blocks;
    c.block_size   = block_size;
    c.num_kv_heads = num_kv_heads;
    c.head_dim     = head_dim;
    c.use_int8     = use_int8;

    size_t elems = static_cast<size_t>(num_blocks) * num_kv_heads * block_size * head_dim;
    if (use_int8) {
        size_t scale_elems = static_cast<size_t>(num_blocks) * num_kv_heads * block_size;
        CUDA_CHECK(cudaMalloc(&c.k_pool_q8, elems * sizeof(int8_t)));
        CUDA_CHECK(cudaMalloc(&c.v_pool_q8, elems * sizeof(int8_t)));
        CUDA_CHECK(cudaMalloc(&c.k_scales, scale_elems * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&c.v_scales, scale_elems * sizeof(half)));
    } else {
        CUDA_CHECK(cudaMalloc(&c.k_pool_f16, elems * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&c.v_pool_f16, elems * sizeof(half)));
    }
    return c;
}

inline void free_paged_kv_cache(PagedKVCache& c) {
    if (c.k_pool_f16) cudaFree(c.k_pool_f16);
    if (c.v_pool_f16) cudaFree(c.v_pool_f16);
    if (c.k_pool_q8)  cudaFree(c.k_pool_q8);
    if (c.v_pool_q8)  cudaFree(c.v_pool_q8);
    if (c.k_scales)   cudaFree(c.k_scales);
    if (c.v_scales)   cudaFree(c.v_scales);
    c = PagedKVCache{};
}
void launch_kv_cache_append_f32(PagedKVCache& cache, const float* d_k_new, const float* d_v_new, const int* d_slot_mapping, int num_tokens, cudaStream_t stream = nullptr);
void launch_kv_cache_append_f16(PagedKVCache& cache, const half* d_k_new, const half* d_v_new, const int* d_slot_mapping, int num_tokens, cudaStream_t stream = nullptr);

// decode/PagedAttention.cu
void launch_paged_attention(const float* d_q, const PagedKVCache& cache, const int* d_block_tables, const int* d_seq_lens, float* d_out, int batch_size, int num_q_heads, int max_num_blocks_per_seq, float scale, cudaStream_t stream = nullptr);

// decode/FlashDecoding.cu
void launch_flash_decoding(const float* d_q, const PagedKVCache& cache, const int* d_block_tables, const int* d_seq_lens, float* d_partial_o, float* d_partial_lse, float* d_out, int batch_size, int num_q_heads, int max_num_blocks_per_seq, int num_splits, float scale, cudaStream_t stream = nullptr);

// decode/sampler.cu
void launch_sample_greedy(const float* d_logits, int* d_out_tokens, int batch_size, int vocab_size, cudaStream_t stream = nullptr);
void launch_sample_top_kp(float* d_logits, int* d_out_tokens, int batch_size, int vocab_size, float temperature, int top_k, float top_p, uint64_t seed, cudaStream_t stream = nullptr);

} // namespace lw
