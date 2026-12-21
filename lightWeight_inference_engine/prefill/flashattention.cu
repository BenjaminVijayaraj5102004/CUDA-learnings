#include "common.cuh"

namespace lw {

// ---------------------------------------------------------------------------
// Turing sm_75 Tiled FlashAttention (Causal + GQA Prefill, Zero N^2 Matrix)
// - Br = 8 warps/block (1 warp per query row, 256 threads/block)
// - Bc = 16 KV rows staged in shared memory per tile
// - Q and online-softmax accumulators (O, m, l) stay in thread registers!
// ---------------------------------------------------------------------------

constexpr int FA_BR = 8;
constexpr int FA_BC = 16;
constexpr int FA_MAX_D_ITERS = 8; // Supports head_dim up to 8 * 32 = 256

template <typename T>
__global__ void flash_attention_prefill_kernel(
    const T* __restrict__ Q,
    const T* __restrict__ K,
    const T* __restrict__ V,
    T*       __restrict__ O,
    int seq_len,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    float scale,
    bool causal
) {
    extern __shared__ float smem[];
    int stride = head_dim + 4; // Pad to avoid shared bank conflicts
    float* K_tile = smem;
    float* V_tile = smem + FA_BC * stride;

    int q_head  = blockIdx.y;
    int gqa_ratio = num_q_heads / num_kv_heads;
    int kv_head = q_head / gqa_ratio;

    int warp_id = threadIdx.y; // 0..7
    int lane    = threadIdx.x; // 0..31
    int tid     = warp_id * WARP_SIZE + lane;

    int q_row = blockIdx.x * FA_BR + warp_id;
    int d_iters = (head_dim + WARP_SIZE - 1) / WARP_SIZE;

    float q_reg[FA_MAX_D_ITERS];
    float o_reg[FA_MAX_D_ITERS];
    #pragma unroll
    for (int it = 0; it < FA_MAX_D_ITERS; ++it) {
        q_reg[it] = 0.0f;
        o_reg[it] = 0.0f;
    }

    if (q_row < seq_len) {
        const T* q_ptr = Q + (static_cast<size_t>(q_row) * num_q_heads + q_head) * head_dim;
        for (int it = 0; it < d_iters; ++it) {
            int d = lane + it * WARP_SIZE;
            if (d < head_dim) {
                if constexpr (std::is_same<T, half>::value) {
                    q_reg[it] = __half2float(__ldg(&q_ptr[d]));
                } else {
                    q_reg[it] = static_cast<float>(__ldg(&q_ptr[d]));
                }
            }
        }
    }

    float m_i = -FLT_MAX;
    float l_i = 0.0f;

    int block_q_end = min(seq_len, (blockIdx.x + 1) * FA_BR);
    int max_kv_end  = causal ? block_q_end : seq_len;

    int tile_elems = FA_BC * head_dim;
    for (int kv_start = 0; kv_start < max_kv_end; kv_start += FA_BC) {
        // Cooperative load of K and V tiles into shared memory
        for (int idx = tid; idx < tile_elems; idx += FA_BR * WARP_SIZE) {
            int r = idx / head_dim;
            int d = idx % head_dim;
            int kv_pos = kv_start + r;
            if (kv_pos < seq_len) {
                size_t kv_off = (static_cast<size_t>(kv_pos) * num_kv_heads + kv_head) * head_dim + d;
                if constexpr (std::is_same<T, half>::value) {
                    K_tile[r * stride + d] = __half2float(__ldg(&K[kv_off]));
                    V_tile[r * stride + d] = __half2float(__ldg(&V[kv_off]));
                } else {
                    K_tile[r * stride + d] = static_cast<float>(__ldg(&K[kv_off]));
                    V_tile[r * stride + d] = static_cast<float>(__ldg(&V[kv_off]));
                }
            } else {
                K_tile[r * stride + d] = 0.0f;
                V_tile[r * stride + d] = 0.0f;
            }
        }
        __syncthreads();

        if (q_row < seq_len) {
            int valid_bc = min(FA_BC, seq_len - kv_start);
            for (int j = 0; j < valid_bc; ++j) {
                int kv_pos = kv_start + j;
                if (causal && kv_pos > q_row) break;

                float partial = 0.0f;
                for (int it = 0; it < d_iters; ++it) {
                    int d = lane + it * WARP_SIZE;
                    if (d < head_dim) {
                        partial += q_reg[it] * K_tile[j * stride + d];
                    }
                }
                float score = warp_reduce_sum(partial) * scale;

                float m_new = fmaxf(m_i, score);
                float alpha = (m_i < -1e20f) ? 0.0f : __expf(m_i - m_new);
                float p     = __expf(score - m_new);
                l_i = l_i * alpha + p;
                m_i = m_new;

                for (int it = 0; it < d_iters; ++it) {
                    int d = lane + it * WARP_SIZE;
                    if (d < head_dim) {
                        o_reg[it] = o_reg[it] * alpha + p * V_tile[j * stride + d];
                    }
                }
            }
        }
        __syncthreads();
    }

    if (q_row < seq_len) {
        float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        T* o_ptr = O + (static_cast<size_t>(q_row) * num_q_heads + q_head) * head_dim;
        for (int it = 0; it < d_iters; ++it) {
            int d = lane + it * WARP_SIZE;
            if (d < head_dim) {
                float val = o_reg[it] * inv_l;
                if constexpr (std::is_same<T, half>::value) {
                    o_ptr[d] = __float2half(val);
                } else {
                    o_ptr[d] = val;
                }
            }
        }
    }
}

void launch_flash_attention_f32(
    const float* d_Q,
    const float* d_K,
    const float* d_V,
    float* d_O,
    int seq_len,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    float scale,
    bool causal,
    cudaStream_t stream
) {
    dim3 block(WARP_SIZE, FA_BR);
    dim3 grid((seq_len + FA_BR - 1) / FA_BR, num_q_heads);
    size_t smem_bytes = 2ULL * FA_BC * (head_dim + 4) * sizeof(float);
    flash_attention_prefill_kernel<float><<<grid, block, smem_bytes, stream>>>(
        d_Q, d_K, d_V, d_O, seq_len, num_q_heads, num_kv_heads, head_dim, scale, causal
    );
    CUDA_CHECK_LAST();
}

void launch_flash_attention_f16(
    const half* d_Q,
    const half* d_K,
    const half* d_V,
    half* d_O,
    int seq_len,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    float scale,
    bool causal,
    cudaStream_t stream
) {
    dim3 block(WARP_SIZE, FA_BR);
    dim3 grid((seq_len + FA_BR - 1) / FA_BR, num_q_heads);
    size_t smem_bytes = 2ULL * FA_BC * (head_dim + 4) * sizeof(float);
    flash_attention_prefill_kernel<half><<<grid, block, smem_bytes, stream>>>(
        d_Q, d_K, d_V, d_O, seq_len, num_q_heads, num_kv_heads, head_dim, scale, causal
    );
    CUDA_CHECK_LAST();
}

} // namespace lw

#ifndef ENGINE_LIB
static void attention_cpu_ref(
    const std::vector<float>& Q,
    const std::vector<float>& K,
    const std::vector<float>& V,
    std::vector<float>& O,
    int seq_len,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    float scale,
    bool causal
) {
    int gqa = num_q_heads / num_kv_heads;
    std::vector<float> scores(seq_len);

    for (int h = 0; h < num_q_heads; ++h) {
        int kvh = h / gqa;
        for (int qi = 0; qi < seq_len; ++qi) {
            int max_k = causal ? (qi + 1) : seq_len;
            float m = -FLT_MAX;
            for (int ki = 0; ki < max_k; ++ki) {
                double dot = 0.0;
                for (int d = 0; d < head_dim; ++d) {
                    float qv = Q[(qi * num_q_heads + h) * head_dim + d];
                    float kv = K[(ki * num_kv_heads + kvh) * head_dim + d];
                    dot += static_cast<double>(qv) * kv;
                }
                scores[ki] = static_cast<float>(dot) * scale;
                m = std::max(m, scores[ki]);
            }
            double l = 0.0;
            for (int ki = 0; ki < max_k; ++ki) {
                scores[ki] = std::exp(scores[ki] - m);
                l += scores[ki];
            }
            for (int d = 0; d < head_dim; ++d) {
                double acc = 0.0;
                for (int ki = 0; ki < max_k; ++ki) {
                    float vv = V[(ki * num_kv_heads + kvh) * head_dim + d];
                    acc += static_cast<double>(scores[ki]) * vv;
                }
                O[(qi * num_q_heads + h) * head_dim + d] = static_cast<float>(acc / l);
            }
        }
    }
}

int main() {
    using namespace lw;

    const int seq_len      = 128;
    const int num_q_heads  = 12;
    const int num_kv_heads = 4; // GQA 3:1
    const int head_dim     = 64;
    const float scale      = 1.0f / std::sqrt(static_cast<float>(head_dim));

    std::vector<float> h_Q(seq_len * num_q_heads * head_dim);
    std::vector<float> h_K(seq_len * num_kv_heads * head_dim);
    std::vector<float> h_V(seq_len * num_kv_heads * head_dim);
    std::vector<float> h_O_ref(h_Q.size()), h_O_gpu(h_Q.size());

    for (size_t i = 0; i < h_Q.size(); ++i) h_Q[i] = std::sin(static_cast<float>(i % 197) * 0.041f);
    for (size_t i = 0; i < h_K.size(); ++i) h_K[i] = std::cos(static_cast<float>(i % 173) * 0.037f);
    for (size_t i = 0; i < h_V.size(); ++i) h_V[i] = std::sin(static_cast<float>(i % 149) * 0.053f);

    attention_cpu_ref(h_Q, h_K, h_V, h_O_ref, seq_len, num_q_heads, num_kv_heads, head_dim, scale, true);

    float *d_Q = nullptr, *d_K = nullptr, *d_V = nullptr, *d_O = nullptr;
    CUDA_CHECK(cudaMalloc(&d_Q, h_Q.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_K, h_K.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_V, h_V.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_O, h_O_gpu.size() * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_Q, h_Q.data(), h_Q.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_K, h_K.data(), h_K.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_V, h_V.data(), h_V.size() * sizeof(float), cudaMemcpyHostToDevice));

    launch_flash_attention_f32(d_Q, d_K, d_V, d_O, seq_len, num_q_heads, num_kv_heads, head_dim, scale, true);
    GpuTimer timer;
    timer.start();
    for (int it = 0; it < 20; ++it) {
        launch_flash_attention_f32(d_Q, d_K, d_V, d_O, seq_len, num_q_heads, num_kv_heads, head_dim, scale, true);
    }
    float ms = timer.stop_ms() / 20.0f;

    CUDA_CHECK(cudaMemcpy(h_O_gpu.data(), d_O, h_O_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost));
    float err_f32 = max_abs_diff(h_O_ref, h_O_gpu);

    // FP16 verification
    std::vector<half> h_Q16(h_Q.size()), h_K16(h_K.size()), h_V16(h_V.size()), h_O16(h_Q.size());
    for (size_t i = 0; i < h_Q.size(); ++i) h_Q16[i] = __float2half(h_Q[i]);
    for (size_t i = 0; i < h_K.size(); ++i) {
        h_K16[i] = __float2half(h_K[i]);
        h_V16[i] = __float2half(h_V[i]);
    }
    half *d_Q16 = nullptr, *d_K16 = nullptr, *d_V16 = nullptr, *d_O16 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_Q16, h_Q16.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_K16, h_K16.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_V16, h_V16.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_O16, h_O16.size() * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_Q16, h_Q16.data(), h_Q16.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_K16, h_K16.data(), h_K16.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_V16, h_V16.data(), h_V16.size() * sizeof(half), cudaMemcpyHostToDevice));

    launch_flash_attention_f16(d_Q16, d_K16, d_V16, d_O16, seq_len, num_q_heads, num_kv_heads, head_dim, scale, true);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_O16.data(), d_O16, h_O16.size() * sizeof(half), cudaMemcpyDeviceToHost));
    std::vector<float> h_O16_f(h_O16.size());
    for (size_t i = 0; i < h_O16.size(); ++i) h_O16_f[i] = __half2float(h_O16[i]);
    float err_f16 = max_abs_diff(h_O_ref, h_O16_f);

    std::cout << "[FlashAttention] GQA Causal F32 max_err=" << err_f32
              << " | F16 max_err=" << err_f16
              << " | time=" << ms << " ms\n";

    bool ok = (err_f32 < 1e-5f) && (err_f16 < 5e-3f);
    std::cout << "Result: " << (ok ? "PASS" : "FAIL") << "\n";

    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O);
    cudaFree(d_Q16); cudaFree(d_K16); cudaFree(d_V16); cudaFree(d_O16);
    return ok ? 0 : 1;
}
#endif
