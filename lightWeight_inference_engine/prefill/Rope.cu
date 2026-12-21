#include "common.cuh"

namespace lw {

// ---------------------------------------------------------------------------
// Turing sm_75 Fused Q/K Rotary Position Embedding (RoPE)
// - Supports GQA (num_q_heads >= num_kv_heads) in a single launch
// - Supports both Interleaved (2i, 2i+1) and NeoX/Half-Split (i, i + d/2)
// - Uses __sincosf SFU instruction on Turing sm_75
// ---------------------------------------------------------------------------

template <typename T>
__global__ void rope_prefill_kernel(
    T*           __restrict__ q,
    T*           __restrict__ k,
    const float* __restrict__ inv_freq,
    const int*   __restrict__ positions,
    int seq_len,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int start_pos,
    bool interleaved
) {
    int token_idx = blockIdx.z;
    int head_idx  = blockIdx.y;
    int half_d    = head_dim >> 1;
    int pair_idx  = blockIdx.x * blockDim.x + threadIdx.x;

    if (token_idx >= seq_len || pair_idx >= half_d) return;

    int pos = (positions != nullptr) ? positions[token_idx] : (start_pos + token_idx);
    float angle = static_cast<float>(pos) * __ldg(&inv_freq[pair_idx]);

    float sin_v, cos_v;
    __sincosf(angle, &sin_v, &cos_v);

    T* target = nullptr;
    if (head_idx < num_q_heads) {
        target = q + (static_cast<size_t>(token_idx) * num_q_heads + head_idx) * head_dim;
    } else if (k != nullptr && head_idx < num_q_heads + num_kv_heads) {
        int kv_h = head_idx - num_q_heads;
        target = k + (static_cast<size_t>(token_idx) * num_kv_heads + kv_h) * head_dim;
    } else {
        return;
    }

    int idx0 = interleaved ? (2 * pair_idx) : pair_idx;
    int idx1 = interleaved ? (2 * pair_idx + 1) : (pair_idx + half_d);

    float x0, x1;
    if constexpr (std::is_same<T, half>::value) {
        x0 = __half2float(target[idx0]);
        x1 = __half2float(target[idx1]);
        target[idx0] = __float2half(x0 * cos_v - x1 * sin_v);
        target[idx1] = __float2half(x0 * sin_v + x1 * cos_v);
    } else {
        x0 = static_cast<float>(target[idx0]);
        x1 = static_cast<float>(target[idx1]);
        target[idx0] = x0 * cos_v - x1 * sin_v;
        target[idx1] = x0 * sin_v + x1 * cos_v;
    }
}

void launch_rope_prefill_f32(
    float* d_q,
    float* d_k,
    const float* d_inv_freq,
    const int* d_positions,
    int seq_len,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int start_pos,
    bool interleaved,
    cudaStream_t stream
) {
    int half_d = head_dim / 2;
    int total_heads = num_q_heads + (d_k ? num_kv_heads : 0);
    int threads = (half_d < 128) ? half_d : 128;
    int blocks_x = (half_d + threads - 1) / threads;
    dim3 grid(blocks_x, total_heads, seq_len);
    rope_prefill_kernel<float><<<grid, threads, 0, stream>>>(
        d_q, d_k, d_inv_freq, d_positions,
        seq_len, num_q_heads, num_kv_heads, head_dim, start_pos, interleaved
    );
    CUDA_CHECK_LAST();
}

void launch_rope_prefill_f16(
    half* d_q,
    half* d_k,
    const float* d_inv_freq,
    const int* d_positions,
    int seq_len,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int start_pos,
    bool interleaved,
    cudaStream_t stream
) {
    int half_d = head_dim / 2;
    int total_heads = num_q_heads + (d_k ? num_kv_heads : 0);
    int threads = (half_d < 128) ? half_d : 128;
    int blocks_x = (half_d + threads - 1) / threads;
    dim3 grid(blocks_x, total_heads, seq_len);
    rope_prefill_kernel<half><<<grid, threads, 0, stream>>>(
        d_q, d_k, d_inv_freq, d_positions,
        seq_len, num_q_heads, num_kv_heads, head_dim, start_pos, interleaved
    );
    CUDA_CHECK_LAST();
}

} // namespace lw

#ifndef ENGINE_LIB
static void rope_cpu_ref(
    std::vector<float>& tensor,
    const std::vector<float>& inv_freq,
    int seq_len,
    int num_heads,
    int head_dim,
    int start_pos,
    bool interleaved
) {
    int half_d = head_dim / 2;
    for (int s = 0; s < seq_len; ++s) {
        int pos = start_pos + s;
        for (int h = 0; h < num_heads; ++h) {
            float* ptr = tensor.data() + (static_cast<size_t>(s) * num_heads + h) * head_dim;
            for (int i = 0; i < half_d; ++i) {
                float angle = static_cast<float>(pos) * inv_freq[i];
                float c = std::cos(angle);
                float sn = std::sin(angle);
                int idx0 = interleaved ? (2 * i) : i;
                int idx1 = interleaved ? (2 * i + 1) : (i + half_d);
                float x0 = ptr[idx0];
                float x1 = ptr[idx1];
                ptr[idx0] = x0 * c - x1 * sn;
                ptr[idx1] = x0 * sn + x1 * c;
            }
        }
    }
}

int main() {
    using namespace lw;

    const int seq_len      = 64;
    const int num_q_heads  = 16;
    const int num_kv_heads = 4;
    const int head_dim     = 128;
    const int start_pos    = 10;
    const float theta_base = 10000.0f;

    std::vector<float> h_inv_freq(head_dim / 2);
    for (int i = 0; i < head_dim / 2; ++i) {
        float exponent = -2.0f * static_cast<float>(i) / static_cast<float>(head_dim);
        h_inv_freq[i] = std::pow(theta_base, exponent);
    }

    std::vector<float> h_q(seq_len * num_q_heads * head_dim);
    std::vector<float> h_k(seq_len * num_kv_heads * head_dim);
    for (size_t i = 0; i < h_q.size(); ++i) h_q[i] = std::sin(static_cast<float>(i % 251) * 0.03f);
    for (size_t i = 0; i < h_k.size(); ++i) h_k[i] = std::cos(static_cast<float>(i % 199) * 0.05f);

    std::vector<float> h_q_ref = h_q;
    std::vector<float> h_k_ref = h_k;
    rope_cpu_ref(h_q_ref, h_inv_freq, seq_len, num_q_heads, head_dim, start_pos, true);
    rope_cpu_ref(h_k_ref, h_inv_freq, seq_len, num_kv_heads, head_dim, start_pos, true);

    float *d_q = nullptr, *d_k = nullptr, *d_freq = nullptr;
    CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_k, h_k.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_freq, h_inv_freq.size() * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_freq, h_inv_freq.data(), h_inv_freq.size() * sizeof(float), cudaMemcpyHostToDevice));

    launch_rope_prefill_f32(d_q, d_k, d_freq, nullptr, seq_len, num_q_heads, num_kv_heads, head_dim, start_pos, true);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> h_q_out(h_q.size()), h_k_out(h_k.size());
    CUDA_CHECK(cudaMemcpy(h_q_out.data(), d_q, h_q.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_k_out.data(), d_k, h_k.size() * sizeof(float), cudaMemcpyDeviceToHost));

    float err_q = max_abs_diff(h_q_ref, h_q_out);
    float err_k = max_abs_diff(h_k_ref, h_k_out);

    // Also verify NeoX half-split mode on FP16
    std::vector<float> h_q_neox_ref = h_q;
    rope_cpu_ref(h_q_neox_ref, h_inv_freq, seq_len, num_q_heads, head_dim, start_pos, false);
    std::vector<half> h_q16(h_q.size()), h_k16(h_k.size());
    for (size_t i = 0; i < h_q.size(); ++i) h_q16[i] = __float2half(h_q[i]);
    for (size_t i = 0; i < h_k.size(); ++i) h_k16[i] = __float2half(h_k[i]);
    half *d_q16 = nullptr, *d_k16 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_q16, h_q16.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_k16, h_k16.size() * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_q16, h_q16.data(), h_q16.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k16, h_k16.data(), h_k16.size() * sizeof(half), cudaMemcpyHostToDevice));

    GpuTimer timer;
    timer.start();
    launch_rope_prefill_f16(d_q16, d_k16, d_freq, nullptr, seq_len, num_q_heads, num_kv_heads, head_dim, start_pos, false);
    float ms = timer.stop_ms();

    CUDA_CHECK(cudaMemcpy(h_q16.data(), d_q16, h_q16.size() * sizeof(half), cudaMemcpyDeviceToHost));
    std::vector<float> h_q16_f(h_q16.size());
    for (size_t i = 0; i < h_q16.size(); ++i) h_q16_f[i] = __half2float(h_q16[i]);
    float err_q16 = max_abs_diff(h_q_neox_ref, h_q16_f);

    std::cout << "[RoPE] Q_f32 max_err=" << err_q
              << " | K_f32 max_err=" << err_k
              << " | Q_f16_neox max_err=" << err_q16
              << " | time=" << ms << " ms\n";

    bool ok = (err_q < 1e-5f) && (err_k < 1e-5f) && (err_q16 < 5e-3f);
    std::cout << "Result: " << (ok ? "PASS" : "FAIL") << "\n";

    cudaFree(d_q); cudaFree(d_k); cudaFree(d_freq);
    cudaFree(d_q16); cudaFree(d_k16);
    return ok ? 0 : 1;
}
#endif
