#include "common.cuh"

namespace lw {

// ---------------------------------------------------------------------------
// Turing sm_75 Optimized RMSNorm Kernels
// - Warp-shuffle block reductions (eliminates inner shared-mem tree barriers)
// - Vectorized float4 / half2 memory access
// - Single-instruction SFU rsqrtf
// - Fused RMSNorm + dynamic group-wise Q8 quantization for W4A8/W8A8 GEMM
// ---------------------------------------------------------------------------

template <int BLOCK_SIZE>
__global__ void rmsnorm_f32_kernel(
    const float* __restrict__ input,
    float*       __restrict__ output,
    const float* __restrict__ gamma,
    float epsilon,
    int hidden_dim
) {
    int row = blockIdx.x;
    int tid = threadIdx.x;

    const float* row_in  = input  + static_cast<size_t>(row) * hidden_dim;
    float*       row_out = output + static_cast<size_t>(row) * hidden_dim;

    float local_sum = 0.0f;
    bool aligned4 = ((hidden_dim & 3) == 0) &&
                    ((reinterpret_cast<uintptr_t>(row_in) & 15) == 0) &&
                    ((reinterpret_cast<uintptr_t>(row_out) & 15) == 0) &&
                    ((reinterpret_cast<uintptr_t>(gamma) & 15) == 0);

    if (aligned4) {
        int vec_n = hidden_dim >> 2;
        const float4* in4 = reinterpret_cast<const float4*>(row_in);
        for (int i = tid; i < vec_n; i += BLOCK_SIZE) {
            float4 v = in4[i];
            local_sum += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    } else {
        for (int i = tid; i < hidden_dim; i += BLOCK_SIZE) {
            float v = row_in[i];
            local_sum += v * v;
        }
    }

    float total_sum = block_reduce_sum<BLOCK_SIZE>(local_sum);
    float inv_rms = rsqrtf(total_sum / static_cast<float>(hidden_dim) + epsilon);

    if (aligned4) {
        int vec_n = hidden_dim >> 2;
        const float4* in4    = reinterpret_cast<const float4*>(row_in);
        const float4* gamma4 = reinterpret_cast<const float4*>(gamma);
        float4*       out4   = reinterpret_cast<float4*>(row_out);
        for (int i = tid; i < vec_n; i += BLOCK_SIZE) {
            float4 v = in4[i];
            float4 g = __ldg(&gamma4[i]);
            float4 r;
            r.x = v.x * inv_rms * g.x;
            r.y = v.y * inv_rms * g.y;
            r.z = v.z * inv_rms * g.z;
            r.w = v.w * inv_rms * g.w;
            out4[i] = r;
        }
    } else {
        for (int i = tid; i < hidden_dim; i += BLOCK_SIZE) {
            row_out[i] = row_in[i] * inv_rms * __ldg(&gamma[i]);
        }
    }
}

template <int BLOCK_SIZE>
__global__ void rmsnorm_f16_kernel(
    const half* __restrict__ input,
    half*       __restrict__ output,
    const half* __restrict__ gamma,
    float epsilon,
    int hidden_dim
) {
    int row = blockIdx.x;
    int tid = threadIdx.x;

    const half* row_in  = input  + static_cast<size_t>(row) * hidden_dim;
    half*       row_out = output + static_cast<size_t>(row) * hidden_dim;

    float local_sum = 0.0f;
    int half2_n = hidden_dim >> 1;
    const half2* in2 = reinterpret_cast<const half2*>(row_in);
    for (int i = tid; i < half2_n; i += BLOCK_SIZE) {
        float2 fv = __half22float2(in2[i]);
        local_sum += fv.x * fv.x + fv.y * fv.y;
    }
    if ((hidden_dim & 1) && tid == 0) {
        float v = __half2float(row_in[hidden_dim - 1]);
        local_sum += v * v;
    }

    float total_sum = block_reduce_sum<BLOCK_SIZE>(local_sum);
    float inv_rms = rsqrtf(total_sum / static_cast<float>(hidden_dim) + epsilon);

    const half2* gamma2 = reinterpret_cast<const half2*>(gamma);
    half2*       out2   = reinterpret_cast<half2*>(row_out);
    for (int i = tid; i < half2_n; i += BLOCK_SIZE) {
        float2 fv = __half22float2(in2[i]);
        float2 fg = __half22float2(__ldg(&gamma2[i]));
        float2 res = make_float2(fv.x * inv_rms * fg.x, fv.y * inv_rms * fg.y);
        out2[i] = __float22half2_rn(res);
    }
    if ((hidden_dim & 1) && tid == 0) {
        float v = __half2float(row_in[hidden_dim - 1]);
        float g = __half2float(__ldg(&gamma[hidden_dim - 1]));
        row_out[hidden_dim - 1] = __float2half(v * inv_rms * g);
    }
}

// Fused RMSNorm + Group-wise Q8 Quantization (QK8 = 32, 1 warp per group)
template <int BLOCK_SIZE>
__global__ void rmsnorm_quant_q8_kernel(
    const float* __restrict__ input,
    int8_t*      __restrict__ qdata,
    half*        __restrict__ scales,
    int32_t*     __restrict__ group_sums,
    const float* __restrict__ gamma,
    float epsilon,
    int hidden_dim
) {
    int row = blockIdx.x;
    int tid = threadIdx.x;

    const float* row_in = input + static_cast<size_t>(row) * hidden_dim;

    float local_sum = 0.0f;
    for (int i = tid; i < hidden_dim; i += BLOCK_SIZE) {
        float v = row_in[i];
        local_sum += v * v;
    }

    float total_sum = block_reduce_sum<BLOCK_SIZE>(local_sum);
    float inv_rms = rsqrtf(total_sum / static_cast<float>(hidden_dim) + epsilon);

    int groups_per_row = hidden_dim / QK8;
    int warp_in_block  = tid >> 5;
    int lane           = tid & (WARP_SIZE - 1);
    constexpr int WARPS_PER_BLOCK = BLOCK_SIZE / WARP_SIZE;

    for (int g = warp_in_block; g < groups_per_row; g += WARPS_PER_BLOCK) {
        int col = g * QK8 + lane;
        float norm_v = row_in[col] * inv_rms * __ldg(&gamma[col]);

        float amax = warp_reduce_max(fabsf(norm_v));
        float d = amax / 127.0f;
        float inv_d = (d > 0.0f) ? (127.0f / amax) : 0.0f;

        int8_t q = quantize_val_q8(norm_v, inv_d);
        qdata[static_cast<size_t>(row) * hidden_dim + col] = q;

        int sum = warp_reduce_sum_int(static_cast<int>(q));
        if (lane == 0) {
            size_t s_idx = static_cast<size_t>(row) * groups_per_row + g;
            scales[s_idx] = __float2half(d);
            if (group_sums != nullptr) {
                group_sums[s_idx] = sum;
            }
        }
    }
}

void launch_rmsnorm_f32(
    const float* d_in,
    float* d_out,
    const float* d_gamma,
    float eps,
    int num_tokens,
    int hidden_dim,
    cudaStream_t stream
) {
    rmsnorm_f32_kernel<DEFAULT_BLOCK_SIZE><<<num_tokens, DEFAULT_BLOCK_SIZE, 0, stream>>>(
        d_in, d_out, d_gamma, eps, hidden_dim
    );
    CUDA_CHECK_LAST();
}

void launch_rmsnorm_f16(
    const half* d_in,
    half* d_out,
    const half* d_gamma,
    float eps,
    int num_tokens,
    int hidden_dim,
    cudaStream_t stream
) {
    rmsnorm_f16_kernel<DEFAULT_BLOCK_SIZE><<<num_tokens, DEFAULT_BLOCK_SIZE, 0, stream>>>(
        d_in, d_out, d_gamma, eps, hidden_dim
    );
    CUDA_CHECK_LAST();
}

void launch_rmsnorm_quant_q8(
    const float* d_in,
    Q8Tensor& out_q8,
    const float* d_gamma,
    float eps,
    int num_tokens,
    int hidden_dim,
    cudaStream_t stream
) {
    rmsnorm_quant_q8_kernel<DEFAULT_BLOCK_SIZE><<<num_tokens, DEFAULT_BLOCK_SIZE, 0, stream>>>(
        d_in, out_q8.data, out_q8.scales, out_q8.group_sums,
        d_gamma, eps, hidden_dim
    );
    CUDA_CHECK_LAST();
}

} // namespace lw

#ifndef ENGINE_LIB
static void rmsnorm_cpu_ref(
    const std::vector<float>& input,
    std::vector<float>& output,
    const std::vector<float>& gamma,
    float epsilon,
    int num_tokens,
    int hidden_dim
) {
    for (int t = 0; t < num_tokens; ++t) {
        const float* in_row  = input.data()  + static_cast<size_t>(t) * hidden_dim;
        float*       out_row = output.data() + static_cast<size_t>(t) * hidden_dim;
        double sum_sq = 0.0;
        for (int i = 0; i < hidden_dim; ++i) {
            sum_sq += static_cast<double>(in_row[i]) * in_row[i];
        }
        float inv_rms = 1.0f / std::sqrt(static_cast<float>(sum_sq / hidden_dim) + epsilon);
        for (int i = 0; i < hidden_dim; ++i) {
            out_row[i] = in_row[i] * inv_rms * gamma[i];
        }
    }
}

int main() {
    using namespace lw;

    const int num_tokens = 128;
    const int hidden_dim = 2048;
    const float epsilon  = 1e-5f;

    std::vector<float> h_in(static_cast<size_t>(num_tokens) * hidden_dim);
    std::vector<float> h_gamma(hidden_dim);
    std::vector<float> h_ref(h_in.size());
    std::vector<float> h_out(h_in.size());

    for (size_t i = 0; i < h_in.size(); ++i) {
        h_in[i] = static_cast<float>((static_cast<int>(i % 211) - 105)) / 100.0f;
    }
    for (int i = 0; i < hidden_dim; ++i) {
        h_gamma[i] = 0.8f + 0.4f * static_cast<float>(i % 17) / 16.0f;
    }

    rmsnorm_cpu_ref(h_in, h_ref, h_gamma, epsilon, num_tokens, hidden_dim);

    float *d_in = nullptr, *d_out = nullptr, *d_gamma = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, h_in.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, h_out.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gamma, hidden_dim * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), h_in.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gamma, h_gamma.data(), hidden_dim * sizeof(float), cudaMemcpyHostToDevice));

    GpuTimer timer;
    launch_rmsnorm_f32(d_in, d_out, d_gamma, epsilon, num_tokens, hidden_dim);
    timer.start();
    for (int it = 0; it < 50; ++it) {
        launch_rmsnorm_f32(d_in, d_out, d_gamma, epsilon, num_tokens, hidden_dim);
    }
    float ms = timer.stop_ms() / 50.0f;
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost));
    float err_f32 = max_abs_diff(h_ref, h_out);

    // FP16 verification
    std::vector<half> h_in16(h_in.size()), h_g16(hidden_dim), h_out16(h_in.size());
    for (size_t i = 0; i < h_in.size(); ++i) h_in16[i] = __float2half(h_in[i]);
    for (int i = 0; i < hidden_dim; ++i) h_g16[i] = __float2half(h_gamma[i]);
    half *d_in16 = nullptr, *d_out16 = nullptr, *d_g16 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in16, h_in16.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_out16, h_out16.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_g16, hidden_dim * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_in16, h_in16.data(), h_in16.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_g16, h_g16.data(), hidden_dim * sizeof(half), cudaMemcpyHostToDevice));
    launch_rmsnorm_f16(d_in16, d_out16, d_g16, epsilon, num_tokens, hidden_dim);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_out16.data(), d_out16, h_out16.size() * sizeof(half), cudaMemcpyDeviceToHost));
    std::vector<float> h_out16_f(h_out16.size());
    for (size_t i = 0; i < h_out16.size(); ++i) h_out16_f[i] = __half2float(h_out16[i]);
    float err_f16 = max_abs_diff(h_ref, h_out16_f);

    // Fused RMSNorm + Q8 Quantization verification
    Q8Tensor q8_out = alloc_q8_device(num_tokens, hidden_dim, true);
    launch_rmsnorm_quant_q8(d_in, q8_out, d_gamma, epsilon, num_tokens, hidden_dim);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<int8_t> h_q(h_in.size());
    std::vector<half> h_s(num_tokens * (hidden_dim / QK8));
    CUDA_CHECK(cudaMemcpy(h_q.data(), q8_out.data, h_q.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_s.data(), q8_out.scales, h_s.size() * sizeof(half), cudaMemcpyDeviceToHost));
    std::vector<float> deq = dequantize_q8_to_f32_host(h_q, h_s, num_tokens, hidden_dim);
    float cos_q8 = cosine_similarity(h_ref, deq);

    double gb = (2.0 * h_in.size() * sizeof(float)) / 1e9;
    std::cout << "[RMSNorm] F32 max_err=" << err_f32
              << " | F16 max_err=" << err_f16
              << " | Fused+Q8 cos_sim=" << cos_q8
              << " | BW=" << (gb / (ms * 1e-3)) << " GB/s\n";

    bool ok = (err_f32 < 1e-5f) && (err_f16 < 5e-3f) && (cos_q8 > 0.9999f);
    std::cout << "Result: " << (ok ? "PASS" : "FAIL") << "\n";

    free_q8_device(q8_out);
    cudaFree(d_in); cudaFree(d_out); cudaFree(d_gamma);
    cudaFree(d_in16); cudaFree(d_out16); cudaFree(d_g16);
    return ok ? 0 : 1;
}
#endif
