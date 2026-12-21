#include "common.cuh"

namespace lw {

// ---------------------------------------------------------------------------
// Turing sm_75 Residual Addition & Fused Residual-Add + RMSNorm
// - Vectorized 128-bit float4 / uint4 (8x half via __hadd2) access
// - Eliminates intermediate global round-trip via fused add + RMSNorm
// ---------------------------------------------------------------------------

__global__ void residual_add_f32_kernel(
    const float* __restrict__ x,
    const float* __restrict__ residual,
    float*       __restrict__ out,
    int total_elems
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    int vec_n = total_elems >> 2;

    const float4* x4   = reinterpret_cast<const float4*>(x);
    const float4* r4   = reinterpret_cast<const float4*>(residual);
    float4*       out4 = reinterpret_cast<float4*>(out);

    for (int i = tid; i < vec_n; i += stride) {
        float4 a = x4[i];
        float4 b = r4[i];
        out4[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    }

    int tail_start = vec_n << 2;
    for (int i = tail_start + tid; i < total_elems; i += stride) {
        out[i] = x[i] + residual[i];
    }
}

__global__ void residual_add_f16_kernel(
    const half* __restrict__ x,
    const half* __restrict__ residual,
    half*       __restrict__ out,
    int total_elems
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    int vec2_n = total_elems >> 1;

    const half2* x2   = reinterpret_cast<const half2*>(x);
    const half2* r2   = reinterpret_cast<const half2*>(residual);
    half2*       out2 = reinterpret_cast<half2*>(out);

    for (int i = tid; i < vec2_n; i += stride) {
        out2[i] = __hadd2(x2[i], r2[i]);
    }
    if ((total_elems & 1) && tid == 0) {
        out[total_elems - 1] = __hadd(x[total_elems - 1], residual[total_elems - 1]);
    }
}

template <int BLOCK_SIZE>
__global__ void fused_add_rmsnorm_f32_kernel(
    float*       __restrict__ hidden,
    const float* __restrict__ residual,
    float*       __restrict__ norm_out,
    const float* __restrict__ gamma,
    float epsilon,
    int hidden_dim
) {
    int row = blockIdx.x;
    int tid = threadIdx.x;

    float*       h_row = hidden   + static_cast<size_t>(row) * hidden_dim;
    const float* r_row = residual + static_cast<size_t>(row) * hidden_dim;
    float*       n_row = norm_out + static_cast<size_t>(row) * hidden_dim;

    float local_sum = 0.0f;
    bool aligned4 = ((hidden_dim & 3) == 0) &&
                    ((reinterpret_cast<uintptr_t>(h_row) & 15) == 0) &&
                    ((reinterpret_cast<uintptr_t>(r_row) & 15) == 0) &&
                    ((reinterpret_cast<uintptr_t>(n_row) & 15) == 0) &&
                    ((reinterpret_cast<uintptr_t>(gamma) & 15) == 0);

    if (aligned4) {
        int vec_n = hidden_dim >> 2;
        float4*       h4 = reinterpret_cast<float4*>(h_row);
        const float4* r4 = reinterpret_cast<const float4*>(r_row);
        for (int i = tid; i < vec_n; i += BLOCK_SIZE) {
            float4 hv = h4[i];
            float4 rv = r4[i];
            float4 sumv = make_float4(hv.x + rv.x, hv.y + rv.y, hv.z + rv.z, hv.w + rv.w);
            h4[i] = sumv;
            local_sum += sumv.x * sumv.x + sumv.y * sumv.y + sumv.z * sumv.z + sumv.w * sumv.w;
        }
    } else {
        for (int i = tid; i < hidden_dim; i += BLOCK_SIZE) {
            float v = h_row[i] + r_row[i];
            h_row[i] = v;
            local_sum += v * v;
        }
    }

    float total_sum = block_reduce_sum<BLOCK_SIZE>(local_sum);
    float inv_rms = rsqrtf(total_sum / static_cast<float>(hidden_dim) + epsilon);

    if (aligned4) {
        int vec_n = hidden_dim >> 2;
        const float4* h4 = reinterpret_cast<const float4*>(h_row);
        const float4* g4 = reinterpret_cast<const float4*>(gamma);
        float4*       n4 = reinterpret_cast<float4*>(n_row);
        for (int i = tid; i < vec_n; i += BLOCK_SIZE) {
            float4 hv = h4[i];
            float4 gv = __ldg(&g4[i]);
            n4[i] = make_float4(
                hv.x * inv_rms * gv.x,
                hv.y * inv_rms * gv.y,
                hv.z * inv_rms * gv.z,
                hv.w * inv_rms * gv.w
            );
        }
    } else {
        for (int i = tid; i < hidden_dim; i += BLOCK_SIZE) {
            n_row[i] = h_row[i] * inv_rms * __ldg(&gamma[i]);
        }
    }
}

void launch_residual_add_f32(
    const float* d_x,
    const float* d_res,
    float* d_out,
    int total_elems,
    cudaStream_t stream
) {
    int vec_n = (total_elems + 3) / 4;
    int blocks = std::min(1024, (vec_n + DEFAULT_BLOCK_SIZE - 1) / DEFAULT_BLOCK_SIZE);
    blocks = std::max(1, blocks);
    residual_add_f32_kernel<<<blocks, DEFAULT_BLOCK_SIZE, 0, stream>>>(
        d_x, d_res, d_out, total_elems
    );
    CUDA_CHECK_LAST();
}

void launch_residual_add_f16(
    const half* d_x,
    const half* d_res,
    half* d_out,
    int total_elems,
    cudaStream_t stream
) {
    int vec_n = (total_elems + 1) / 2;
    int blocks = std::min(1024, (vec_n + DEFAULT_BLOCK_SIZE - 1) / DEFAULT_BLOCK_SIZE);
    blocks = std::max(1, blocks);
    residual_add_f16_kernel<<<blocks, DEFAULT_BLOCK_SIZE, 0, stream>>>(
        d_x, d_res, d_out, total_elems
    );
    CUDA_CHECK_LAST();
}

void launch_fused_add_rmsnorm_f32(
    float* d_hidden,
    const float* d_res,
    float* d_norm_out,
    const float* d_gamma,
    float eps,
    int num_tokens,
    int hidden_dim,
    cudaStream_t stream
) {
    fused_add_rmsnorm_f32_kernel<DEFAULT_BLOCK_SIZE><<<num_tokens, DEFAULT_BLOCK_SIZE, 0, stream>>>(
        d_hidden, d_res, d_norm_out, d_gamma, eps, hidden_dim
    );
    CUDA_CHECK_LAST();
}

} // namespace lw

#ifndef ENGINE_LIB
int main() {
    using namespace lw;

    const int num_tokens = 128;
    const int hidden_dim = 2048;
    const int total      = num_tokens * hidden_dim;
    const float eps      = 1e-5f;

    std::vector<float> h_x(total), h_res(total), h_gamma(hidden_dim);
    for (int i = 0; i < total; ++i) {
        h_x[i]   = std::sin(static_cast<float>(i % 173) * 0.02f);
        h_res[i] = std::cos(static_cast<float>(i % 139) * 0.03f);
    }
    for (int i = 0; i < hidden_dim; ++i) h_gamma[i] = 1.0f;

    std::vector<float> h_add_ref(total), h_norm_ref(total);
    for (int t = 0; t < num_tokens; ++t) {
        double sum_sq = 0.0;
        for (int i = 0; i < hidden_dim; ++i) {
            int idx = t * hidden_dim + i;
            float s = h_x[idx] + h_res[idx];
            h_add_ref[idx] = s;
            sum_sq += static_cast<double>(s) * s;
        }
        float inv_rms = 1.0f / std::sqrt(static_cast<float>(sum_sq / hidden_dim) + eps);
        for (int i = 0; i < hidden_dim; ++i) {
            int idx = t * hidden_dim + i;
            h_norm_ref[idx] = h_add_ref[idx] * inv_rms * h_gamma[i];
        }
    }

    float *d_x = nullptr, *d_res = nullptr, *d_out = nullptr, *d_norm = nullptr, *d_gamma = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, total * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_res, total * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, total * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_norm, total * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gamma, hidden_dim * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), total * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_res, h_res.data(), total * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gamma, h_gamma.data(), hidden_dim * sizeof(float), cudaMemcpyHostToDevice));

    launch_residual_add_f32(d_x, d_res, d_out, total);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> h_add_gpu(total);
    CUDA_CHECK(cudaMemcpy(h_add_gpu.data(), d_out, total * sizeof(float), cudaMemcpyDeviceToHost));
    float err_add = max_abs_diff(h_add_ref, h_add_gpu);

    GpuTimer timer;
    timer.start();
    launch_fused_add_rmsnorm_f32(d_x, d_res, d_norm, d_gamma, eps, num_tokens, hidden_dim);
    float ms_fused = timer.stop_ms();

    std::vector<float> h_hidden_gpu(total), h_norm_gpu(total);
    CUDA_CHECK(cudaMemcpy(h_hidden_gpu.data(), d_x, total * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_norm_gpu.data(), d_norm, total * sizeof(float), cudaMemcpyDeviceToHost));

    float err_fused_hidden = max_abs_diff(h_add_ref, h_hidden_gpu);
    float err_fused_norm   = max_abs_diff(h_norm_ref, h_norm_gpu);

    std::cout << "[Residual] Add max_err=" << err_add
              << " | FusedAddRMSNorm hidden_err=" << err_fused_hidden
              << " | norm_err=" << err_fused_norm
              << " | time=" << ms_fused << " ms\n";

    bool ok = (err_add < 1e-6f) && (err_fused_hidden < 1e-6f) && (err_fused_norm < 1e-5f);
    std::cout << "Result: " << (ok ? "PASS" : "FAIL") << "\n";

    cudaFree(d_x); cudaFree(d_res); cudaFree(d_out); cudaFree(d_norm); cudaFree(d_gamma);
    return ok ? 0 : 1;
}
#endif
