#include "common.cuh"

namespace lw {

// ---------------------------------------------------------------------------
// Turing sm_75 Memory-Bandwidth-Optimized Decode GEMV (M = 1)
// - 1 warp (32 threads) computes 1 output row y[n] = dot(W[n, :], x[:])
// - Vectorized 128-bit coalesced uint4/int4 loads (32 INT4 or 16 INT8 per lane)
// - Native __dp4a dot-product accumulation + warp-shuffle reduction
// ---------------------------------------------------------------------------

// W4A8 __dp4a GEMV (supports both symmetric Q4_0 and asymmetric Q4_1)
__global__ void q4_gemv_dp4a_kernel(
    const int8_t*  __restrict__ x_q,
    const half*    __restrict__ x_scales,
    const int32_t* __restrict__ x_sums,
    const uint8_t* __restrict__ W_qdata,
    const half*    __restrict__ W_scales,
    const half*    __restrict__ W_mins,
    bool is_asym,
    float*         __restrict__ y,
    int N,
    int K
) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane    = threadIdx.x & (WARP_SIZE - 1);
    if (warp_id >= N) return;

    int n      = warp_id;
    int groups = K / QK4;

    const uint4* w_grp4 = reinterpret_cast<const uint4*>(
        W_qdata + static_cast<size_t>(n) * groups * 16
    );
    const int4* x_grp4 = reinterpret_cast<const int4*>(x_q);

    float acc = 0.0f;
    for (int g = lane; g < groups; g += WARP_SIZE) {
        uint4 w4   = __ldg(&w_grp4[g]);
        int4  xlo4 = __ldg(&x_grp4[2 * g]);
        int4  xhi4 = __ldg(&x_grp4[2 * g + 1]);

        int iacc = 0;
        auto step = [&](uint32_t w_word, int x_lo, int x_hi) {
            iacc = dp4a(static_cast<int>(w_word & 0x0F0F0F0Fu), x_lo, iacc);
            iacc = dp4a(static_cast<int>((w_word >> 4) & 0x0F0F0F0Fu), x_hi, iacc);
        };
        step(w4.x, xlo4.x, xhi4.x);
        step(w4.y, xlo4.y, xhi4.y);
        step(w4.z, xlo4.z, xhi4.z);
        step(w4.w, xlo4.w, xhi4.w);

        float da   = __half2float(__ldg(&x_scales[g]));
        float asum = static_cast<float>(__ldg(&x_sums[g]));
        size_t w_idx = static_cast<size_t>(n) * groups + g;
        float dw   = __half2float(__ldg(&W_scales[w_idx]));
        float mw   = is_asym ? __half2float(__ldg(&W_mins[w_idx])) : (-8.0f * dw);

        acc += da * (dw * static_cast<float>(iacc) + mw * asum);
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        y[n] = acc;
    }
}

// W4A16 GEMV (FP16 activation x Q4 weights, dequantize in registers)
__global__ void q4_gemv_f16_kernel(
    const half*    __restrict__ x,
    const uint8_t* __restrict__ W_qdata,
    const half*    __restrict__ W_scales,
    const half*    __restrict__ W_mins,
    bool is_asym,
    float*         __restrict__ y,
    int N,
    int K
) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane    = threadIdx.x & (WARP_SIZE - 1);
    if (warp_id >= N) return;

    int n      = warp_id;
    int groups = K / QK4;

    const uint4* w_grp4 = reinterpret_cast<const uint4*>(
        W_qdata + static_cast<size_t>(n) * groups * 16
    );
    const half2* x2 = reinterpret_cast<const half2*>(x);

    float acc = 0.0f;
    for (int g = lane; g < groups; g += WARP_SIZE) {
        uint4 w4 = __ldg(&w_grp4[g]);
        size_t w_idx = static_cast<size_t>(n) * groups + g;
        float dw = __half2float(__ldg(&W_scales[w_idx]));
        float mw = is_asym ? __half2float(__ldg(&W_mins[w_idx])) : (-8.0f * dw);

        float local_dot = 0.0f;
        float local_sum = 0.0f;
        const half2* x_grp = x2 + g * 16; // 16 half2 = 32 halves

        auto accum_word = [&](uint32_t w_word, int pair_offset) {
            uint32_t lo = w_word & 0x0F0F0F0Fu;
            uint32_t hi = (w_word >> 4) & 0x0F0F0F0Fu;

            float2 xl0 = __half22float2(__ldg(&x_grp[pair_offset]));
            float2 xl1 = __half22float2(__ldg(&x_grp[pair_offset + 1]));
            float2 xh0 = __half22float2(__ldg(&x_grp[pair_offset + 8]));
            float2 xh1 = __half22float2(__ldg(&x_grp[pair_offset + 9]));

            local_sum += xl0.x + xl0.y + xl1.x + xl1.y + xh0.x + xh0.y + xh1.x + xh1.y;

            local_dot += static_cast<float>(lo & 0xF) * xl0.x;
            local_dot += static_cast<float>((lo >> 8) & 0xF) * xl0.y;
            local_dot += static_cast<float>((lo >> 16) & 0xF) * xl1.x;
            local_dot += static_cast<float>((lo >> 24) & 0xF) * xl1.y;

            local_dot += static_cast<float>(hi & 0xF) * xh0.x;
            local_dot += static_cast<float>((hi >> 8) & 0xF) * xh0.y;
            local_dot += static_cast<float>((hi >> 16) & 0xF) * xh1.x;
            local_dot += static_cast<float>((hi >> 24) & 0xF) * xh1.y;
        };

        accum_word(w4.x, 0);
        accum_word(w4.y, 2);
        accum_word(w4.z, 4);
        accum_word(w4.w, 6);

        acc += dw * local_dot + mw * local_sum;
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        y[n] = acc;
    }
}

// W8A8 __dp4a GEMV (128-bit int4 loads for both W and x)
__global__ void q8_gemv_dp4a_kernel(
    const int8_t* __restrict__ x_q,
    const half*   __restrict__ x_scales,
    const int8_t* __restrict__ W_q,
    const half*   __restrict__ W_scales,
    float*        __restrict__ y,
    int N,
    int K
) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane    = threadIdx.x & (WARP_SIZE - 1);
    if (warp_id >= N) return;

    int n      = warp_id;
    int groups = K / QK8;

    const int4* w_grp4 = reinterpret_cast<const int4*>(W_q + static_cast<size_t>(n) * K);
    const int4* x_grp4 = reinterpret_cast<const int4*>(x_q);

    float acc = 0.0f;
    for (int g = lane; g < groups; g += WARP_SIZE) {
        int4 w_lo = __ldg(&w_grp4[2 * g]);
        int4 w_hi = __ldg(&w_grp4[2 * g + 1]);
        int4 x_lo = __ldg(&x_grp4[2 * g]);
        int4 x_hi = __ldg(&x_grp4[2 * g + 1]);

        int iacc = 0;
        iacc = dp4a(w_lo.x, x_lo.x, iacc);
        iacc = dp4a(w_lo.y, x_lo.y, iacc);
        iacc = dp4a(w_lo.z, x_lo.z, iacc);
        iacc = dp4a(w_lo.w, x_lo.w, iacc);
        iacc = dp4a(w_hi.x, x_hi.x, iacc);
        iacc = dp4a(w_hi.y, x_hi.y, iacc);
        iacc = dp4a(w_hi.z, x_hi.z, iacc);
        iacc = dp4a(w_hi.w, x_hi.w, iacc);

        float da = __half2float(__ldg(&x_scales[g]));
        float dw = __half2float(__ldg(&W_scales[static_cast<size_t>(n) * groups + g]));
        acc += da * dw * static_cast<float>(iacc);
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        y[n] = acc;
    }
}

void launch_q4_gemv_dp4a(
    const Q8Tensor& x_q8,
    const Q4Tensor& W_q4,
    float* d_y,
    int N,
    int K,
    cudaStream_t stream
) {
    int warps_per_blk = DEFAULT_BLOCK_SIZE / WARP_SIZE; // 8
    int blocks = (N + warps_per_blk - 1) / warps_per_blk;
    q4_gemv_dp4a_kernel<<<blocks, DEFAULT_BLOCK_SIZE, 0, stream>>>(
        x_q8.data, x_q8.scales, x_q8.group_sums,
        W_q4.data, W_q4.scales, W_q4.mins, W_q4.is_asym,
        d_y, N, K
    );
    CUDA_CHECK_LAST();
}

void launch_q4_gemv_f16(
    const half* d_x,
    const Q4Tensor& W_q4,
    float* d_y,
    int N,
    int K,
    cudaStream_t stream
) {
    int warps_per_blk = DEFAULT_BLOCK_SIZE / WARP_SIZE;
    int blocks = (N + warps_per_blk - 1) / warps_per_blk;
    q4_gemv_f16_kernel<<<blocks, DEFAULT_BLOCK_SIZE, 0, stream>>>(
        d_x, W_q4.data, W_q4.scales, W_q4.mins, W_q4.is_asym, d_y, N, K
    );
    CUDA_CHECK_LAST();
}

void launch_q8_gemv_dp4a(
    const Q8Tensor& x_q8,
    const Q8Tensor& W_q8,
    float* d_y,
    int N,
    int K,
    cudaStream_t stream
) {
    int warps_per_blk = DEFAULT_BLOCK_SIZE / WARP_SIZE;
    int blocks = (N + warps_per_blk - 1) / warps_per_blk;
    q8_gemv_dp4a_kernel<<<blocks, DEFAULT_BLOCK_SIZE, 0, stream>>>(
        x_q8.data, x_q8.scales, W_q8.data, W_q8.scales, d_y, N, K
    );
    CUDA_CHECK_LAST();
}

} // namespace lw

#ifndef ENGINE_LIB
int main() {
    using namespace lw;

    const int N = 4096;
    const int K = 4096;

    std::vector<float> h_x(K), h_W(static_cast<size_t>(N) * K), h_y_ref(N);
    for (int k = 0; k < K; ++k) h_x[k] = std::sin(static_cast<float>(k % 181) * 0.03f);
    for (size_t i = 0; i < h_W.size(); ++i) h_W[i] = std::cos(static_cast<float>(i % 251) * 0.021f) * 0.4f;

    for (int n = 0; n < N; ++n) {
        double acc = 0.0;
        for (int k = 0; k < K; ++k) {
            acc += static_cast<double>(h_W[static_cast<size_t>(n) * K + k]) * h_x[k];
        }
        h_y_ref[n] = static_cast<float>(acc);
    }

    Q8Tensor x_q8   = alloc_q8_device(1, K, true);
    Q8Tensor W_q8   = alloc_q8_device(N, K, false);
    Q4Tensor W_q4_0 = alloc_q4_device(N, K, false);
    Q4Tensor W_q4_1 = alloc_q4_device(N, K, true);
    upload_q8_host_to_device(h_x.data(), x_q8);
    upload_q8_host_to_device(h_W.data(), W_q8);
    upload_q4_host_to_device(h_W.data(), W_q4_0);
    upload_q4_host_to_device(h_W.data(), W_q4_1);

    std::vector<half> h_x16(K);
    for (int k = 0; k < K; ++k) h_x16[k] = __float2half(h_x[k]);
    half*  d_x16 = nullptr;
    float* d_y   = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x16, K * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_y, N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_x16, h_x16.data(), K * sizeof(half), cudaMemcpyHostToDevice));

    auto bench = [&](const char* name, double weight_bytes, auto fn) {
        fn();
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> h_y(N);
        CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, N * sizeof(float), cudaMemcpyDeviceToHost));
        float cos = cosine_similarity(h_y_ref, h_y);

        GpuTimer timer;
        timer.start();
        for (int it = 0; it < 50; ++it) fn();
        float ms = timer.stop_ms() / 50.0f;
        double bw = (weight_bytes / 1e9) / (ms * 1e-3);
        std::cout << "[Q4Gemv " << name << "] cos_sim=" << cos
                  << " | " << ms << " ms | Eff BW=" << bw << " GB/s\n";
        return cos;
    };

    double q4_bytes = static_cast<double>(N) * (K / 2 + (K / QK4) * sizeof(half));
    double q8_bytes = static_cast<double>(N) * (K + (K / QK8) * sizeof(half));

    float cos_q4_0  = bench("W4_0xA8 dp4a", q4_bytes, [&]() { launch_q4_gemv_dp4a(x_q8, W_q4_0, d_y, N, K); });
    float cos_q4_1  = bench("W4_1xA8 dp4a", q4_bytes, [&]() { launch_q4_gemv_dp4a(x_q8, W_q4_1, d_y, N, K); });
    float cos_q4_16 = bench("W4_0xA16",     q4_bytes, [&]() { launch_q4_gemv_f16(d_x16, W_q4_0, d_y, N, K); });
    float cos_q8    = bench("W8xA8 dp4a",   q8_bytes, [&]() { launch_q8_gemv_dp4a(x_q8, W_q8, d_y, N, K); });

    bool ok = (cos_q4_0 > 0.99f) && (cos_q4_1 > 0.99f) && (cos_q4_16 > 0.99f) && (cos_q8 > 0.9995f);
    std::cout << "Result: " << (ok ? "PASS" : "FAIL") << "\n";

    free_q8_device(x_q8); free_q8_device(W_q8);
    free_q4_device(W_q4_0); free_q4_device(W_q4_1);
    cudaFree(d_x16); cudaFree(d_y);
    return ok ? 0 : 1;
}
#endif
