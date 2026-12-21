#include "common.cuh"

namespace lw {

// ---------------------------------------------------------------------------
// Turing sm_75 SwiGLU Kernels:
// 1. Vectorized Element-wise SiLU(gate) * up (FP32 float4 & FP16 half2)
// 2. Fused Quantized Dual-Projection SwiGLU (Q8 x Q4_gate, Q4_up -> SiLU*up)
//    Reads input activation x once and eliminates intermediate gate/up writes!
// ---------------------------------------------------------------------------

__global__ void swiglu_act_f32_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float*       __restrict__ out,
    int total_elems
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    int vec_n = total_elems >> 2;

    const float4* g4 = reinterpret_cast<const float4*>(gate);
    const float4* u4 = reinterpret_cast<const float4*>(up);
    float4*       o4 = reinterpret_cast<float4*>(out);

    for (int i = tid; i < vec_n; i += stride) {
        float4 g = g4[i];
        float4 u = u4[i];
        o4[i] = make_float4(
            fast_silu(g.x) * u.x,
            fast_silu(g.y) * u.y,
            fast_silu(g.z) * u.z,
            fast_silu(g.w) * u.w
        );
    }

    int tail_start = vec_n << 2;
    for (int i = tail_start + tid; i < total_elems; i += stride) {
        out[i] = fast_silu(gate[i]) * up[i];
    }
}

__global__ void swiglu_act_f16_kernel(
    const half* __restrict__ gate,
    const half* __restrict__ up,
    half*       __restrict__ out,
    int total_elems
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    int vec2_n = total_elems >> 1;

    const half2* g2 = reinterpret_cast<const half2*>(gate);
    const half2* u2 = reinterpret_cast<const half2*>(up);
    half2*       o2 = reinterpret_cast<half2*>(out);

    for (int i = tid; i < vec2_n; i += stride) {
        float2 fg = __half22float2(g2[i]);
        float2 fu = __half22float2(u2[i]);
        float2 res = make_float2(fast_silu(fg.x) * fu.x, fast_silu(fg.y) * fu.y);
        o2[i] = __float22half2_rn(res);
    }
    if ((total_elems & 1) && tid == 0) {
        float fg = __half2float(gate[total_elems - 1]);
        float fu = __half2float(up[total_elems - 1]);
        out[total_elems - 1] = __float2half(fast_silu(fg) * fu);
    }
}

// Fused Quantized Dual-Projection SwiGLU:
// 1 warp computes 1 (token m, output feature j) element across d_model using __dp4a.
// Block has 8 warps processing 8 output features j for token m = blockIdx.y.
__global__ void swiglu_q4_fused_kernel(
    const int8_t*  __restrict__ x_q,
    const half*    __restrict__ x_scales,
    const int32_t* __restrict__ x_sums,
    const uint8_t* __restrict__ Wg_q,
    const half*    __restrict__ Wg_scales,
    const half*    __restrict__ Wg_mins,
    bool wg_asym,
    const uint8_t* __restrict__ Wu_q,
    const half*    __restrict__ Wu_scales,
    const half*    __restrict__ Wu_mins,
    bool wu_asym,
    float*         __restrict__ out,
    int M,
    int d_ff,
    int d_model
) {
    int m = blockIdx.y;
    int warp_in_blk = threadIdx.x >> 5;
    int lane        = threadIdx.x & (WARP_SIZE - 1);
    int j = blockIdx.x * (blockDim.x >> 5) + warp_in_blk;

    if (m >= M || j >= d_ff) return;

    int groups = d_model / QK4;
    const int8_t*  x_row   = x_q + static_cast<size_t>(m) * d_model;
    const half*    xs_row  = x_scales + static_cast<size_t>(m) * groups;
    const int32_t* xsm_row = x_sums   + static_cast<size_t>(m) * groups;

    float gate_acc = 0.0f;
    float up_acc   = 0.0f;

    // Each lane in the 32-thread warp handles 1 group g at a time -> stride 32 groups
    for (int g = lane; g < groups; g += WARP_SIZE) {
        float da   = __half2float(__ldg(&xs_row[g]));
        float asum = static_cast<float>(__ldg(&xsm_row[g]));

        size_t x_off = static_cast<size_t>(g) * QK4;
        const int4* x_int4 = reinterpret_cast<const int4*>(x_row + x_off);
        int4 x_lo4 = __ldg(&x_int4[0]); // 16 int8s = elements 0..15
        int4 x_hi4 = __ldg(&x_int4[1]); // 16 int8s = elements 16..31

        size_t w_grp_idx = static_cast<size_t>(j) * groups + g;
        uint4 wg4 = __ldg(reinterpret_cast<const uint4*>(Wg_q + w_grp_idx * 16));
        uint4 wu4 = __ldg(reinterpret_cast<const uint4*>(Wu_q + w_grp_idx * 16));

        int ig = 0, iu = 0;

        auto accum_word = [&](int x_lo, int x_hi, uint32_t wg_w, uint32_t wu_w) {
            ig = dp4a(static_cast<int>(wg_w & 0x0F0F0F0Fu), x_lo, ig);
            ig = dp4a(static_cast<int>((wg_w >> 4) & 0x0F0F0F0Fu), x_hi, ig);
            iu = dp4a(static_cast<int>(wu_w & 0x0F0F0F0Fu), x_lo, iu);
            iu = dp4a(static_cast<int>((wu_w >> 4) & 0x0F0F0F0Fu), x_hi, iu);
        };

        accum_word(x_lo4.x, x_hi4.x, wg4.x, wu4.x);
        accum_word(x_lo4.y, x_hi4.y, wg4.y, wu4.y);
        accum_word(x_lo4.z, x_hi4.z, wg4.z, wu4.z);
        accum_word(x_lo4.w, x_hi4.w, wg4.w, wu4.w);

        float dg = __half2float(__ldg(&Wg_scales[w_grp_idx]));
        float mg = wg_asym ? __half2float(__ldg(&Wg_mins[w_grp_idx])) : (-8.0f * dg);
        gate_acc += da * (dg * static_cast<float>(ig) + mg * asum);

        float du = __half2float(__ldg(&Wu_scales[w_grp_idx]));
        float mu = wu_asym ? __half2float(__ldg(&Wu_mins[w_grp_idx])) : (-8.0f * du);
        up_acc += da * (du * static_cast<float>(iu) + mu * asum);
    }

    gate_acc = warp_reduce_sum(gate_acc);
    up_acc   = warp_reduce_sum(up_acc);

    if (lane == 0) {
        out[static_cast<size_t>(m) * d_ff + j] = fast_silu(gate_acc) * up_acc;
    }
}

void launch_swiglu_act_f32(
    const float* d_gate,
    const float* d_up,
    float* d_out,
    int total_elems,
    cudaStream_t stream
) {
    int vec_n = (total_elems + 3) / 4;
    int blocks = std::max(1, std::min(1024, (vec_n + DEFAULT_BLOCK_SIZE - 1) / DEFAULT_BLOCK_SIZE));
    swiglu_act_f32_kernel<<<blocks, DEFAULT_BLOCK_SIZE, 0, stream>>>(
        d_gate, d_up, d_out, total_elems
    );
    CUDA_CHECK_LAST();
}

void launch_swiglu_act_f16(
    const half* d_gate,
    const half* d_up,
    half* d_out,
    int total_elems,
    cudaStream_t stream
) {
    int vec_n = (total_elems + 1) / 2;
    int blocks = std::max(1, std::min(1024, (vec_n + DEFAULT_BLOCK_SIZE - 1) / DEFAULT_BLOCK_SIZE));
    swiglu_act_f16_kernel<<<blocks, DEFAULT_BLOCK_SIZE, 0, stream>>>(
        d_gate, d_up, d_out, total_elems
    );
    CUDA_CHECK_LAST();
}

void launch_swiglu_q4_fused(
    const Q8Tensor& x_q8,
    const Q4Tensor& W_gate,
    const Q4Tensor& W_up,
    float* d_out,
    int M,
    int d_ff,
    int d_model,
    cudaStream_t stream
) {
    int warps_per_blk = DEFAULT_BLOCK_SIZE / WARP_SIZE; // 8
    dim3 grid((d_ff + warps_per_blk - 1) / warps_per_blk, M);
    swiglu_q4_fused_kernel<<<grid, DEFAULT_BLOCK_SIZE, 0, stream>>>(
        x_q8.data, x_q8.scales, x_q8.group_sums,
        W_gate.data, W_gate.scales, W_gate.mins, W_gate.is_asym,
        W_up.data, W_up.scales, W_up.mins, W_up.is_asym,
        d_out, M, d_ff, d_model
    );
    CUDA_CHECK_LAST();
}

} // namespace lw

#ifndef ENGINE_LIB
int main() {
    using namespace lw;

    const int M       = 8;
    const int d_model = 1024;
    const int d_ff    = 2048;

    std::vector<float> h_x(M * d_model), h_Wg(d_ff * d_model), h_Wu(d_ff * d_model);
    for (size_t i = 0; i < h_x.size(); ++i)  h_x[i]  = std::sin(static_cast<float>(i % 191) * 0.04f);
    for (size_t i = 0; i < h_Wg.size(); ++i) h_Wg[i] = std::cos(static_cast<float>(i % 223) * 0.02f) * 0.25f;
    for (size_t i = 0; i < h_Wu.size(); ++i) h_Wu[i] = std::sin(static_cast<float>(i % 211) * 0.03f) * 0.25f;

    std::vector<float> h_gate_ref(M * d_ff), h_up_ref(M * d_ff), h_out_ref(M * d_ff);
    for (int m = 0; m < M; ++m) {
        for (int j = 0; j < d_ff; ++j) {
            double g = 0.0, u = 0.0;
            for (int k = 0; k < d_model; ++k) {
                g += static_cast<double>(h_x[m * d_model + k]) * h_Wg[j * d_model + k];
                u += static_cast<double>(h_x[m * d_model + k]) * h_Wu[j * d_model + k];
            }
            float gf = static_cast<float>(g);
            float uf = static_cast<float>(u);
            h_gate_ref[m * d_ff + j] = gf;
            h_up_ref[m * d_ff + j]   = uf;
            float silu_g = gf / (1.0f + std::exp(-gf));
            h_out_ref[m * d_ff + j] = silu_g * uf;
        }
    }

    // 1. Element-wise SwiGLU activation test
    float *d_g = nullptr, *d_u = nullptr, *d_o = nullptr;
    CUDA_CHECK(cudaMalloc(&d_g, h_gate_ref.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_u, h_up_ref.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_o, h_out_ref.size() * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_g, h_gate_ref.data(), h_gate_ref.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_u, h_up_ref.data(), h_up_ref.size() * sizeof(float), cudaMemcpyHostToDevice));
    launch_swiglu_act_f32(d_g, d_u, d_o, M * d_ff);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> h_act_gpu(M * d_ff);
    CUDA_CHECK(cudaMemcpy(h_act_gpu.data(), d_o, h_act_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost));
    float err_act = max_abs_diff(h_out_ref, h_act_gpu);

    // 2. Fused Quantized Q4 SwiGLU test
    Q8Tensor x_q8  = alloc_q8_device(M, d_model, true);
    Q4Tensor Wg_q4 = alloc_q4_device(d_ff, d_model, false);
    Q4Tensor Wu_q4 = alloc_q4_device(d_ff, d_model, false);
    upload_q8_host_to_device(h_x.data(), x_q8);
    upload_q4_host_to_device(h_Wg.data(), Wg_q4);
    upload_q4_host_to_device(h_Wu.data(), Wu_q4);

    GpuTimer timer;
    launch_swiglu_q4_fused(x_q8, Wg_q4, Wu_q4, d_o, M, d_ff, d_model);
    timer.start();
    for (int it = 0; it < 20; ++it) {
        launch_swiglu_q4_fused(x_q8, Wg_q4, Wu_q4, d_o, M, d_ff, d_model);
    }
    float ms = timer.stop_ms() / 20.0f;
    std::vector<float> h_fused_gpu(M * d_ff);
    CUDA_CHECK(cudaMemcpy(h_fused_gpu.data(), d_o, h_fused_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost));
    float cos_fused = cosine_similarity(h_out_ref, h_fused_gpu);

    std::cout << "[SwiGLU] Act_F32 max_err=" << err_act
              << " | FusedQ4 cos_sim=" << cos_fused
              << " | FusedQ4 time=" << ms << " ms\n";

    bool ok = (err_act < 1e-4f) && (cos_fused > 0.985f);
    std::cout << "Result: " << (ok ? "PASS" : "FAIL") << "\n";

    free_q8_device(x_q8); free_q4_device(Wg_q4); free_q4_device(Wu_q4);
    cudaFree(d_g); cudaFree(d_u); cudaFree(d_o);
    return ok ? 0 : 1;
}
#endif
