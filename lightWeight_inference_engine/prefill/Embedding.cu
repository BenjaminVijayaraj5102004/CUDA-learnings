#include "common.cuh"

namespace lw {

// ---------------------------------------------------------------------------
// Turing sm_75 Embedding Lookup Kernels (FP32, Q8_0, Q4_0 / Q4_1)
// Grid:  (blocks_x, seq_len) -> 1 row per grid Y slice for full coalescing.
// ---------------------------------------------------------------------------

__global__ void embedding_f32_kernel(
    const int*   __restrict__ tokens,
    const float* __restrict__ table,
    float*       __restrict__ output,
    int d_model,
    int vocab_size
) {
    int tok_pos = blockIdx.y;
    int token_id = tokens[tok_pos];
    if (token_id < 0 || token_id >= vocab_size) return;

    const float* src = table + static_cast<size_t>(token_id) * d_model;
    float*       dst = output + static_cast<size_t>(tok_pos) * d_model;

    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int vec_elems = d_model / 4;

    if (tid < vec_elems) {
        const float4* src4 = reinterpret_cast<const float4*>(src);
        float4*       dst4 = reinterpret_cast<float4*>(dst);
        dst4[tid] = __ldg(&src4[tid]);
    } else {
        int scalar_idx = vec_elems * 4 + (tid - vec_elems);
        if (scalar_idx < d_model) {
            dst[scalar_idx] = __ldg(&src[scalar_idx]);
        }
    }
}

// Each thread handles 4 contiguous INT8 weights (1 x int32 load -> float4 store)
__global__ void embedding_q8_kernel(
    const int*    __restrict__ tokens,
    const int8_t* __restrict__ qdata,
    const half*   __restrict__ scales,
    float*        __restrict__ output,
    int d_model,
    int vocab_size
) {
    int tok_pos  = blockIdx.y;
    int token_id = tokens[tok_pos];
    if (token_id < 0 || token_id >= vocab_size) return;

    int groups_per_row = d_model / QK8;
    int vec4_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_vec4 = d_model / 4;
    if (vec4_idx >= total_vec4) return;

    int col = vec4_idx * 4;
    int grp = col / QK8;

    float d = __half2float(__ldg(&scales[static_cast<size_t>(token_id) * groups_per_row + grp]));
    const int* src_packed = reinterpret_cast<const int*>(qdata + static_cast<size_t>(token_id) * d_model);
    int packed = __ldg(&src_packed[vec4_idx]);

    int8_t b0 = static_cast<int8_t>(packed & 0xFF);
    int8_t b1 = static_cast<int8_t>((packed >> 8) & 0xFF);
    int8_t b2 = static_cast<int8_t>((packed >> 16) & 0xFF);
    int8_t b3 = static_cast<int8_t>((packed >> 24) & 0xFF);

    float4 out4;
    out4.x = d * static_cast<float>(b0);
    out4.y = d * static_cast<float>(b1);
    out4.z = d * static_cast<float>(b2);
    out4.w = d * static_cast<float>(b3);

    float4* dst4 = reinterpret_cast<float4*>(output + static_cast<size_t>(tok_pos) * d_model);
    dst4[vec4_idx] = out4;
}

// Each thread handles 1 byte in a QK4=32 group (low nibble = j, high nibble = j+16)
__global__ void embedding_q4_kernel(
    const int*     __restrict__ tokens,
    const uint8_t* __restrict__ qdata,
    const half*    __restrict__ scales,
    const half*    __restrict__ mins,
    bool is_asym,
    float*         __restrict__ output,
    int d_model,
    int vocab_size
) {
    int tok_pos  = blockIdx.y;
    int token_id = tokens[tok_pos];
    if (token_id < 0 || token_id >= vocab_size) return;

    int byte_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_bytes = d_model / 2;
    if (byte_idx >= total_bytes) return;

    int grp    = byte_idx >> 4;   // / 16 bytes per group
    int j      = byte_idx & 15;   // 0..15 within group
    int groups_per_row = d_model / QK4;
    size_t s_idx = static_cast<size_t>(token_id) * groups_per_row + grp;

    float d = __half2float(__ldg(&scales[s_idx]));
    float m = is_asym ? __half2float(__ldg(&mins[s_idx])) : (-8.0f * d);

    uint8_t packed = __ldg(&qdata[static_cast<size_t>(token_id) * total_bytes + byte_idx]);
    float v_lo = d * static_cast<float>(packed & 0xF) + m;
    float v_hi = d * static_cast<float>((packed >> 4) & 0xF) + m;

    float* dst = output + static_cast<size_t>(tok_pos) * d_model + grp * QK4;
    dst[j]      = v_lo;
    dst[j + 16] = v_hi;
}

void launch_embedding_f32(
    const int* d_tokens,
    const float* d_table,
    float* d_out,
    int seq_len,
    int d_model,
    int vocab_size,
    cudaStream_t stream
) {
    int work_items = (d_model / 4) + (d_model % 4);
    int blocks_x = (work_items + DEFAULT_BLOCK_SIZE - 1) / DEFAULT_BLOCK_SIZE;
    dim3 grid(blocks_x, seq_len);
    embedding_f32_kernel<<<grid, DEFAULT_BLOCK_SIZE, 0, stream>>>(
        d_tokens, d_table, d_out, d_model, vocab_size
    );
    CUDA_CHECK_LAST();
}

void launch_embedding_q8(
    const int* d_tokens,
    const Q8Tensor& table,
    float* d_out,
    int seq_len,
    cudaStream_t stream
) {
    int total_vec4 = table.cols / 4;
    int blocks_x = (total_vec4 + DEFAULT_BLOCK_SIZE - 1) / DEFAULT_BLOCK_SIZE;
    dim3 grid(blocks_x, seq_len);
    embedding_q8_kernel<<<grid, DEFAULT_BLOCK_SIZE, 0, stream>>>(
        d_tokens, table.data, table.scales, d_out, table.cols, table.rows
    );
    CUDA_CHECK_LAST();
}

void launch_embedding_q4(
    const int* d_tokens,
    const Q4Tensor& table,
    float* d_out,
    int seq_len,
    cudaStream_t stream
) {
    int total_bytes = table.cols / 2;
    int blocks_x = (total_bytes + DEFAULT_BLOCK_SIZE - 1) / DEFAULT_BLOCK_SIZE;
    dim3 grid(blocks_x, seq_len);
    embedding_q4_kernel<<<grid, DEFAULT_BLOCK_SIZE, 0, stream>>>(
        d_tokens, table.data, table.scales, table.mins, table.is_asym,
        d_out, table.cols, table.rows
    );
    CUDA_CHECK_LAST();
}

} // namespace lw

#ifndef ENGINE_LIB
int main() {
    using namespace lw;

    const int vocab_size = 4096;
    const int d_model    = 2048;
    const int seq_len    = 128;

    std::vector<float> h_table(static_cast<size_t>(vocab_size) * d_model);
    for (size_t i = 0; i < h_table.size(); ++i) {
        h_table[i] = std::sin(static_cast<float>(i % 997) * 0.013f);
    }

    std::vector<int> h_tokens(seq_len);
    for (int i = 0; i < seq_len; ++i) {
        h_tokens[i] = (i * 131 + 17) % vocab_size;
    }

    std::vector<float> h_ref(static_cast<size_t>(seq_len) * d_model);
    for (int s = 0; s < seq_len; ++s) {
        const float* src = h_table.data() + static_cast<size_t>(h_tokens[s]) * d_model;
        std::copy(src, src + d_model, h_ref.data() + static_cast<size_t>(s) * d_model);
    }

    int*   d_tokens = nullptr;
    float* d_table  = nullptr;
    float* d_out    = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tokens, seq_len * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_table, h_table.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, h_ref.size() * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_tokens, h_tokens.data(), seq_len * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_table, h_table.data(), h_table.size() * sizeof(float), cudaMemcpyHostToDevice));

    // 1. FP32 Embedding
    launch_embedding_f32(d_tokens, d_table, d_out, seq_len, d_model, vocab_size);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> h_out_f32(h_ref.size());
    CUDA_CHECK(cudaMemcpy(h_out_f32.data(), d_out, h_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
    float err_f32 = max_abs_diff(h_ref, h_out_f32);

    // 2. Q8 Embedding
    Q8Tensor q8_table = alloc_q8_device(vocab_size, d_model, false);
    upload_q8_host_to_device(h_table.data(), q8_table);
    launch_embedding_q8(d_tokens, q8_table, d_out, seq_len);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> h_out_q8(h_ref.size());
    CUDA_CHECK(cudaMemcpy(h_out_q8.data(), d_out, h_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
    float cos_q8 = cosine_similarity(h_ref, h_out_q8);

    // 3. Q4_0 Embedding
    Q4Tensor q4_table = alloc_q4_device(vocab_size, d_model, false);
    upload_q4_host_to_device(h_table.data(), q4_table);
    GpuTimer timer;
    timer.start();
    for (int it = 0; it < 20; ++it) {
        launch_embedding_q4(d_tokens, q4_table, d_out, seq_len);
    }
    float ms_q4 = timer.stop_ms() / 20.0f;
    std::vector<float> h_out_q4(h_ref.size());
    CUDA_CHECK(cudaMemcpy(h_out_q4.data(), d_out, h_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
    float cos_q4 = cosine_similarity(h_ref, h_out_q4);

    std::cout << "[Embedding] FP32 max_err=" << err_f32
              << " | Q8 cos_sim=" << cos_q8
              << " | Q4 cos_sim=" << cos_q4
              << " | Q4 time=" << ms_q4 << " ms\n";

    bool ok = (err_f32 < 1e-6f) && (cos_q8 > 0.9999f) && (cos_q4 > 0.99f);
    std::cout << "Result: " << (ok ? "PASS" : "FAIL") << "\n";

    free_q8_device(q8_table);
    free_q4_device(q4_table);
    cudaFree(d_tokens);
    cudaFree(d_table);
    cudaFree(d_out);
    return ok ? 0 : 1;
}
#endif
