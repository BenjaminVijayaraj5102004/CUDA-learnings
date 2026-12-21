#include "common.cuh"

namespace lw {

// ---------------------------------------------------------------------------
// Turing sm_75 PagedAttention Decode Kernel
// - Supports GQA/MQA and both FP16 and INT8-quantized paged KV pools
// - 4 warps (128 threads) per (batch, q_head) CTA iterate over logical blocks
//   in parallel using online softmax, then merge via exact log-sum-exp!
// ---------------------------------------------------------------------------

constexpr int PA_WARPS = 4;
constexpr int PA_MAX_D_ITERS = 8; // Supports head_dim <= 256

__global__ void paged_attention_kernel(
    const float*  __restrict__ q,             // [batch, num_q_heads, head_dim]
    const half*   __restrict__ k_pool_f16,
    const half*   __restrict__ v_pool_f16,
    const int8_t* __restrict__ k_pool_q8,
    const int8_t* __restrict__ v_pool_q8,
    const half*   __restrict__ k_scales,
    const half*   __restrict__ v_scales,
    const int*    __restrict__ block_tables,  // [batch, max_blocks_per_seq]
    const int*    __restrict__ seq_lens,      // [batch]
    float*        __restrict__ out,           // [batch, num_q_heads, head_dim]
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int block_size,
    int max_blocks_per_seq,
    float scale,
    bool use_int8
) {
    int batch_idx = blockIdx.x;
    int q_head    = blockIdx.y;
    int gqa_ratio = num_q_heads / num_kv_heads;
    int kv_head   = q_head / gqa_ratio;

    int warp_id = threadIdx.y; // 0..PA_WARPS-1
    int lane    = threadIdx.x; // 0..31

    int seq_len = seq_lens[batch_idx];
    if (seq_len <= 0) return;

    int d_iters = (head_dim + WARP_SIZE - 1) / WARP_SIZE;
    float q_reg[PA_MAX_D_ITERS];
    float o_reg[PA_MAX_D_ITERS];
    #pragma unroll
    for (int it = 0; it < PA_MAX_D_ITERS; ++it) {
        q_reg[it] = 0.0f;
        o_reg[it] = 0.0f;
    }

    const float* q_ptr = q + (static_cast<size_t>(batch_idx) * num_q_heads + q_head) * head_dim;
    for (int it = 0; it < d_iters; ++it) {
        int d = lane + it * WARP_SIZE;
        if (d < head_dim) {
            q_reg[it] = __ldg(&q_ptr[d]);
        }
    }

    float m_w = -FLT_MAX;
    float l_w = 0.0f;

    int num_logical_blocks = (seq_len + block_size - 1) / block_size;
    const int* seq_blk_tbl = block_tables + static_cast<size_t>(batch_idx) * max_blocks_per_seq;

    for (int lb = warp_id; lb < num_logical_blocks; lb += PA_WARPS) {
        int phys_blk = seq_blk_tbl[lb];
        int valid_toks = min(block_size, seq_len - lb * block_size);

        size_t blk_head_slot_base = (static_cast<size_t>(phys_blk) * num_kv_heads + kv_head) * block_size;

        for (int t = 0; t < valid_toks; ++t) {
            size_t slot_idx  = blk_head_slot_base + t;
            size_t elem_base = slot_idx * head_dim;

            float ks = use_int8 ? __half2float(__ldg(&k_scales[slot_idx])) : 1.0f;
            float vs = use_int8 ? __half2float(__ldg(&v_scales[slot_idx])) : 1.0f;

            float partial = 0.0f;
            for (int it = 0; it < d_iters; ++it) {
                int d = lane + it * WARP_SIZE;
                if (d < head_dim) {
                    float kval = use_int8
                        ? (ks * static_cast<float>(__ldg(&k_pool_q8[elem_base + d])))
                        : __half2float(__ldg(&k_pool_f16[elem_base + d]));
                    partial += q_reg[it] * kval;
                }
            }
            float score = warp_reduce_sum(partial) * scale;

            float m_new = fmaxf(m_w, score);
            float alpha = (m_w < -1e20f) ? 0.0f : __expf(m_w - m_new);
            float p     = __expf(score - m_new);
            l_w = l_w * alpha + p;
            m_w = m_new;

            for (int it = 0; it < d_iters; ++it) {
                int d = lane + it * WARP_SIZE;
                if (d < head_dim) {
                    float vval = use_int8
                        ? (vs * static_cast<float>(__ldg(&v_pool_q8[elem_base + d])))
                        : __half2float(__ldg(&v_pool_f16[elem_base + d]));
                    o_reg[it] = o_reg[it] * alpha + p * vval;
                }
            }
        }
    }

    // Merge PA_WARPS partial online-softmax states across shared memory
    extern __shared__ float smem[];
    float* smem_m = smem;                          // [PA_WARPS]
    float* smem_l = smem + PA_WARPS;               // [PA_WARPS]
    float* smem_o = smem + 2 * PA_WARPS;           // [PA_WARPS * head_dim]

    if (lane == 0) {
        smem_m[warp_id] = m_w;
        smem_l[warp_id] = l_w;
    }
    for (int it = 0; it < d_iters; ++it) {
        int d = lane + it * WARP_SIZE;
        if (d < head_dim) {
            smem_o[warp_id * head_dim + d] = o_reg[it];
        }
    }
    __syncthreads();

    // Warp 0 merges and writes final normalized output
    if (warp_id == 0) {
        float g_m = -FLT_MAX;
        #pragma unroll
        for (int w = 0; w < PA_WARPS; ++w) {
            if (smem_l[w] > 0.0f) {
                g_m = fmaxf(g_m, smem_m[w]);
            }
        }

        float g_l = 0.0f;
        float merged_o[PA_MAX_D_ITERS];
        #pragma unroll
        for (int it = 0; it < PA_MAX_D_ITERS; ++it) merged_o[it] = 0.0f;

        #pragma unroll
        for (int w = 0; w < PA_WARPS; ++w) {
            if (smem_l[w] > 0.0f) {
                float factor = __expf(smem_m[w] - g_m);
                g_l += smem_l[w] * factor;
                for (int it = 0; it < d_iters; ++it) {
                    int d = lane + it * WARP_SIZE;
                    if (d < head_dim) {
                        merged_o[it] += smem_o[w * head_dim + d] * factor;
                    }
                }
            }
        }

        float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
        float* o_ptr = out + (static_cast<size_t>(batch_idx) * num_q_heads + q_head) * head_dim;
        for (int it = 0; it < d_iters; ++it) {
            int d = lane + it * WARP_SIZE;
            if (d < head_dim) {
                o_ptr[d] = merged_o[it] * inv_l;
            }
        }
    }
}

void launch_paged_attention(
    const float* d_q,
    const PagedKVCache& cache,
    const int* d_block_tables,
    const int* d_seq_lens,
    float* d_out,
    int batch_size,
    int num_q_heads,
    int max_num_blocks_per_seq,
    float scale,
    cudaStream_t stream
) {
    dim3 block(WARP_SIZE, PA_WARPS);
    dim3 grid(batch_size, num_q_heads);
    size_t smem_bytes = (2 * PA_WARPS + PA_WARPS * cache.head_dim) * sizeof(float);
    paged_attention_kernel<<<grid, block, smem_bytes, stream>>>(
        d_q,
        cache.k_pool_f16, cache.v_pool_f16,
        cache.k_pool_q8, cache.v_pool_q8,
        cache.k_scales, cache.v_scales,
        d_block_tables, d_seq_lens, d_out,
        num_q_heads, cache.num_kv_heads, cache.head_dim, cache.block_size,
        max_num_blocks_per_seq, scale, cache.use_int8
    );
    CUDA_CHECK_LAST();
}

} // namespace lw

#ifndef ENGINE_LIB
static void upload_test_kv_cache(
    lw::PagedKVCache& cache,
    const std::vector<float>& h_k,
    const std::vector<float>& h_v,
    const std::vector<int>& h_slots
) {
    using namespace lw;
    size_t pool_elems  = static_cast<size_t>(cache.num_blocks) * cache.num_kv_heads * cache.block_size * cache.head_dim;
    size_t scale_elems = static_cast<size_t>(cache.num_blocks) * cache.num_kv_heads * cache.block_size;

    if (!cache.use_int8) {
        std::vector<half> hk(pool_elems, __float2half(0.0f)), hv(pool_elems, __float2half(0.0f));
        for (size_t t = 0; t < h_slots.size(); ++t) {
            int b = h_slots[t] / cache.block_size;
            int o = h_slots[t] % cache.block_size;
            for (int h = 0; h < cache.num_kv_heads; ++h) {
                size_t dst_base = ((static_cast<size_t>(b) * cache.num_kv_heads + h) * cache.block_size + o) * cache.head_dim;
                size_t src_base = (t * cache.num_kv_heads + h) * cache.head_dim;
                for (int d = 0; d < cache.head_dim; ++d) {
                    hk[dst_base + d] = __float2half(h_k[src_base + d]);
                    hv[dst_base + d] = __float2half(h_v[src_base + d]);
                }
            }
        }
        CUDA_CHECK(cudaMemcpy(cache.k_pool_f16, hk.data(), hk.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(cache.v_pool_f16, hv.data(), hv.size() * sizeof(half), cudaMemcpyHostToDevice));
    } else {
        std::vector<int8_t> hk(pool_elems, 0), hv(pool_elems, 0);
        std::vector<half> hks(scale_elems, __float2half(0.0f)), hvs(scale_elems, __float2half(0.0f));
        for (size_t t = 0; t < h_slots.size(); ++t) {
            int b = h_slots[t] / cache.block_size;
            int o = h_slots[t] % cache.block_size;
            for (int h = 0; h < cache.num_kv_heads; ++h) {
                size_t slot_idx = (static_cast<size_t>(b) * cache.num_kv_heads + h) * cache.block_size + o;
                size_t dst_base = slot_idx * cache.head_dim;
                size_t src_base = (t * cache.num_kv_heads + h) * cache.head_dim;
                float ka = 0.0f, va = 0.0f;
                for (int d = 0; d < cache.head_dim; ++d) {
                    ka = std::max(ka, std::fabs(h_k[src_base + d]));
                    va = std::max(va, std::fabs(h_v[src_base + d]));
                }
                float ks = ka / 127.0f, vs = va / 127.0f;
                float iks = (ks > 0.0f) ? (1.0f / ks) : 0.0f;
                float ivs = (vs > 0.0f) ? (1.0f / vs) : 0.0f;
                hks[slot_idx] = __float2half(ks);
                hvs[slot_idx] = __float2half(vs);
                for (int d = 0; d < cache.head_dim; ++d) {
                    hk[dst_base + d] = static_cast<int8_t>(std::max(-127, std::min(127, static_cast<int>(std::lrintf(h_k[src_base + d] * iks)))));
                    hv[dst_base + d] = static_cast<int8_t>(std::max(-127, std::min(127, static_cast<int>(std::lrintf(h_v[src_base + d] * ivs)))));
                }
            }
        }
        CUDA_CHECK(cudaMemcpy(cache.k_pool_q8, hk.data(), hk.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(cache.v_pool_q8, hv.data(), hv.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(cache.k_scales, hks.data(), hks.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(cache.v_scales, hvs.data(), hvs.size() * sizeof(half), cudaMemcpyHostToDevice));
    }
}

int main() {
    using namespace lw;

    const int batch_size   = 2;
    const int num_q_heads  = 8;
    const int num_kv_heads = 2; // GQA 4:1
    const int head_dim     = 64;
    const int block_size   = 16;
    const int num_blocks   = 64;
    const int max_blk_seq  = 16;
    const float scale      = 1.0f / std::sqrt(static_cast<float>(head_dim));

    std::vector<int> h_seq_lens = {75, 43};
    std::vector<int> h_block_tables(batch_size * max_blk_seq, 0);
    int next_phys = 5;
    for (int b = 0; b < batch_size; ++b) {
        int nb = (h_seq_lens[b] + block_size - 1) / block_size;
        for (int lb = 0; lb < nb; ++lb) {
            h_block_tables[b * max_blk_seq + lb] = (next_phys * 7 + 3) % num_blocks;
            next_phys++;
        }
    }

    int total_toks = h_seq_lens[0] + h_seq_lens[1];
    std::vector<float> h_q(batch_size * num_q_heads * head_dim);
    std::vector<float> h_k(total_toks * num_kv_heads * head_dim);
    std::vector<float> h_v(total_toks * num_kv_heads * head_dim);
    std::vector<int>   h_slots(total_toks);

    for (size_t i = 0; i < h_q.size(); ++i) h_q[i] = std::sin(static_cast<float>(i % 151) * 0.05f);
    for (size_t i = 0; i < h_k.size(); ++i) h_k[i] = std::cos(static_cast<float>(i % 179) * 0.04f);
    for (size_t i = 0; i < h_v.size(); ++i) h_v[i] = std::sin(static_cast<float>(i % 193) * 0.03f);

    int offset = 0;
    for (int b = 0; b < batch_size; ++b) {
        for (int t = 0; t < h_seq_lens[b]; ++t) {
            int lb = t / block_size;
            int bo = t % block_size;
            int pb = h_block_tables[b * max_blk_seq + lb];
            h_slots[offset++] = pb * block_size + bo;
        }
    }

    std::vector<float> h_out_ref(batch_size * num_q_heads * head_dim, 0.0f);
    int tok_base[2] = {0, h_seq_lens[0]};
    int gqa = num_q_heads / num_kv_heads;
    for (int b = 0; b < batch_size; ++b) {
        int sl = h_seq_lens[b];
        for (int h = 0; h < num_q_heads; ++h) {
            int kvh = h / gqa;
            std::vector<float> sc(sl);
            float m = -FLT_MAX;
            for (int t = 0; t < sl; ++t) {
                double dot = 0.0;
                for (int d = 0; d < head_dim; ++d) {
                    dot += static_cast<double>(h_q[(b * num_q_heads + h) * head_dim + d]) *
                           h_k[((tok_base[b] + t) * num_kv_heads + kvh) * head_dim + d];
                }
                sc[t] = static_cast<float>(dot) * scale;
                m = std::max(m, sc[t]);
            }
            double l = 0.0;
            for (int t = 0; t < sl; ++t) { sc[t] = std::exp(sc[t] - m); l += sc[t]; }
            for (int d = 0; d < head_dim; ++d) {
                double acc = 0.0;
                for (int t = 0; t < sl; ++t) {
                    acc += static_cast<double>(sc[t]) * h_v[((tok_base[b] + t) * num_kv_heads + kvh) * head_dim + d];
                }
                h_out_ref[(b * num_q_heads + h) * head_dim + d] = static_cast<float>(acc / l);
            }
        }
    }

    float *d_q = nullptr, *d_out = nullptr;
    int *d_bt = nullptr, *d_sl = nullptr;
    CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, h_out_ref.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_bt, h_block_tables.size() * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_sl, h_seq_lens.size() * sizeof(int)));

    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bt, h_block_tables.data(), h_block_tables.size() * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sl, h_seq_lens.data(), h_seq_lens.size() * sizeof(int), cudaMemcpyHostToDevice));

    PagedKVCache f16_cache = alloc_paged_kv_cache(num_blocks, block_size, num_kv_heads, head_dim, false);
    upload_test_kv_cache(f16_cache, h_k, h_v, h_slots);
    launch_paged_attention(d_q, f16_cache, d_bt, d_sl, d_out, batch_size, num_q_heads, max_blk_seq, scale);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> h_out_f16(h_out_ref.size());
    CUDA_CHECK(cudaMemcpy(h_out_f16.data(), d_out, h_out_f16.size() * sizeof(float), cudaMemcpyDeviceToHost));
    float err_f16 = max_abs_diff(h_out_ref, h_out_f16);

    PagedKVCache q8_cache = alloc_paged_kv_cache(num_blocks, block_size, num_kv_heads, head_dim, true);
    upload_test_kv_cache(q8_cache, h_k, h_v, h_slots);
    GpuTimer timer;
    timer.start();
    launch_paged_attention(d_q, q8_cache, d_bt, d_sl, d_out, batch_size, num_q_heads, max_blk_seq, scale);
    float ms = timer.stop_ms();
    std::vector<float> h_out_q8(h_out_ref.size());
    CUDA_CHECK(cudaMemcpy(h_out_q8.data(), d_out, h_out_q8.size() * sizeof(float), cudaMemcpyDeviceToHost));
    float cos_q8 = cosine_similarity(h_out_ref, h_out_q8);

    std::cout << "[PagedAttention] FP16KV max_err=" << err_f16
              << " | Q8KV cos_sim=" << cos_q8
              << " | time=" << ms << " ms\n";

    bool ok = (err_f16 < 5e-3f) && (cos_q8 > 0.999f);
    std::cout << "Result: " << (ok ? "PASS" : "FAIL") << "\n";

    free_paged_kv_cache(f16_cache);
    free_paged_kv_cache(q8_cache);
    cudaFree(d_q); cudaFree(d_out); cudaFree(d_bt); cudaFree(d_sl);
    return ok ? 0 : 1;
}
#endif
