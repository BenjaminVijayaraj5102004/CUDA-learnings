#include "common.cuh"

namespace lw {

// ---------------------------------------------------------------------------
// Turing sm_75 Split-KV FlashDecoding
// Designed to saturate GTX 1650's 14 SMs even at batch_size = 1 by splitting
// the KV sequence across `num_splits` parallel CTAs, then merging partial
// outputs and log-sum-exp scalars in Phase 2!
// Supports both FP16 and INT8-quantized PagedKVCache + GQA.
// ---------------------------------------------------------------------------

constexpr int FD_WARPS = 4;
constexpr int FD_MAX_D_ITERS = 8;

__global__ void flash_decoding_split_kv_kernel(
    const float*  __restrict__ q,
    const half*   __restrict__ k_pool_f16,
    const half*   __restrict__ v_pool_f16,
    const int8_t* __restrict__ k_pool_q8,
    const int8_t* __restrict__ v_pool_q8,
    const half*   __restrict__ k_scales,
    const half*   __restrict__ v_scales,
    const int*    __restrict__ block_tables,
    const int*    __restrict__ seq_lens,
    float*        __restrict__ partial_o,    // [batch, num_q_heads, num_splits, head_dim]
    float*        __restrict__ partial_lse,  // [batch, num_q_heads, num_splits]
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int block_size,
    int max_blocks_per_seq,
    int num_splits,
    float scale,
    bool use_int8
) {
    int split_idx = blockIdx.x;
    int q_head    = blockIdx.y;
    int batch_idx = blockIdx.z;

    int gqa_ratio = num_q_heads / num_kv_heads;
    int kv_head   = q_head / gqa_ratio;

    int warp_id = threadIdx.y;
    int lane    = threadIdx.x;

    int seq_len = seq_lens[batch_idx];
    int total_logical_blocks = (seq_len + block_size - 1) / block_size;
    int blks_per_split = (total_logical_blocks + num_splits - 1) / num_splits;
    int blk_start = split_idx * blks_per_split;
    int blk_end   = min(total_logical_blocks, blk_start + blks_per_split);

    size_t lse_idx = (static_cast<size_t>(batch_idx) * num_q_heads + q_head) * num_splits + split_idx;
    if (blk_start >= blk_end) {
        if (warp_id == 0 && lane == 0) {
            partial_lse[lse_idx] = -FLT_MAX;
        }
        return;
    }

    int d_iters = (head_dim + WARP_SIZE - 1) / WARP_SIZE;
    float q_reg[FD_MAX_D_ITERS];
    float o_reg[FD_MAX_D_ITERS];
    #pragma unroll
    for (int it = 0; it < FD_MAX_D_ITERS; ++it) {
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
    const int* seq_blk_tbl = block_tables + static_cast<size_t>(batch_idx) * max_blocks_per_seq;

    for (int lb = blk_start + warp_id; lb < blk_end; lb += FD_WARPS) {
        int phys_blk   = seq_blk_tbl[lb];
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

    extern __shared__ float smem[];
    float* smem_m = smem;
    float* smem_l = smem + FD_WARPS;
    float* smem_o = smem + 2 * FD_WARPS;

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

    if (warp_id == 0) {
        float g_m = -FLT_MAX;
        #pragma unroll
        for (int w = 0; w < FD_WARPS; ++w) {
            if (smem_l[w] > 0.0f) g_m = fmaxf(g_m, smem_m[w]);
        }

        float g_l = 0.0f;
        float merged_o[FD_MAX_D_ITERS];
        #pragma unroll
        for (int it = 0; it < FD_MAX_D_ITERS; ++it) merged_o[it] = 0.0f;

        #pragma unroll
        for (int w = 0; w < FD_WARPS; ++w) {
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

        if (lane == 0) {
            partial_lse[lse_idx] = (g_l > 0.0f) ? (g_m + logf(g_l)) : -FLT_MAX;
        }
        float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
        float* dst_o = partial_o + lse_idx * head_dim;
        for (int it = 0; it < d_iters; ++it) {
            int d = lane + it * WARP_SIZE;
            if (d < head_dim) {
                dst_o[d] = merged_o[it] * inv_l;
            }
        }
    }
}

__global__ void flash_decoding_reduce_kernel(
    const float* __restrict__ partial_o,
    const float* __restrict__ partial_lse,
    float*       __restrict__ out,
    int num_q_heads,
    int head_dim,
    int num_splits
) {
    int q_head    = blockIdx.x;
    int batch_idx = blockIdx.y;
    int d         = threadIdx.x;
    if (d >= head_dim) return;

    size_t base_lse = (static_cast<size_t>(batch_idx) * num_q_heads + q_head) * num_splits;

    float max_lse = -FLT_MAX;
    for (int s = 0; s < num_splits; ++s) {
        max_lse = fmaxf(max_lse, partial_lse[base_lse + s]);
    }

    float sum_w = 0.0f;
    float acc_o = 0.0f;
    if (max_lse > -1e20f) {
        for (int s = 0; s < num_splits; ++s) {
            float lse = partial_lse[base_lse + s];
            if (lse > -1e20f) {
                float w = __expf(lse - max_lse);
                sum_w += w;
                acc_o += w * partial_o[(base_lse + s) * head_dim + d];
            }
        }
    }

    float inv_w = (sum_w > 0.0f) ? (1.0f / sum_w) : 0.0f;
    out[(static_cast<size_t>(batch_idx) * num_q_heads + q_head) * head_dim + d] = acc_o * inv_w;
}

void launch_flash_decoding(
    const float* d_q,
    const PagedKVCache& cache,
    const int* d_block_tables,
    const int* d_seq_lens,
    float* d_partial_o,
    float* d_partial_lse,
    float* d_out,
    int batch_size,
    int num_q_heads,
    int max_num_blocks_per_seq,
    int num_splits,
    float scale,
    cudaStream_t stream
) {
    dim3 block1(WARP_SIZE, FD_WARPS);
    dim3 grid1(num_splits, num_q_heads, batch_size);
    size_t smem_bytes = (2 * FD_WARPS + FD_WARPS * cache.head_dim) * sizeof(float);

    flash_decoding_split_kv_kernel<<<grid1, block1, smem_bytes, stream>>>(
        d_q,
        cache.k_pool_f16, cache.v_pool_f16,
        cache.k_pool_q8, cache.v_pool_q8,
        cache.k_scales, cache.v_scales,
        d_block_tables, d_seq_lens,
        d_partial_o, d_partial_lse,
        num_q_heads, cache.num_kv_heads, cache.head_dim, cache.block_size,
        max_num_blocks_per_seq, num_splits, scale, cache.use_int8
    );
    CUDA_CHECK_LAST();

    dim3 grid2(num_q_heads, batch_size);
    int threads2 = ((cache.head_dim + 31) / 32) * 32;
    flash_decoding_reduce_kernel<<<grid2, threads2, 0, stream>>>(
        d_partial_o, d_partial_lse, d_out, num_q_heads, cache.head_dim, num_splits
    );
    CUDA_CHECK_LAST();
}

} // namespace lw

#ifndef ENGINE_LIB
int main() {
    using namespace lw;

    const int batch_size   = 1;
    const int num_q_heads  = 12;
    const int num_kv_heads = 4; // GQA 3:1
    const int head_dim     = 64;
    const int block_size   = 16;
    const int seq_len      = 1024;
    const int num_blocks   = 80;
    const int max_blk_seq  = 64;
    const int num_splits   = 8;
    const float scale      = 1.0f / std::sqrt(static_cast<float>(head_dim));

    std::vector<int> h_seq_lens = {seq_len};
    std::vector<int> h_block_tables(max_blk_seq, 0);
    for (int lb = 0; lb < max_blk_seq; ++lb) {
        h_block_tables[lb] = (lb * 13 + 7) % num_blocks;
    }

    std::vector<float> h_q(num_q_heads * head_dim);
    std::vector<float> h_k(seq_len * num_kv_heads * head_dim);
    std::vector<float> h_v(seq_len * num_kv_heads * head_dim);
    for (size_t i = 0; i < h_q.size(); ++i) h_q[i] = std::sin(static_cast<float>(i % 157) * 0.04f);
    for (size_t i = 0; i < h_k.size(); ++i) h_k[i] = std::cos(static_cast<float>(i % 191) * 0.03f);
    for (size_t i = 0; i < h_v.size(); ++i) h_v[i] = std::sin(static_cast<float>(i % 173) * 0.05f);

    // Exact CPU reference
    std::vector<float> h_out_ref(num_q_heads * head_dim, 0.0f);
    int gqa = num_q_heads / num_kv_heads;
    for (int h = 0; h < num_q_heads; ++h) {
        int kvh = h / gqa;
        std::vector<float> sc(seq_len);
        float m = -FLT_MAX;
        for (int t = 0; t < seq_len; ++t) {
            double dot = 0.0;
            for (int d = 0; d < head_dim; ++d) {
                dot += static_cast<double>(h_q[h * head_dim + d]) * h_k[(t * num_kv_heads + kvh) * head_dim + d];
            }
            sc[t] = static_cast<float>(dot) * scale;
            m = std::max(m, sc[t]);
        }
        double l = 0.0;
        for (int t = 0; t < seq_len; ++t) { sc[t] = std::exp(sc[t] - m); l += sc[t]; }
        for (int d = 0; d < head_dim; ++d) {
            double acc = 0.0;
            for (int t = 0; t < seq_len; ++t) acc += static_cast<double>(sc[t]) * h_v[(t * num_kv_heads + kvh) * head_dim + d];
            h_out_ref[h * head_dim + d] = static_cast<float>(acc / l);
        }
    }

    // Populate INT8 paged KV pool directly on host for standalone verification
    PagedKVCache q8_cache = alloc_paged_kv_cache(num_blocks, block_size, num_kv_heads, head_dim, true);
    size_t pool_elems  = static_cast<size_t>(num_blocks) * num_kv_heads * block_size * head_dim;
    size_t scale_elems = static_cast<size_t>(num_blocks) * num_kv_heads * block_size;
    std::vector<int8_t> hk(pool_elems, 0), hv(pool_elems, 0);
    std::vector<half>   hks(scale_elems, __float2half(0.0f)), hvs(scale_elems, __float2half(0.0f));
    for (int t = 0; t < seq_len; ++t) {
        int pb = h_block_tables[t / block_size];
        int bo = t % block_size;
        for (int kvh = 0; kvh < num_kv_heads; ++kvh) {
            size_t slot_idx = (static_cast<size_t>(pb) * num_kv_heads + kvh) * block_size + bo;
            size_t src_base = (static_cast<size_t>(t) * num_kv_heads + kvh) * head_dim;
            float ka = 0.0f, va = 0.0f;
            for (int d = 0; d < head_dim; ++d) {
                ka = std::max(ka, std::fabs(h_k[src_base + d]));
                va = std::max(va, std::fabs(h_v[src_base + d]));
            }
            float ks = ka / 127.0f, vs = va / 127.0f;
            hks[slot_idx] = __float2half(ks);
            hvs[slot_idx] = __float2half(vs);
            for (int d = 0; d < head_dim; ++d) {
                hk[slot_idx * head_dim + d] = static_cast<int8_t>(std::lrintf(h_k[src_base + d] / ks));
                hv[slot_idx * head_dim + d] = static_cast<int8_t>(std::lrintf(h_v[src_base + d] / vs));
            }
        }
    }
    CUDA_CHECK(cudaMemcpy(q8_cache.k_pool_q8, hk.data(), hk.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(q8_cache.v_pool_q8, hv.data(), hv.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(q8_cache.k_scales, hks.data(), hks.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(q8_cache.v_scales, hvs.data(), hvs.size() * sizeof(half), cudaMemcpyHostToDevice));

    float *d_q = nullptr, *d_po = nullptr, *d_plse = nullptr, *d_out = nullptr;
    int *d_bt = nullptr, *d_sl = nullptr;
    CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_po, static_cast<size_t>(batch_size) * num_q_heads * num_splits * head_dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_plse, static_cast<size_t>(batch_size) * num_q_heads * num_splits * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, h_out_ref.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_bt, h_block_tables.size() * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_sl, sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bt, h_block_tables.data(), h_block_tables.size() * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sl, h_seq_lens.data(), sizeof(int), cudaMemcpyHostToDevice));

    launch_flash_decoding(d_q, q8_cache, d_bt, d_sl, d_po, d_plse, d_out,
                          batch_size, num_q_heads, max_blk_seq, num_splits, scale);
    GpuTimer timer;
    timer.start();
    for (int it = 0; it < 20; ++it) {
        launch_flash_decoding(d_q, q8_cache, d_bt, d_sl, d_po, d_plse, d_out,
                              batch_size, num_q_heads, max_blk_seq, num_splits, scale);
    }
    float ms = timer.stop_ms() / 20.0f;

    std::vector<float> h_out_gpu(h_out_ref.size());
    CUDA_CHECK(cudaMemcpy(h_out_gpu.data(), d_out, h_out_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost));
    float cos = cosine_similarity(h_out_ref, h_out_gpu);

    std::cout << "[FlashDecoding] Split=" << num_splits << " Seq=" << seq_len
              << " Q8KV cos_sim=" << cos << " | time=" << ms << " ms\n";

    bool ok = (cos > 0.999f);
    std::cout << "Result: " << (ok ? "PASS" : "FAIL") << "\n";

    free_paged_kv_cache(q8_cache);
    cudaFree(d_q); cudaFree(d_po); cudaFree(d_plse); cudaFree(d_out);
    cudaFree(d_bt); cudaFree(d_sl);
    return ok ? 0 : 1;
}
#endif
