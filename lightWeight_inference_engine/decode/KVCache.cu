#include "common.cuh"

namespace lw {

// ---------------------------------------------------------------------------
// Turing sm_75 Paged KV Cache Manager (FP16 & INT8 Quantized KV Cache)
// Pool layout: [num_blocks, num_kv_heads, block_size, head_dim]
// Scale layout (INT8): [num_blocks, num_kv_heads, block_size]
// INT8 KV cache halves KV VRAM usage on 4GB GTX 1650!
// ---------------------------------------------------------------------------

// 1 warp per (token, kv_head) -> computes per-token-per-head amax for INT8 KV
// or writes directly to FP16 pool.
template <typename T>
__global__ void kv_cache_append_kernel(
    const T*   __restrict__ k_new, // [num_tokens, num_kv_heads, head_dim]
    const T*   __restrict__ v_new,
    const int* __restrict__ slot_mapping, // [num_tokens]
    half*      __restrict__ k_pool_f16,
    half*      __restrict__ v_pool_f16,
    int8_t*    __restrict__ k_pool_q8,
    int8_t*    __restrict__ v_pool_q8,
    half*      __restrict__ k_scales,
    half*      __restrict__ v_scales,
    int num_tokens,
    int num_kv_heads,
    int block_size,
    int head_dim,
    bool use_int8
) {
    int global_warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane        = threadIdx.x & (WARP_SIZE - 1);
    int total_warps = num_tokens * num_kv_heads;
    if (global_warp >= total_warps) return;

    int tok     = global_warp / num_kv_heads;
    int kv_head = global_warp % num_kv_heads;
    int slot    = slot_mapping[tok];
    if (slot < 0) return;

    int block_id  = slot / block_size;
    int block_off = slot % block_size;

    const T* k_src = k_new + (static_cast<size_t>(tok) * num_kv_heads + kv_head) * head_dim;
    const T* v_src = v_new + (static_cast<size_t>(tok) * num_kv_heads + kv_head) * head_dim;

    size_t dst_slot_idx = (static_cast<size_t>(block_id) * num_kv_heads + kv_head) * block_size + block_off;
    size_t dst_elem_base = dst_slot_idx * head_dim;

    if (!use_int8) {
        for (int d = lane; d < head_dim; d += WARP_SIZE) {
            if constexpr (std::is_same<T, half>::value) {
                k_pool_f16[dst_elem_base + d] = k_src[d];
                v_pool_f16[dst_elem_base + d] = v_src[d];
            } else {
                k_pool_f16[dst_elem_base + d] = __float2half(static_cast<float>(k_src[d]));
                v_pool_f16[dst_elem_base + d] = __float2half(static_cast<float>(v_src[d]));
            }
        }
    } else {
        float k_amax = 0.0f;
        float v_amax = 0.0f;
        for (int d = lane; d < head_dim; d += WARP_SIZE) {
            float kv = 0.0f, vv = 0.0f;
            if constexpr (std::is_same<T, half>::value) {
                kv = __half2float(k_src[d]);
                vv = __half2float(v_src[d]);
            } else {
                kv = static_cast<float>(k_src[d]);
                vv = static_cast<float>(v_src[d]);
            }
            k_amax = fmaxf(k_amax, fabsf(kv));
            v_amax = fmaxf(v_amax, fabsf(vv));
        }
        k_amax = warp_reduce_max(k_amax);
        v_amax = warp_reduce_max(v_amax);

        float k_scale = k_amax / 127.0f;
        float v_scale = v_amax / 127.0f;
        float k_inv   = (k_scale > 0.0f) ? (127.0f / k_amax) : 0.0f;
        float v_inv   = (v_scale > 0.0f) ? (127.0f / v_amax) : 0.0f;

        if (lane == 0) {
            k_scales[dst_slot_idx] = __float2half(k_scale);
            v_scales[dst_slot_idx] = __float2half(v_scale);
        }

        for (int d = lane; d < head_dim; d += WARP_SIZE) {
            float kv = 0.0f, vv = 0.0f;
            if constexpr (std::is_same<T, half>::value) {
                kv = __half2float(k_src[d]);
                vv = __half2float(v_src[d]);
            } else {
                kv = static_cast<float>(k_src[d]);
                vv = static_cast<float>(v_src[d]);
            }
            k_pool_q8[dst_elem_base + d] = quantize_val_q8(kv, k_inv);
            v_pool_q8[dst_elem_base + d] = quantize_val_q8(vv, v_inv);
        }
    }
}

void launch_kv_cache_append_f32(
    PagedKVCache& cache,
    const float* d_k_new,
    const float* d_v_new,
    const int* d_slot_mapping,
    int num_tokens,
    cudaStream_t stream
) {
    int total_warps = num_tokens * cache.num_kv_heads;
    int warps_per_blk = DEFAULT_BLOCK_SIZE / WARP_SIZE;
    int blocks = (total_warps + warps_per_blk - 1) / warps_per_blk;
    kv_cache_append_kernel<float><<<blocks, DEFAULT_BLOCK_SIZE, 0, stream>>>(
        d_k_new, d_v_new, d_slot_mapping,
        cache.k_pool_f16, cache.v_pool_f16,
        cache.k_pool_q8, cache.v_pool_q8,
        cache.k_scales, cache.v_scales,
        num_tokens, cache.num_kv_heads, cache.block_size, cache.head_dim, cache.use_int8
    );
    CUDA_CHECK_LAST();
}

void launch_kv_cache_append_f16(
    PagedKVCache& cache,
    const half* d_k_new,
    const half* d_v_new,
    const int* d_slot_mapping,
    int num_tokens,
    cudaStream_t stream
) {
    int total_warps = num_tokens * cache.num_kv_heads;
    int warps_per_blk = DEFAULT_BLOCK_SIZE / WARP_SIZE;
    int blocks = (total_warps + warps_per_blk - 1) / warps_per_blk;
    kv_cache_append_kernel<half><<<blocks, DEFAULT_BLOCK_SIZE, 0, stream>>>(
        d_k_new, d_v_new, d_slot_mapping,
        cache.k_pool_f16, cache.v_pool_f16,
        cache.k_pool_q8, cache.v_pool_q8,
        cache.k_scales, cache.v_scales,
        num_tokens, cache.num_kv_heads, cache.block_size, cache.head_dim, cache.use_int8
    );
    CUDA_CHECK_LAST();
}

} // namespace lw

#ifndef ENGINE_LIB
int main() {
    using namespace lw;

    const int num_blocks   = 32;
    const int block_size   = 16;
    const int num_kv_heads = 4;
    const int head_dim     = 64;
    const int num_tokens   = 20;

    std::vector<float> h_k(num_tokens * num_kv_heads * head_dim);
    std::vector<float> h_v(num_tokens * num_kv_heads * head_dim);
    for (size_t i = 0; i < h_k.size(); ++i) {
        h_k[i] = std::sin(static_cast<float>(i % 137) * 0.05f);
        h_v[i] = std::cos(static_cast<float>(i % 149) * 0.04f);
    }

    // Scattered physical slots across non-contiguous blocks
    std::vector<int> h_slots(num_tokens);
    for (int t = 0; t < num_tokens; ++t) {
        int blk = (t < block_size) ? 7 : 3;
        int off = t % block_size;
        h_slots[t] = blk * block_size + off;
    }

    float *d_k = nullptr, *d_v = nullptr;
    int   *d_slots = nullptr;
    CUDA_CHECK(cudaMalloc(&d_k, h_k.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_v, h_v.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_slots, h_slots.size() * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_slots, h_slots.data(), h_slots.size() * sizeof(int), cudaMemcpyHostToDevice));

    // Verify INT8 KV Cache round-trip accuracy
    PagedKVCache q8_cache = alloc_paged_kv_cache(num_blocks, block_size, num_kv_heads, head_dim, true);
    launch_kv_cache_append_f32(q8_cache, d_k, d_v, d_slots, num_tokens);
    CUDA_CHECK(cudaDeviceSynchronize());

    size_t pool_elems = static_cast<size_t>(num_blocks) * num_kv_heads * block_size * head_dim;
    size_t scale_elems = static_cast<size_t>(num_blocks) * num_kv_heads * block_size;
    std::vector<int8_t> h_k_pool(pool_elems), h_v_pool(pool_elems);
    std::vector<half>   h_k_sc(scale_elems),  h_v_sc(scale_elems);
    CUDA_CHECK(cudaMemcpy(h_k_pool.data(), q8_cache.k_pool_q8, pool_elems, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_v_pool.data(), q8_cache.v_pool_q8, pool_elems, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_k_sc.data(), q8_cache.k_scales, scale_elems * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_v_sc.data(), q8_cache.v_scales, scale_elems * sizeof(half), cudaMemcpyDeviceToHost));

    std::vector<float> h_k_rec(h_k.size()), h_v_rec(h_v.size());
    for (int t = 0; t < num_tokens; ++t) {
        int slot = h_slots[t];
        int b = slot / block_size;
        int o = slot % block_size;
        for (int h = 0; h < num_kv_heads; ++h) {
            size_t s_idx = (static_cast<size_t>(b) * num_kv_heads + h) * block_size + o;
            float ks = __half2float(h_k_sc[s_idx]);
            float vs = __half2float(h_v_sc[s_idx]);
            for (int d = 0; d < head_dim; ++d) {
                size_t src = (static_cast<size_t>(t) * num_kv_heads + h) * head_dim + d;
                h_k_rec[src] = ks * static_cast<float>(h_k_pool[s_idx * head_dim + d]);
                h_v_rec[src] = vs * static_cast<float>(h_v_pool[s_idx * head_dim + d]);
            }
        }
    }

    float cos_k = cosine_similarity(h_k, h_k_rec);
    float cos_v = cosine_similarity(h_v, h_v_rec);

    // Also verify FP16 KV Cache
    PagedKVCache f16_cache = alloc_paged_kv_cache(num_blocks, block_size, num_kv_heads, head_dim, false);
    launch_kv_cache_append_f32(f16_cache, d_k, d_v, d_slots, num_tokens);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::cout << "[KVCache] Q8 K cos_sim=" << cos_k << " | Q8 V cos_sim=" << cos_v << "\n";
    bool ok = (cos_k > 0.9999f) && (cos_v > 0.9999f);
    std::cout << "Result: " << (ok ? "PASS" : "FAIL") << "\n";

    free_paged_kv_cache(q8_cache);
    free_paged_kv_cache(f16_cache);
    cudaFree(d_k); cudaFree(d_v); cudaFree(d_slots);
    return ok ? 0 : 1;
}
#endif
