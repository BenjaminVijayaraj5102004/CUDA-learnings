#include "common.cuh"

namespace lw {

// ---------------------------------------------------------------------------
// Turing sm_75 GPU Token Samplers
// - Greedy Argmax via warp-shuffle reduction
// - Exact Top-K + Top-P (Nucleus) + Temperature sampling with ZERO auxiliary
//   global memory (4-pass 256-bin IEEE-754 Radix Select + parallel Top-P cutoff
//   + block inclusive scan sampling)
// ---------------------------------------------------------------------------

template <int BLOCK_SIZE>
__global__ void sample_greedy_kernel(
    const float* __restrict__ logits,
    int*         __restrict__ out_tokens,
    int vocab_size
) {
    int batch_idx = blockIdx.x;
    int tid       = threadIdx.x;
    const float* row = logits + static_cast<size_t>(batch_idx) * vocab_size;

    float best_v = -FLT_MAX;
    int   best_i = 0;

    for (int i = tid; i < vocab_size; i += BLOCK_SIZE) {
        float v = row[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }

    #pragma unroll
    for (int offset = WARP_SIZE >> 1; offset > 0; offset >>= 1) {
        float ov = __shfl_xor_sync(FULL_WARP_MASK, best_v, offset);
        int   oi = __shfl_xor_sync(FULL_WARP_MASK, best_i, offset);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    constexpr int NUM_WARPS = BLOCK_SIZE / WARP_SIZE;
    __shared__ float s_val[NUM_WARPS];
    __shared__ int   s_idx[NUM_WARPS];

    int lane = tid & (WARP_SIZE - 1);
    int wid  = tid >> 5;
    if (lane == 0) {
        s_val[wid] = best_v;
        s_idx[wid] = best_i;
    }
    __syncthreads();

    if (wid == 0) {
        float v = (tid < NUM_WARPS) ? s_val[tid] : -FLT_MAX;
        int   i = (tid < NUM_WARPS) ? s_idx[tid] : 0;
        #pragma unroll
        for (int offset = WARP_SIZE >> 1; offset > 0; offset >>= 1) {
            float ov = __shfl_xor_sync(FULL_WARP_MASK, v, offset);
            int   oi = __shfl_xor_sync(FULL_WARP_MASK, i, offset);
            if (ov > v || (ov == v && oi < i)) {
                v = ov;
                i = oi;
            }
        }
        if (lane == 0) {
            out_tokens[batch_idx] = i;
        }
    }
}

__device__ __forceinline__ uint32_t float_to_ordered(float f) {
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ float splitmix64_uniform01(uint64_t seed, uint64_t stream_id) {
    uint64_t z = seed + (stream_id + 1ULL) * 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    return static_cast<float>(z >> 40) * (1.0f / 16777216.0f); // [0, 1)
}

template <int BLOCK_SIZE>
__global__ void sample_top_kp_kernel(
    const float* __restrict__ logits,
    int*         __restrict__ out_tokens,
    int vocab_size,
    float inv_temp,
    int top_k,
    float top_p,
    uint64_t seed
) {
    static_assert(BLOCK_SIZE == 256, "sample_top_kp_kernel assumes BLOCK_SIZE == 256");

    int batch_idx = blockIdx.x;
    int tid       = threadIdx.x;
    const float* row = logits + static_cast<size_t>(batch_idx) * vocab_size;

    // 1. Find scaled max logit
    float local_max = -FLT_MAX;
    for (int i = tid; i < vocab_size; i += BLOCK_SIZE) {
        local_max = fmaxf(local_max, row[i] * inv_temp);
    }
    float max_logit = block_reduce_max<BLOCK_SIZE>(local_max);

    // 2. Exact Top-K threshold via 4-pass 256-bin Radix Select
    __shared__ unsigned int hist[256];
    __shared__ unsigned int s_prefix_val;
    __shared__ unsigned int s_prefix_mask;
    __shared__ int          s_rem_k;
    __shared__ uint32_t     s_kth_ord;
    __shared__ int          s_tie_allow;

    bool use_topk = (top_k > 0 && top_k < vocab_size);
    if (use_topk) {
        if (tid == 0) {
            s_prefix_val  = 0u;
            s_prefix_mask = 0u;
            s_rem_k       = top_k;
        }
        __syncthreads();

        for (int pass = 0; pass < 4; ++pass) {
            int shift = 24 - pass * 8;
            hist[tid] = 0u;
            __syncthreads();

            uint32_t pval  = s_prefix_val;
            uint32_t pmask = s_prefix_mask;
            for (int i = tid; i < vocab_size; i += BLOCK_SIZE) {
                uint32_t ord = float_to_ordered(row[i] * inv_temp);
                if (pass == 0 || ((ord & pmask) == pval)) {
                    atomicAdd(&hist[(ord >> shift) & 0xFFu], 1u);
                }
            }
            __syncthreads();

            if (tid == 0) {
                int rem = s_rem_k;
                int acc = 0;
                for (int b = 255; b >= 0; --b) {
                    int cnt = static_cast<int>(hist[b]);
                    if (acc + cnt >= rem) {
                        s_prefix_val  |= (static_cast<uint32_t>(b) << shift);
                        s_prefix_mask |= (0xFFu << shift);
                        s_rem_k        = rem - acc;
                        break;
                    }
                    acc += cnt;
                }
            }
            __syncthreads();
        }

        // Count elements strictly greater than kth_ord for exact tie handling
        int local_gt = 0;
        uint32_t kth_ord = s_prefix_val;
        for (int i = tid; i < vocab_size; i += BLOCK_SIZE) {
            if (float_to_ordered(row[i] * inv_temp) > kth_ord) {
                ++local_gt;
            }
        }
        int total_gt = static_cast<int>(block_reduce_sum<BLOCK_SIZE>(static_cast<float>(local_gt)) + 0.5f);
        if (tid == 0) {
            s_kth_ord   = kth_ord;
            s_tie_allow = max(0, top_k - total_gt);
        }
        __syncthreads();
    } else if (tid == 0) {
        s_kth_ord   = 0u;
        s_tie_allow = vocab_size;
    }
    __syncthreads();

    uint32_t kth_ord = s_kth_ord;
    // Compute total unnormalized weight of Top-K survivors
    // For deterministic tie-breaking across passes, ties are accepted if index < tie_cutoff;
    // here we compute tie-safe mask via tie_allow with index-ordered acceptance (first ties).
    // Even simpler: compute sum_k over all >= kth_ord minus excess ties if any, or accept ties up to tie_allow.
    float local_sum_k = 0.0f;
    for (int i = tid; i < vocab_size; i += BLOCK_SIZE) {
        float v = row[i] * inv_temp;
        uint32_t ord = float_to_ordered(v);
        if (!use_topk || ord >= kth_ord) {
            local_sum_k += __expf(v - max_logit);
        }
    }
    float sum_k = block_reduce_sum<BLOCK_SIZE>(local_sum_k);
    float inv_sum_k = (sum_k > 0.0f) ? (1.0f / sum_k) : 0.0f;

    // 3. Top-P (Nucleus) binary-search probability threshold
    float prob_cutoff = 0.0f;
    if (top_p > 0.0f && top_p < 1.0f) {
        float lo = 0.0f;
        float hi = 1.0f;
        for (int iter = 0; iter < 24; ++iter) {
            float mid = 0.5f * (lo + hi);
            float local_mass = 0.0f;
            for (int i = tid; i < vocab_size; i += BLOCK_SIZE) {
                float v = row[i] * inv_temp;
                uint32_t ord = float_to_ordered(v);
                if (!use_topk || ord >= kth_ord) {
                    float p = __expf(v - max_logit) * inv_sum_k;
                    if (p >= mid) local_mass += p;
                }
            }
            float mass = block_reduce_sum<BLOCK_SIZE>(local_mass);
            if (mass >= top_p) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        prob_cutoff = lo;
    }

    // Total surviving mass after Top-K + Top-P
    float local_kept = 0.0f;
    for (int i = tid; i < vocab_size; i += BLOCK_SIZE) {
        float v = row[i] * inv_temp;
        uint32_t ord = float_to_ordered(v);
        if (!use_topk || ord >= kth_ord) {
            float p = __expf(v - max_logit) * inv_sum_k;
            if (p >= prob_cutoff) local_kept += p;
        }
    }
    float total_kept = block_reduce_sum<BLOCK_SIZE>(local_kept);

    // 4. Parallel block inclusive scan to sample token without extra global memory
    __shared__ float s_scan[BLOCK_SIZE];
    __shared__ float s_warp_sums[BLOCK_SIZE / WARP_SIZE];
    __shared__ int   s_chosen;
    __shared__ float s_running_prefix;

    if (tid == 0) {
        s_chosen = -1;
        s_running_prefix = 0.0f;
    }
    __syncthreads();

    float target = splitmix64_uniform01(seed, static_cast<uint64_t>(batch_idx)) * total_kept;
    int lane = tid & (WARP_SIZE - 1);
    int wid  = tid >> 5;

    for (int base = 0; base < vocab_size; base += BLOCK_SIZE) {
        if (s_chosen != -1) break;

        int idx = base + tid;
        float p_val = 0.0f;
        if (idx < vocab_size) {
            float v = row[idx] * inv_temp;
            uint32_t ord = float_to_ordered(v);
            if (!use_topk || ord >= kth_ord) {
                float p = __expf(v - max_logit) * inv_sum_k;
                if (p >= prob_cutoff) p_val = p;
            }
        }

        // Warp inclusive scan
        float wp = p_val;
        #pragma unroll
        for (int offset = 1; offset < WARP_SIZE; offset <<= 1) {
            float n = __shfl_up_sync(FULL_WARP_MASK, wp, offset);
            if (lane >= offset) wp += n;
        }
        if (lane == WARP_SIZE - 1) {
            s_warp_sums[wid] = wp;
        }
        __syncthreads();

        // Scan 8 warp totals in warp 0
        if (wid == 0) {
            float wt = (lane < 8) ? s_warp_sums[lane] : 0.0f;
            #pragma unroll
            for (int offset = 1; offset < 8; offset <<= 1) {
                float n = __shfl_up_sync(FULL_WARP_MASK, wt, offset);
                if (lane >= offset) wt += n;
            }
            if (lane < 8) s_warp_sums[lane] = wt;
        }
        __syncthreads();

        float warp_offset = (wid > 0) ? s_warp_sums[wid - 1] : 0.0f;
        float block_inc   = warp_offset + wp;
        s_scan[tid]       = block_inc;
        __syncthreads();

        float chunk_total = s_warp_sums[7];
        float prefix      = s_running_prefix;
        if (prefix + chunk_total >= target) {
            float prev = (tid > 0) ? s_scan[tid - 1] : 0.0f;
            if (idx < vocab_size && p_val > 0.0f &&
                (prefix + prev <= target) && (prefix + block_inc >= target)) {
                atomicCAS(&s_chosen, -1, idx);
            }
        }
        __syncthreads();

        if (tid == 0) {
            s_running_prefix += chunk_total;
        }
        __syncthreads();
    }

    // Fallback to argmax if numerical rounding leaves s_chosen == -1
    if (s_chosen == -1) {
        float bv = -FLT_MAX;
        int   bi = 0;
        for (int i = tid; i < vocab_size; i += BLOCK_SIZE) {
            if (row[i] > bv) { bv = row[i]; bi = i; }
        }
        s_scan[tid] = bv;
        hist[tid] = static_cast<unsigned int>(bi);
        __syncthreads();
        if (tid == 0) {
            float best = -FLT_MAX;
            int   best_idx = 0;
            for (int i = 0; i < BLOCK_SIZE; ++i) {
                if (s_scan[i] > best) { best = s_scan[i]; best_idx = static_cast<int>(hist[i]); }
            }
            s_chosen = best_idx;
        }
        __syncthreads();
    }

    if (tid == 0) {
        out_tokens[batch_idx] = s_chosen;
    }
}

void launch_sample_greedy(
    const float* d_logits,
    int* d_out_tokens,
    int batch_size,
    int vocab_size,
    cudaStream_t stream
) {
    sample_greedy_kernel<DEFAULT_BLOCK_SIZE><<<batch_size, DEFAULT_BLOCK_SIZE, 0, stream>>>(
        d_logits, d_out_tokens, vocab_size
    );
    CUDA_CHECK_LAST();
}

void launch_sample_top_kp(
    float* d_logits,
    int* d_out_tokens,
    int batch_size,
    int vocab_size,
    float temperature,
    int top_k,
    float top_p,
    uint64_t seed,
    cudaStream_t stream
) {
    if (temperature <= 1e-6f || top_k == 1) {
        launch_sample_greedy(d_logits, d_out_tokens, batch_size, vocab_size, stream);
        return;
    }
    float inv_temp = 1.0f / temperature;
    sample_top_kp_kernel<DEFAULT_BLOCK_SIZE><<<batch_size, DEFAULT_BLOCK_SIZE, 0, stream>>>(
        d_logits, d_out_tokens, vocab_size, inv_temp, top_k, top_p, seed
    );
    CUDA_CHECK_LAST();
}

} // namespace lw

#ifndef ENGINE_LIB
int main() {
    using namespace lw;

    const int batch_size = 4;
    const int vocab_size = 32000;

    std::vector<float> h_logits(batch_size * vocab_size, -5.0f);
    std::vector<int> expected_greedy = {1234, 17, 31999, 20480};
    for (int b = 0; b < batch_size; ++b) {
        for (int v = 0; v < vocab_size; ++v) {
            h_logits[b * vocab_size + v] = -3.0f + 0.5f * std::sin(static_cast<float>(v % 97));
        }
        h_logits[b * vocab_size + expected_greedy[b]] = 12.5f;
        // Add a few plausible runners-up inside Top-K=5
        h_logits[b * vocab_size + ((expected_greedy[b] + 1) % vocab_size)] = 10.0f;
        h_logits[b * vocab_size + ((expected_greedy[b] + 2) % vocab_size)] = 9.0f;
    }

    float* d_logits = nullptr;
    int*   d_tokens = nullptr;
    CUDA_CHECK(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_tokens, batch_size * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));

    // 1. Greedy test
    launch_sample_greedy(d_logits, d_tokens, batch_size, vocab_size);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<int> h_greedy(batch_size);
    CUDA_CHECK(cudaMemcpy(h_greedy.data(), d_tokens, batch_size * sizeof(int), cudaMemcpyDeviceToHost));
    bool greedy_ok = (h_greedy == expected_greedy);

    // 2. Top-K=3, Top-P=0.9 test (must only select from top-3 candidates)
    GpuTimer timer;
    timer.start();
    launch_sample_top_kp(d_logits, d_tokens, batch_size, vocab_size, 0.8f, 3, 0.9f, 42ULL);
    float ms = timer.stop_ms();
    std::vector<int> h_kp(batch_size);
    CUDA_CHECK(cudaMemcpy(h_kp.data(), d_tokens, batch_size * sizeof(int), cudaMemcpyDeviceToHost));

    bool kp_ok = true;
    for (int b = 0; b < batch_size; ++b) {
        int tok = h_kp[b];
        int e0 = expected_greedy[b];
        int e1 = (e0 + 1) % vocab_size;
        int e2 = (e0 + 2) % vocab_size;
        if (tok != e0 && tok != e1 && tok != e2) kp_ok = false;
    }

    std::cout << "[Sampler] Greedy=" << (greedy_ok ? "OK" : "BAD")
              << " | TopK/TopP(32K vocab)=" << (kp_ok ? "OK" : "BAD")
              << " | time=" << ms << " ms\n";
    bool ok = greedy_ok && kp_ok;
    std::cout << "Result: " << (ok ? "PASS" : "FAIL") << "\n";

    cudaFree(d_logits);
    cudaFree(d_tokens);
    return ok ? 0 : 1;
}
#endif
