#include "common.cuh"
#include "RadixCache.hpp"

#include <numeric>

int main() {
    using namespace lw;

    std::cout << "=== Lightweight sm_75 Quantized Inference Engine E2E Test ===\n";

    // Tiny quantized LLaMA-style GQA model dimensions
    const int vocab_size   = 512;
    const int d_model      = 256;
    const int num_q_heads  = 8;
    const int num_kv_heads = 2; // GQA 4:1
    const int head_dim     = 32;
    const int kv_dim       = num_kv_heads * head_dim;
    const int d_ff         = 512;
    const int block_size   = 16;
    const int num_blocks   = 32;
    const int prompt_len   = 32; // Exactly 2 KV blocks for clean RadixCache test
    const float eps        = 1e-5f;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    // Helper to synthesize deterministic weights
    auto make_weights = [](int rows, int cols, float seed_scale) {
        std::vector<float> w(static_cast<size_t>(rows) * cols);
        for (size_t i = 0; i < w.size(); ++i) {
            w[i] = seed_scale * std::sin(static_cast<float>((i * 37 + 13) % 997) * 0.017f);
        }
        return w;
    };

    // Allocate Q4 weights (symmetric Q4_0 and asymmetric Q4_1 mix)
    Q4Tensor W_emb  = alloc_q4_device(vocab_size, d_model, false);
    Q4Tensor W_q    = alloc_q4_device(d_model, d_model, false);
    Q4Tensor W_k    = alloc_q4_device(kv_dim, d_model, true);
    Q4Tensor W_v    = alloc_q4_device(kv_dim, d_model, true);
    Q4Tensor W_o    = alloc_q4_device(d_model, d_model, false);
    Q4Tensor W_gate = alloc_q4_device(d_ff, d_model, false);
    Q4Tensor W_up   = alloc_q4_device(d_ff, d_model, false);
    Q4Tensor W_down = alloc_q4_device(d_model, d_ff, false);
    Q4Tensor W_head = alloc_q4_device(vocab_size, d_model, false);

    upload_q4_host_to_device(make_weights(vocab_size, d_model, 0.35f).data(), W_emb);
    upload_q4_host_to_device(make_weights(d_model, d_model, 0.12f).data(), W_q);
    upload_q4_host_to_device(make_weights(kv_dim, d_model, 0.12f).data(), W_k);
    upload_q4_host_to_device(make_weights(kv_dim, d_model, 0.12f).data(), W_v);
    upload_q4_host_to_device(make_weights(d_model, d_model, 0.12f).data(), W_o);
    upload_q4_host_to_device(make_weights(d_ff, d_model, 0.12f).data(), W_gate);
    upload_q4_host_to_device(make_weights(d_ff, d_model, 0.12f).data(), W_up);
    upload_q4_host_to_device(make_weights(d_model, d_ff, 0.12f).data(), W_down);
    upload_q4_host_to_device(make_weights(vocab_size, d_model, 0.15f).data(), W_head);

    std::vector<float> h_gamma(d_model, 1.0f);
    std::vector<float> h_inv_freq(head_dim / 2);
    for (int i = 0; i < head_dim / 2; ++i) {
        h_inv_freq[i] = std::pow(10000.0f, -2.0f * i / static_cast<float>(head_dim));
    }

    float *d_gamma = nullptr, *d_inv_freq = nullptr;
    CUDA_CHECK(cudaMalloc(&d_gamma, d_model * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_inv_freq, h_inv_freq.size() * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_gamma, h_gamma.data(), d_model * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_inv_freq, h_inv_freq.data(), h_inv_freq.size() * sizeof(float), cudaMemcpyHostToDevice));

    // INT8 Paged KV Cache + Radix Prefix Cache
    PagedKVCache kv_cache = alloc_paged_kv_cache(num_blocks, block_size, num_kv_heads, head_dim, true);
    RadixCache radix(block_size);

    std::vector<int> h_prompt(prompt_len);
    for (int i = 0; i < prompt_len; ++i) h_prompt[i] = (i * 19 + 7) % vocab_size;

    // Buffers for Prefill [prompt_len, ...]
    int   *d_tokens = nullptr, *d_slots = nullptr, *d_out_tok = nullptr;
    float *d_hidden = nullptr, *d_norm = nullptr, *d_q = nullptr, *d_k = nullptr, *d_v = nullptr;
    float *d_attn_o = nullptr, *d_proj = nullptr, *d_ff_out = nullptr, *d_logits = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tokens, prompt_len * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_slots, prompt_len * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_out_tok, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_hidden, prompt_len * d_model * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_norm, prompt_len * d_model * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_q, prompt_len * d_model * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_k, prompt_len * kv_dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_v, prompt_len * kv_dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_attn_o, prompt_len * d_model * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_proj, prompt_len * d_model * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ff_out, prompt_len * d_ff * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_logits, vocab_size * sizeof(float)));

    Q8Tensor act_q8    = alloc_q8_device(prompt_len, d_model, true);
    Q8Tensor ff_q8     = alloc_q8_device(prompt_len, d_ff, true);
    Q8Tensor dec_x_q8  = alloc_q8_device(1, d_model, true);
    Q8Tensor dec_ff_q8 = alloc_q8_device(1, d_ff, true);

    std::vector<int> prompt_blocks = {2, 5};
    std::vector<int> h_slots(prompt_len);
    for (int t = 0; t < prompt_len; ++t) {
        h_slots[t] = prompt_blocks[t / block_size] * block_size + (t % block_size);
    }

    CUDA_CHECK(cudaMemcpy(d_tokens, h_prompt.data(), prompt_len * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_slots, h_slots.data(), prompt_len * sizeof(int), cudaMemcpyHostToDevice));

    GpuTimer timer;
    timer.start();

    // 1. Prefill Pass
    launch_embedding_q4(d_tokens, W_emb, d_hidden, prompt_len);
    launch_rmsnorm_quant_q8(d_hidden, act_q8, d_gamma, eps, prompt_len, d_model);
    launch_gemm_w4a8_dp4a(act_q8, W_q, d_q, prompt_len, d_model, d_model);
    launch_gemm_w4a8_dp4a(act_q8, W_k, d_k, prompt_len, kv_dim, d_model);
    launch_gemm_w4a8_dp4a(act_q8, W_v, d_v, prompt_len, kv_dim, d_model);
    launch_rope_prefill_f32(d_q, d_k, d_inv_freq, nullptr, prompt_len, num_q_heads, num_kv_heads, head_dim, 0, true);
    launch_kv_cache_append_f32(kv_cache, d_k, d_v, d_slots, prompt_len);
    launch_flash_attention_f32(d_q, d_k, d_v, d_attn_o, prompt_len, num_q_heads, num_kv_heads, head_dim, attn_scale, true);
    launch_quantize_f32_to_q8(d_attn_o, act_q8);
    launch_gemm_w4a8_dp4a(act_q8, W_o, d_proj, prompt_len, d_model, d_model);
    launch_fused_add_rmsnorm_f32(d_hidden, d_proj, d_norm, d_gamma, eps, prompt_len, d_model);
    launch_quantize_f32_to_q8(d_norm, act_q8);
    launch_swiglu_q4_fused(act_q8, W_gate, W_up, d_ff_out, prompt_len, d_ff, d_model);
    launch_quantize_f32_to_q8(d_ff_out, ff_q8);
    launch_gemm_w4a8_dp4a(ff_q8, W_down, d_proj, prompt_len, d_model, d_ff);
    launch_residual_add_f32(d_hidden, d_proj, d_hidden, prompt_len * d_model);

    // Logits for last prompt token
    Q8Tensor last_q8 = alloc_q8_device(1, d_model, true);
    launch_rmsnorm_quant_q8(d_hidden + (prompt_len - 1) * d_model, last_q8, d_gamma, eps, 1, d_model);
    launch_q4_gemv_dp4a(last_q8, W_head, d_logits, vocab_size, d_model);
    launch_sample_top_kp(d_logits, d_out_tok, 1, vocab_size, 0.8f, 16, 0.9f, 1234ULL);

    int first_gen_tok = -1;
    CUDA_CHECK(cudaMemcpy(&first_gen_tok, d_out_tok, sizeof(int), cudaMemcpyDeviceToHost));
    float prefill_ms = timer.stop_ms();

    // Register prefix into RadixCache
    int radix_node = radix.insert_prefix(h_prompt, prompt_blocks);
    radix.lock_ref(radix_node);
    auto match = radix.match_prefix(h_prompt);

    // 2. Autoregressive Decode Step (using Radix prefix hit + Q4Gemv + FlashDecoding + Greedy)
    const int num_splits = 4;
    const int max_blks_per_seq = 8;
    std::vector<int> h_bt(max_blks_per_seq, 0);
    h_bt[0] = match.block_ids[0];
    h_bt[1] = match.block_ids[1];
    h_bt[2] = 9; // New physical block for decode token at position 32
    int decode_slot = 9 * block_size + 0;
    int decode_seq_len = prompt_len + 1;

    int *d_bt = nullptr, *d_sl = nullptr;
    float *d_po = nullptr, *d_plse = nullptr;
    CUDA_CHECK(cudaMalloc(&d_bt, max_blks_per_seq * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_sl, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_po, num_q_heads * num_splits * head_dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_plse, num_q_heads * num_splits * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_bt, h_bt.data(), max_blks_per_seq * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sl, &decode_seq_len, sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_tokens, &first_gen_tok, sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_slots, &decode_slot, sizeof(int), cudaMemcpyHostToDevice));

    timer.start();
    launch_embedding_q4(d_tokens, W_emb, d_hidden, 1);
    launch_rmsnorm_quant_q8(d_hidden, dec_x_q8, d_gamma, eps, 1, d_model);
    launch_q4_gemv_dp4a(dec_x_q8, W_q, d_q, d_model, d_model);
    launch_q4_gemv_dp4a(dec_x_q8, W_k, d_k, kv_dim, d_model);
    launch_q4_gemv_dp4a(dec_x_q8, W_v, d_v, kv_dim, d_model);
    launch_rope_prefill_f32(d_q, d_k, d_inv_freq, nullptr, 1, num_q_heads, num_kv_heads, head_dim, prompt_len, true);
    launch_kv_cache_append_f32(kv_cache, d_k, d_v, d_slots, 1);
    launch_flash_decoding(d_q, kv_cache, d_bt, d_sl, d_po, d_plse, d_attn_o,
                          1, num_q_heads, max_blks_per_seq, num_splits, attn_scale);
    launch_quantize_f32_to_q8(d_attn_o, dec_x_q8);
    launch_q4_gemv_dp4a(dec_x_q8, W_o, d_proj, d_model, d_model);
    launch_fused_add_rmsnorm_f32(d_hidden, d_proj, d_norm, d_gamma, eps, 1, d_model);
    launch_quantize_f32_to_q8(d_norm, dec_x_q8);
    launch_swiglu_q4_fused(dec_x_q8, W_gate, W_up, d_ff_out, 1, d_ff, d_model);
    launch_quantize_f32_to_q8(d_ff_out, dec_ff_q8);
    launch_q4_gemv_dp4a(dec_ff_q8, W_down, d_proj, d_model, d_ff);
    launch_residual_add_f32(d_hidden, d_proj, d_hidden, d_model);
    launch_rmsnorm_quant_q8(d_hidden, dec_x_q8, d_gamma, eps, 1, d_model);
    launch_q4_gemv_dp4a(dec_x_q8, W_head, d_logits, vocab_size, d_model);
    launch_sample_greedy(d_logits, d_out_tok, 1, vocab_size);

    int second_gen_tok = -1;
    CUDA_CHECK(cudaMemcpy(&second_gen_tok, d_out_tok, sizeof(int), cudaMemcpyDeviceToHost));
    float decode_ms = timer.stop_ms();

    radix.unlock_ref(radix_node);
    auto evicted = radix.evict(2);

    bool ok = (first_gen_tok >= 0 && first_gen_tok < vocab_size) &&
              (second_gen_tok >= 0 && second_gen_tok < vocab_size) &&
              (match.matched_tokens == prompt_len) &&
              (evicted.size() == 2);

    std::cout << "[E2E] Prefill(" << prompt_len << " toks): " << prefill_ms << " ms -> tok=" << first_gen_tok
              << " | RadixHit=" << match.matched_tokens << " toks"
              << " | Decode(1 tok): " << decode_ms << " ms -> tok=" << second_gen_tok << "\n";
    std::cout << "Result: " << (ok ? "PASS" : "FAIL") << "\n";

    free_q4_device(W_emb); free_q4_device(W_q); free_q4_device(W_k); free_q4_device(W_v);
    free_q4_device(W_o); free_q4_device(W_gate); free_q4_device(W_up); free_q4_device(W_down);
    free_q4_device(W_head);
    free_q8_device(act_q8); free_q8_device(ff_q8);
    free_q8_device(dec_x_q8); free_q8_device(dec_ff_q8); free_q8_device(last_q8);
    free_paged_kv_cache(kv_cache);
    cudaFree(d_gamma); cudaFree(d_inv_freq);
    cudaFree(d_tokens); cudaFree(d_slots); cudaFree(d_out_tok);
    cudaFree(d_hidden); cudaFree(d_norm); cudaFree(d_q); cudaFree(d_k); cudaFree(d_v);
    cudaFree(d_attn_o); cudaFree(d_proj); cudaFree(d_ff_out); cudaFree(d_logits);
    cudaFree(d_bt); cudaFree(d_sl); cudaFree(d_po); cudaFree(d_plse);
    return ok ? 0 : 1;
}
