#include "PosixEngine.hpp"
#include "common.cuh"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <stdexcept>
#include <system_error>

namespace lw {

namespace {

constexpr uint32_t LWQ_MAGIC     = 0x3151574Cu; // "LWQ1" little-endian
constexpr uint32_t LWQ_VERSION_1 = 1u;
constexpr uint32_t LWQ_VERSION   = 2u;

struct alignas(64) LwqFileHeader {
    uint32_t magic;
    uint32_t version;
    ModelConfig config;
    uint32_t num_tensors;
    uint32_t reserved;
};

enum class LwqBlobKind : uint32_t {
    F32 = 0,
    Q4_0 = 1,
    Q4_1 = 2,
    Q8_0 = 3,
    TOKENIZER = 4
};

struct LwqTokBlobHeader {
    uint32_t kind;
    uint32_t chat_style;
    int32_t  vocab_size;
    int32_t  bos_id;
    int32_t  eos_id;
    int32_t  eot_id;
    uint8_t  add_bos;
    uint8_t  add_prefix_space;
    uint16_t pad;
    uint32_t num_merges;
};

struct LwqTensorDesc {
    char name[64];
    uint32_t kind;
    int32_t rows;
    int32_t cols;
    uint64_t data_offset;
    uint64_t data_bytes;
    uint64_t scale_offset;
    uint64_t scale_bytes;
    uint64_t min_or_sum_offset;
    uint64_t min_or_sum_bytes;
};

double monotonic_ms() {
    struct timespec ts {};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<double>(ts.tv_sec) * 1000.0 + static_cast<double>(ts.tv_nsec) * 1e-6;
}

void write_all_posix(int fd, const void* buf, size_t nbytes) {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    size_t written = 0;
    while (written < nbytes) {
        ssize_t w = ::write(fd, p + written, nbytes - written);
        if (w < 0) {
            if (errno == EINTR) continue;
            throw std::system_error(errno, std::generic_category(), "POSIX write failed");
        }
        written += static_cast<size_t>(w);
    }
}

void pad_to_64(int fd, uint64_t& offset) {
    uint64_t rem = offset & 63ULL;
    if (rem != 0ULL) {
        uint64_t pad = 64ULL - rem;
        uint8_t zeros[64] = {};
        write_all_posix(fd, zeros, pad);
        offset += pad;
    }
}

// Kernel to add bias [cols] to each row of x [rows, cols] (used for Qwen2 QKV bias)
__global__ void add_bias_f32_kernel(
    float*       __restrict__ x,
    const float* __restrict__ bias,
    int rows,
    int cols
) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y;
    if (row < rows && col < cols) {
        x[static_cast<size_t>(row) * cols + col] += __ldg(&bias[col]);
    }
}

void launch_add_bias_f32(float* d_x, const float* d_bias, int rows, int cols) {
    if (!d_bias) return;
    dim3 block(DEFAULT_BLOCK_SIZE);
    dim3 grid((cols + DEFAULT_BLOCK_SIZE - 1) / DEFAULT_BLOCK_SIZE, rows);
    add_bias_f32_kernel<<<grid, block>>>(d_x, d_bias, rows, cols);
    CUDA_CHECK_LAST();
}

// Flexible Linear weight wrapper supporting Q4_0, Q4_1, and Q8_0 seamlessly
struct QuantWeight {
    EngineQuantType type = EngineQuantType::Q4_0;
    Q4Tensor q4;
    Q8Tensor q8;

    size_t gpu_bytes() const {
        if (type == EngineQuantType::Q8_0) {
            return static_cast<size_t>(q8.rows) * q8.cols +
                   static_cast<size_t>(q8.rows) * (q8.cols / QK8) * sizeof(half);
        }
        size_t b = static_cast<size_t>(q4.rows) * (q4.cols / 2) +
                   static_cast<size_t>(q4.rows) * (q4.cols / QK4) * sizeof(half);
        if (q4.is_asym) {
            b += static_cast<size_t>(q4.rows) * (q4.cols / QK4) * sizeof(half);
        }
        return b;
    }

    void free_dev() {
        free_q4_device(q4);
        free_q8_device(q8);
    }
};

struct LayerWeights {
    float* d_attn_norm = nullptr;
    float* d_ffn_norm  = nullptr;

    QuantWeight w_q;
    QuantWeight w_k;
    QuantWeight w_v;
    QuantWeight w_o;
    QuantWeight w_gate;
    QuantWeight w_up;
    QuantWeight w_down;

    float* d_b_q = nullptr;
    float* d_b_k = nullptr;
    float* d_b_v = nullptr;

    void free_dev() {
        if (d_attn_norm) cudaFree(d_attn_norm);
        if (d_ffn_norm)  cudaFree(d_ffn_norm);
        if (d_b_q) cudaFree(d_b_q);
        if (d_b_k) cudaFree(d_b_k);
        if (d_b_v) cudaFree(d_b_v);
        d_attn_norm = d_ffn_norm = d_b_q = d_b_k = d_b_v = nullptr;
        w_q.free_dev();
        w_k.free_dev();
        w_v.free_dev();
        w_o.free_dev();
        w_gate.free_dev();
        w_up.free_dev();
        w_down.free_dev();
    }
};

QuantWeight upload_quant_weight(const float* host_f32, int rows, int cols, EngineQuantType qt) {
    QuantWeight qw;
    qw.type = qt;
    if (qt == EngineQuantType::Q8_0) {
        qw.q8 = alloc_q8_device(rows, cols, false);
        upload_q8_host_to_device(host_f32, qw.q8);
    } else {
        bool asym = (qt == EngineQuantType::Q4_1);
        qw.q4 = alloc_q4_device(rows, cols, asym);
        upload_q4_host_to_device(host_f32, qw.q4);
    }
    return qw;
}

float* upload_f32_vec(const float* host_f32, int len) {
    float* d = nullptr;
    CUDA_CHECK(cudaMalloc(&d, static_cast<size_t>(len) * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d, host_f32, static_cast<size_t>(len) * sizeof(float), cudaMemcpyHostToDevice));
    return d;
}

void run_linear(
    const Q8Tensor& act_q8,
    const QuantWeight& w,
    float* d_out,
    int M,
    int N,
    int K
) {
    if (M == 1) {
        if (w.type == EngineQuantType::Q8_0) {
            launch_q8_gemv_dp4a(act_q8, w.q8, d_out, N, K);
        } else {
            launch_q4_gemv_dp4a(act_q8, w.q4, d_out, N, K);
        }
    } else {
        if (w.type == EngineQuantType::Q8_0) {
            launch_gemm_w8a8_dp4a(act_q8, w.q8, d_out, M, N, K);
        } else {
            launch_gemm_w4a8_dp4a(act_q8, w.q4, d_out, M, N, K);
        }
    }
}

} // namespace

struct LwEngine::Impl {
    ModelConfig cfg;
    QuantWeight w_embed;
    QuantWeight w_lm_head;
    bool has_embed = false;
    bool has_lm_head = false;
    float* d_final_norm = nullptr;
    float* d_inv_freq   = nullptr;

    std::vector<LayerWeights> layers;
    std::vector<PagedKVCache> kv_caches;
    RadixCache radix;
    BpeTokenizer tokenizer_obj;

    // Sequence state
    std::vector<int> active_tokens;
    std::vector<int> active_blocks;
    std::vector<int> free_blocks;
    int active_radix_node = 0;

    // Scratch buffers sized dynamically for max_prefill_batch
    int scratch_max_M = 0;
    float* d_hidden   = nullptr;
    float* d_norm     = nullptr;
    float* d_q        = nullptr;
    float* d_k        = nullptr;
    float* d_v        = nullptr;
    float* d_attn_o   = nullptr;
    float* d_proj     = nullptr;
    float* d_gate     = nullptr;
    float* d_up       = nullptr;
    float* d_ff       = nullptr;
    float* d_logits   = nullptr;
    float* d_partial_o   = nullptr;
    float* d_partial_lse = nullptr;
    int*   d_tokens   = nullptr;
    int*   d_slots    = nullptr;
    int*   d_bt       = nullptr;
    int*   d_seq_len  = nullptr;
    int*   d_out_tok  = nullptr;
    Q8Tensor act_q8;
    Q8Tensor ff_q8;

    size_t scratch_bytes = 0;
    static constexpr int FLASH_SPLITS = 8;

    explicit Impl(const ModelConfig& c)
        : cfg(c), layers(c.num_hidden_layers), radix(c.kv_block_size) {
        if (cfg.head_dim <= 0) {
            cfg.head_dim = cfg.hidden_size / cfg.num_attention_heads;
        }
        int num_blocks = (cfg.max_seq_len + cfg.kv_block_size - 1) / cfg.kv_block_size + 4;

        kv_caches.resize(cfg.num_hidden_layers);
        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            kv_caches[l] = alloc_paged_kv_cache(
                num_blocks, cfg.kv_block_size, cfg.num_key_value_heads, cfg.head_dim, cfg.kv_use_int8
            );
        }

        // Precompute RoPE inverse frequencies
        int half_d = cfg.head_dim / 2;
        std::vector<float> inv_freq(half_d);
        for (int i = 0; i < half_d; ++i) {
            inv_freq[i] = std::pow(cfg.rope_theta, -2.0f * static_cast<float>(i) / static_cast<float>(cfg.head_dim));
        }
        d_inv_freq = upload_f32_vec(inv_freq.data(), half_d);

        // Initialize free physical block stack
        free_blocks.reserve(num_blocks);
        for (int b = num_blocks - 1; b >= 0; --b) {
            free_blocks.push_back(b);
        }

        ensure_scratch(std::min(256, cfg.max_seq_len));
    }

    ~Impl() {
        w_embed.free_dev();
        if (has_lm_head) w_lm_head.free_dev();
        if (d_final_norm) cudaFree(d_final_norm);
        if (d_inv_freq) cudaFree(d_inv_freq);
        for (auto& lw_layer : layers) lw_layer.free_dev();
        for (auto& kv : kv_caches) free_paged_kv_cache(kv);
        free_scratch();
    }

    void free_scratch() {
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_hidden); cf(d_norm); cf(d_q); cf(d_k); cf(d_v);
        cf(d_attn_o); cf(d_proj); cf(d_gate); cf(d_up); cf(d_ff); cf(d_logits);
        cf(d_partial_o); cf(d_partial_lse);
        cf(d_tokens); cf(d_slots); cf(d_bt); cf(d_seq_len); cf(d_out_tok);
        free_q8_device(act_q8);
        free_q8_device(ff_q8);
        scratch_max_M = 0;
        scratch_bytes = 0;
    }

    void ensure_scratch(int M) {
        if (M <= scratch_max_M) return;
        free_scratch();
        scratch_max_M = M;
        int q_dim  = cfg.num_attention_heads * cfg.head_dim;
        int kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        int max_blks = (cfg.max_seq_len + cfg.kv_block_size - 1) / cfg.kv_block_size + 4;

        auto alloc_f = [&](float*& ptr, size_t count) {
            CUDA_CHECK(cudaMalloc(&ptr, count * sizeof(float)));
            scratch_bytes += count * sizeof(float);
        };
        auto alloc_i = [&](int*& ptr, size_t count) {
            CUDA_CHECK(cudaMalloc(&ptr, count * sizeof(int)));
            scratch_bytes += count * sizeof(int);
        };

        alloc_f(d_hidden, static_cast<size_t>(M) * cfg.hidden_size);
        alloc_f(d_norm,   static_cast<size_t>(M) * cfg.hidden_size);
        alloc_f(d_q,      static_cast<size_t>(M) * q_dim);
        alloc_f(d_k,      static_cast<size_t>(M) * kv_dim);
        alloc_f(d_v,      static_cast<size_t>(M) * kv_dim);
        alloc_f(d_attn_o, static_cast<size_t>(M) * q_dim);
        alloc_f(d_proj,   static_cast<size_t>(M) * cfg.hidden_size);
        alloc_f(d_gate,   static_cast<size_t>(M) * cfg.intermediate_size);
        alloc_f(d_up,     static_cast<size_t>(M) * cfg.intermediate_size);
        alloc_f(d_ff,     static_cast<size_t>(M) * cfg.intermediate_size);
        alloc_f(d_logits, static_cast<size_t>(cfg.vocab_size));
        alloc_f(d_partial_o, static_cast<size_t>(cfg.num_attention_heads) * FLASH_SPLITS * cfg.head_dim);
        alloc_f(d_partial_lse, static_cast<size_t>(cfg.num_attention_heads) * FLASH_SPLITS);

        alloc_i(d_tokens, M);
        alloc_i(d_slots, M);
        alloc_i(d_bt, max_blks);
        alloc_i(d_seq_len, 1);
        alloc_i(d_out_tok, 1);

        int max_k = std::max(cfg.hidden_size, q_dim);
        act_q8 = alloc_q8_device(M, max_k, true);
        ff_q8  = alloc_q8_device(M, cfg.intermediate_size, true);
        scratch_bytes += static_cast<size_t>(M) * (max_k + cfg.intermediate_size);
    }

    int alloc_kv_block() {
        if (free_blocks.empty()) {
            auto reclaimed = radix.evict(4);
            free_blocks.insert(free_blocks.end(), reclaimed.begin(), reclaimed.end());
            if (free_blocks.empty()) {
                throw std::runtime_error("Out of PagedKVCache blocks; increase max_seq_len");
            }
        }
        int blk = free_blocks.back();
        free_blocks.pop_back();
        return blk;
    }

    void reset_active_sequence() {
        if (active_radix_node > 0) {
            radix.unlock_ref(active_radix_node);
            active_radix_node = 0;
        }
        int cached_blks = static_cast<int>(active_tokens.size()) / cfg.kv_block_size;
        // Any tail block not registered in RadixCache is freed back immediately
        if (static_cast<int>(active_blocks.size()) > cached_blks) {
            free_blocks.push_back(active_blocks.back());
        }
        active_tokens.clear();
        active_blocks.clear();
    }

    int forward_step(
        const std::vector<int>& new_tokens,
        int start_pos,
        float temperature,
        int top_k,
        float top_p,
        uint64_t seed
    ) {
        int M = static_cast<int>(new_tokens.size());
        ensure_scratch(M);

        int q_dim  = cfg.num_attention_heads * cfg.head_dim;
        int kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
        int max_blks_seq = (cfg.max_seq_len + cfg.kv_block_size - 1) / cfg.kv_block_size + 4;

        // Ensure enough physical KV blocks exist for [0 .. start_pos + M - 1]
        int total_len = start_pos + M;
        int needed_blks = (total_len + cfg.kv_block_size - 1) / cfg.kv_block_size;
        while (static_cast<int>(active_blocks.size()) < needed_blks) {
            active_blocks.push_back(alloc_kv_block());
        }

        std::vector<int> slots(M);
        for (int t = 0; t < M; ++t) {
            int pos = start_pos + t;
            int lb = pos / cfg.kv_block_size;
            int bo = pos % cfg.kv_block_size;
            slots[t] = active_blocks[lb] * cfg.kv_block_size + bo;
        }

        CUDA_CHECK(cudaMemcpy(d_tokens, new_tokens.data(), M * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_slots, slots.data(), M * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bt, active_blocks.data(), active_blocks.size() * sizeof(int), cudaMemcpyHostToDevice));

        // 1. Embedding lookup
        if (w_embed.type == EngineQuantType::Q8_0) {
            launch_embedding_q8(d_tokens, w_embed.q8, d_hidden, M);
        } else {
            launch_embedding_q4(d_tokens, w_embed.q4, d_hidden, M);
        }

        // 2. Transformer Layers
        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            const LayerWeights& lw_l = layers[l];

            // Pre-Attention RMSNorm -> Q8 activations
            act_q8.rows = M;
            act_q8.cols = cfg.hidden_size;
            launch_rmsnorm_quant_q8(d_hidden, act_q8, lw_l.d_attn_norm, cfg.rms_norm_eps, M, cfg.hidden_size);

            // Q, K, V projections
            run_linear(act_q8, lw_l.w_q, d_q, M, q_dim, cfg.hidden_size);
            run_linear(act_q8, lw_l.w_k, d_k, M, kv_dim, cfg.hidden_size);
            run_linear(act_q8, lw_l.w_v, d_v, M, kv_dim, cfg.hidden_size);

            if (cfg.has_qkv_bias) {
                launch_add_bias_f32(d_q, lw_l.d_b_q, M, q_dim);
                launch_add_bias_f32(d_k, lw_l.d_b_k, M, kv_dim);
                launch_add_bias_f32(d_v, lw_l.d_b_v, M, kv_dim);
            }

            // RoPE (interleaved or HF half-split)
            launch_rope_prefill_f32(
                d_q, d_k, d_inv_freq, nullptr, M,
                cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim,
                start_pos, cfg.rope_interleaved
            );

            // Append K/V to layer's PagedKVCache (FP16 or INT8 quantized)
            launch_kv_cache_append_f32(kv_caches[l], d_k, d_v, d_slots, M);

            // Attention: FlashAttention when cold prefill (start_pos == 0 && M > 1),
            // FlashDecoding when decoding or continuing from RadixCache prefix!
            if (start_pos == 0 && M > 1) {
                launch_flash_attention_f32(
                    d_q, d_k, d_v, d_attn_o, M,
                    cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim,
                    attn_scale, true
                );
            } else {
                for (int t = 0; t < M; ++t) {
                    int cur_len = start_pos + t + 1;
                    CUDA_CHECK(cudaMemcpy(d_seq_len, &cur_len, sizeof(int), cudaMemcpyHostToDevice));
                    launch_flash_decoding(
                        d_q + static_cast<size_t>(t) * q_dim,
                        kv_caches[l], d_bt, d_seq_len,
                        d_partial_o, d_partial_lse,
                        d_attn_o + static_cast<size_t>(t) * q_dim,
                        1, cfg.num_attention_heads, max_blks_seq, FLASH_SPLITS, attn_scale
                    );
                }
            }

            // O projection
            act_q8.rows = M;
            act_q8.cols = q_dim;
            launch_quantize_f32_to_q8(d_attn_o, act_q8);
            run_linear(act_q8, lw_l.w_o, d_proj, M, cfg.hidden_size, q_dim);

            // Fused Residual Add + Post-Attn RMSNorm
            launch_fused_add_rmsnorm_f32(
                d_hidden, d_proj, d_norm, lw_l.d_ffn_norm, cfg.rms_norm_eps, M, cfg.hidden_size
            );

            // SwiGLU MLP
            act_q8.rows = M;
            act_q8.cols = cfg.hidden_size;
            launch_quantize_f32_to_q8(d_norm, act_q8);

            if (M <= 8 && cfg.quant_type != EngineQuantType::Q8_0) {
                launch_swiglu_q4_fused(
                    act_q8, lw_l.w_gate.q4, lw_l.w_up.q4, d_ff,
                    M, cfg.intermediate_size, cfg.hidden_size
                );
            } else {
                run_linear(act_q8, lw_l.w_gate, d_gate, M, cfg.intermediate_size, cfg.hidden_size);
                run_linear(act_q8, lw_l.w_up,   d_up,   M, cfg.intermediate_size, cfg.hidden_size);
                launch_swiglu_act_f32(d_gate, d_up, d_ff, M * cfg.intermediate_size);
            }

            ff_q8.rows = M;
            ff_q8.cols = cfg.intermediate_size;
            launch_quantize_f32_to_q8(d_ff, ff_q8);
            run_linear(ff_q8, lw_l.w_down, d_proj, M, cfg.hidden_size, cfg.intermediate_size);

            // Residual Add
            launch_residual_add_f32(d_hidden, d_proj, d_hidden, M * cfg.hidden_size);
        }

        // 3. Final RMSNorm + LM Head on last token
        act_q8.rows = 1;
        act_q8.cols = cfg.hidden_size;
        const float* last_hidden = d_hidden + static_cast<size_t>(M - 1) * cfg.hidden_size;
        launch_rmsnorm_quant_q8(last_hidden, act_q8, d_final_norm, cfg.rms_norm_eps, 1, cfg.hidden_size);

        const QuantWeight& head_w = has_lm_head ? w_lm_head : w_embed;
        run_linear(act_q8, head_w, d_logits, 1, cfg.vocab_size, cfg.hidden_size);

        // 4. Sample next token
        if (temperature <= 1e-6f || top_k == 1) {
            launch_sample_greedy(d_logits, d_out_tok, 1, cfg.vocab_size);
        } else {
            launch_sample_top_kp(d_logits, d_out_tok, 1, cfg.vocab_size, temperature, top_k, top_p, seed);
        }

        int next_tok = 0;
        CUDA_CHECK(cudaMemcpy(&next_tok, d_out_tok, sizeof(int), cudaMemcpyDeviceToHost));
        return next_tok;
    }
};

LwEngine::LwEngine(const ModelConfig& cfg) : impl_(new Impl(cfg)) {}
LwEngine::~LwEngine() { delete impl_; }

const ModelConfig& LwEngine::config() const { return impl_->cfg; }

void LwEngine::set_tokenizer(const TokenizerSpec& spec) {
    impl_->tokenizer_obj = BpeTokenizer(spec);
}

const BpeTokenizer& LwEngine::tokenizer() const {
    return impl_->tokenizer_obj;
}

bool LwEngine::has_tokenizer() const {
    return !impl_->tokenizer_obj.empty();
}

void LwEngine::set_embed_tokens(const float* data, int vocab_size, int hidden_size) {
    impl_->w_embed.free_dev();
    impl_->w_embed = upload_quant_weight(data, vocab_size, hidden_size, impl_->cfg.quant_type);
    impl_->has_embed = true;
}

void LwEngine::set_final_norm(const float* data, int hidden_size) {
    if (impl_->d_final_norm) cudaFree(impl_->d_final_norm);
    impl_->d_final_norm = upload_f32_vec(data, hidden_size);
}

void LwEngine::set_lm_head(const float* data, int vocab_size, int hidden_size) {
    if (impl_->has_lm_head) impl_->w_lm_head.free_dev();
    impl_->w_lm_head = upload_quant_weight(data, vocab_size, hidden_size, impl_->cfg.quant_type);
    impl_->has_lm_head = true;
}

void LwEngine::set_layer_weights(
    int layer_idx,
    const float* attn_norm,
    const float* ffn_norm,
    const float* w_q,
    const float* w_k,
    const float* w_v,
    const float* w_o,
    const float* w_gate,
    const float* w_up,
    const float* w_down,
    const float* b_q,
    const float* b_k,
    const float* b_v
) {
    if (layer_idx < 0 || layer_idx >= impl_->cfg.num_hidden_layers) {
        throw std::out_of_range("layer_idx out of range");
    }
    const ModelConfig& c = impl_->cfg;
    int q_dim  = c.num_attention_heads * c.head_dim;
    int kv_dim = c.num_key_value_heads * c.head_dim;

    LayerWeights& dst = impl_->layers[layer_idx];
    dst.free_dev();

    dst.d_attn_norm = upload_f32_vec(attn_norm, c.hidden_size);
    dst.d_ffn_norm  = upload_f32_vec(ffn_norm,  c.hidden_size);
    dst.w_q    = upload_quant_weight(w_q,    q_dim,               c.hidden_size,       c.quant_type);
    dst.w_k    = upload_quant_weight(w_k,    kv_dim,              c.hidden_size,       c.quant_type);
    dst.w_v    = upload_quant_weight(w_v,    kv_dim,              c.hidden_size,       c.quant_type);
    dst.w_o    = upload_quant_weight(w_o,    c.hidden_size,       q_dim,               c.quant_type);
    dst.w_gate = upload_quant_weight(w_gate, c.intermediate_size, c.hidden_size,       c.quant_type);
    dst.w_up   = upload_quant_weight(w_up,   c.intermediate_size, c.hidden_size,       c.quant_type);
    dst.w_down = upload_quant_weight(w_down, c.hidden_size,       c.intermediate_size, c.quant_type);

    if (b_q) dst.d_b_q = upload_f32_vec(b_q, q_dim);
    if (b_k) dst.d_b_k = upload_f32_vec(b_k, kv_dim);
    if (b_v) dst.d_b_v = upload_f32_vec(b_v, kv_dim);
}

void LwEngine::reset_kv() {
    impl_->reset_active_sequence();
}

int LwEngine::prefill(
    const std::vector<int>& tokens,
    float temperature,
    int top_k,
    float top_p,
    uint64_t seed
) {
    if (tokens.empty()) {
        throw std::invalid_argument("prefill requires at least 1 token");
    }
    impl_->reset_active_sequence();

    // Check RadixCache prefix hit (leave at least 1 token to compute final logits)
    int bs = impl_->cfg.kv_block_size;
    int max_cache_match = (static_cast<int>(tokens.size()) > 1)
        ? ((static_cast<int>(tokens.size()) - 1) / bs) * bs
        : 0;
    int prefix_len = 0;
    if (max_cache_match >= bs) {
        std::vector<int> prefix_view(tokens.begin(), tokens.begin() + max_cache_match);
        auto match = impl_->radix.match_prefix(prefix_view);
        if (match.matched_tokens > 0) {
            prefix_len = match.matched_tokens;
            impl_->active_blocks = match.block_ids;
            impl_->active_radix_node = match.node_id;
            impl_->radix.lock_ref(match.node_id);
        }
    }

    std::vector<int> uncached(tokens.begin() + prefix_len, tokens.end());
    int next_tok = impl_->forward_step(uncached, prefix_len, temperature, top_k, top_p, seed);
    impl_->active_tokens = tokens;

    // Register full aligned blocks into RadixCache
    int full_blks = static_cast<int>(tokens.size()) / bs;
    if (full_blks > 0) {
        std::vector<int> aligned_toks(tokens.begin(), tokens.begin() + full_blks * bs);
        std::vector<int> aligned_blks(impl_->active_blocks.begin(), impl_->active_blocks.begin() + full_blks);
        if (impl_->active_radix_node > 0) {
            impl_->radix.unlock_ref(impl_->active_radix_node);
        }
        std::vector<int> dup_blks;
        impl_->active_radix_node = impl_->radix.insert_prefix(aligned_toks, aligned_blks, &dup_blks);
        impl_->radix.lock_ref(impl_->active_radix_node);
        for (int b : dup_blks) {
            impl_->free_blocks.push_back(b);
        }
    }

    return next_tok;
}

int LwEngine::decode_step(
    int token_id,
    float temperature,
    int top_k,
    float top_p,
    uint64_t seed
) {
    int pos = static_cast<int>(impl_->active_tokens.size());
    if (pos >= impl_->cfg.max_seq_len) {
        throw std::runtime_error("Reached max_seq_len during decode");
    }
    int next_tok = impl_->forward_step({token_id}, pos, temperature, top_k, top_p, seed);
    impl_->active_tokens.push_back(token_id);

    int bs = impl_->cfg.kv_block_size;
    if (static_cast<int>(impl_->active_tokens.size()) % bs == 0) {
        int full_blks = static_cast<int>(impl_->active_tokens.size()) / bs;
        std::vector<int> aligned_blks(impl_->active_blocks.begin(), impl_->active_blocks.begin() + full_blks);
        if (impl_->active_radix_node > 0) impl_->radix.unlock_ref(impl_->active_radix_node);
        std::vector<int> dup_blks;
        impl_->active_radix_node = impl_->radix.insert_prefix(impl_->active_tokens, aligned_blks, &dup_blks);
        impl_->radix.lock_ref(impl_->active_radix_node);
        for (int b : dup_blks) impl_->free_blocks.push_back(b);
    }

    return next_tok;
}

std::vector<int> LwEngine::generate(
    const std::vector<int>& prompt_tokens,
    int max_new_tokens,
    float temperature,
    int top_k,
    float top_p,
    int eos_token_id,
    uint64_t seed,
    const std::function<bool(int)>& on_token,
    GenerationStats* out_stats
) {
    if (eos_token_id < 0) eos_token_id = impl_->cfg.eos_token_id;
    std::vector<int> output;
    if (max_new_tokens <= 0 || prompt_tokens.empty()) return output;

    int pre_hit = 0;
    {
        int bs = impl_->cfg.kv_block_size;
        int max_m = (static_cast<int>(prompt_tokens.size()) > 1)
            ? ((static_cast<int>(prompt_tokens.size()) - 1) / bs) * bs
            : 0;
        if (max_m >= bs) {
            std::vector<int> pv(prompt_tokens.begin(), prompt_tokens.begin() + max_m);
            pre_hit = impl_->radix.match_prefix(pv).matched_tokens;
        }
    }

    double t0 = monotonic_ms();
    int tok = prefill(prompt_tokens, temperature, top_k, top_p, seed);
    double t1 = monotonic_ms();

    double decode_start = monotonic_ms();
    for (int step = 0; step < max_new_tokens; ++step) {
        if (tok == eos_token_id) break;
        output.push_back(tok);
        if (on_token && !on_token(tok)) break;
        if (step + 1 >= max_new_tokens) break;
        if (static_cast<int>(impl_->active_tokens.size()) >= impl_->cfg.max_seq_len) break;
        tok = decode_step(tok, temperature, top_k, top_p, seed + static_cast<uint64_t>(step + 1));
    }
    double t2 = monotonic_ms();

    if (out_stats) {
        out_stats->prompt_tokens    = static_cast<int>(prompt_tokens.size());
        out_stats->radix_hit_tokens = pre_hit;
        out_stats->generated_tokens = static_cast<int>(output.size());
        out_stats->prefill_ms       = t1 - t0;
        out_stats->decode_ms        = t2 - decode_start;
        double dec_s = out_stats->decode_ms / 1000.0;
        out_stats->tokens_per_sec   = (dec_s > 0.0 && out_stats->generated_tokens > 1)
            ? static_cast<double>(out_stats->generated_tokens - 1) / dec_s
            : 0.0;
    }

    return output;
}

VramStats LwEngine::vram_stats() const {
    VramStats vs;
    size_t w_bytes = impl_->w_embed.gpu_bytes();
    if (impl_->has_lm_head) w_bytes += impl_->w_lm_head.gpu_bytes();
    w_bytes += static_cast<size_t>(impl_->cfg.hidden_size) * sizeof(float);
    for (const auto& l : impl_->layers) {
        w_bytes += l.w_q.gpu_bytes() + l.w_k.gpu_bytes() + l.w_v.gpu_bytes() + l.w_o.gpu_bytes();
        w_bytes += l.w_gate.gpu_bytes() + l.w_up.gpu_bytes() + l.w_down.gpu_bytes();
        w_bytes += static_cast<size_t>(impl_->cfg.hidden_size) * 2 * sizeof(float);
    }

    size_t kv_bytes = 0;
    for (const auto& kv : impl_->kv_caches) {
        size_t pool_e = static_cast<size_t>(kv.num_blocks) * kv.num_kv_heads * kv.block_size * kv.head_dim;
        if (kv.use_int8) {
            size_t sc_e = static_cast<size_t>(kv.num_blocks) * kv.num_kv_heads * kv.block_size;
            kv_bytes += pool_e * 2 + sc_e * 2 * sizeof(half);
        } else {
            kv_bytes += pool_e * 2 * sizeof(half);
        }
    }

    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);

    constexpr double MB = 1024.0 * 1024.0;
    vs.weights_mb  = static_cast<double>(w_bytes) / MB;
    vs.kv_cache_mb = static_cast<double>(kv_bytes) / MB;
    vs.scratch_mb  = static_cast<double>(impl_->scratch_bytes) / MB;
    vs.free_mb     = static_cast<double>(free_b) / MB;
    vs.total_mb    = static_cast<double>(total_b) / MB;
    return vs;
}

// ---------------------------------------------------------------------------
// POSIX .lwq Binary Model Serialization & Zero-Copy mmap Deserialization
// ---------------------------------------------------------------------------
void LwEngine::save_lwq(const std::string& path) const {
    struct PendingTensor {
        std::string name;
        LwqBlobKind kind;
        int rows, cols;
        std::vector<uint8_t> data;
        std::vector<uint8_t> scales;
        std::vector<uint8_t> mins_or_sums;
    };

    std::vector<PendingTensor> blobs;
    auto push_f32 = [&](const std::string& name, const float* d_ptr, int len) {
        if (!d_ptr) return;
        PendingTensor pt;
        pt.name = name;
        pt.kind = LwqBlobKind::F32;
        pt.rows = 1;
        pt.cols = len;
        pt.data.resize(static_cast<size_t>(len) * sizeof(float));
        CUDA_CHECK(cudaMemcpy(pt.data.data(), d_ptr, pt.data.size(), cudaMemcpyDeviceToHost));
        blobs.push_back(std::move(pt));
    };

    auto push_qw = [&](const std::string& name, const QuantWeight& qw) {
        PendingTensor pt;
        pt.name = name;
        if (qw.type == EngineQuantType::Q8_0) {
            pt.kind = LwqBlobKind::Q8_0;
            pt.rows = qw.q8.rows;
            pt.cols = qw.q8.cols;
            pt.data.resize(static_cast<size_t>(pt.rows) * pt.cols);
            pt.scales.resize(static_cast<size_t>(pt.rows) * (pt.cols / QK8) * sizeof(half));
            CUDA_CHECK(cudaMemcpy(pt.data.data(), qw.q8.data, pt.data.size(), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(pt.scales.data(), qw.q8.scales, pt.scales.size(), cudaMemcpyDeviceToHost));
        } else {
            pt.kind = qw.q4.is_asym ? LwqBlobKind::Q4_1 : LwqBlobKind::Q4_0;
            pt.rows = qw.q4.rows;
            pt.cols = qw.q4.cols;
            pt.data.resize(static_cast<size_t>(pt.rows) * (pt.cols / 2));
            pt.scales.resize(static_cast<size_t>(pt.rows) * (pt.cols / QK4) * sizeof(half));
            CUDA_CHECK(cudaMemcpy(pt.data.data(), qw.q4.data, pt.data.size(), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(pt.scales.data(), qw.q4.scales, pt.scales.size(), cudaMemcpyDeviceToHost));
            if (qw.q4.is_asym && qw.q4.mins) {
                pt.mins_or_sums.resize(pt.scales.size());
                CUDA_CHECK(cudaMemcpy(pt.mins_or_sums.data(), qw.q4.mins, pt.mins_or_sums.size(), cudaMemcpyDeviceToHost));
            }
        }
        blobs.push_back(std::move(pt));
    };

    push_qw("embed_tokens", impl_->w_embed);
    push_f32("final_norm", impl_->d_final_norm, impl_->cfg.hidden_size);
    if (impl_->has_lm_head) push_qw("lm_head", impl_->w_lm_head);

    for (int l = 0; l < impl_->cfg.num_hidden_layers; ++l) {
        std::string p = "layers." + std::to_string(l) + ".";
        const LayerWeights& lw_l = impl_->layers[l];
        push_f32(p + "attn_norm", lw_l.d_attn_norm, impl_->cfg.hidden_size);
        push_f32(p + "ffn_norm",  lw_l.d_ffn_norm,  impl_->cfg.hidden_size);
        push_qw(p + "w_q", lw_l.w_q);
        push_qw(p + "w_k", lw_l.w_k);
        push_qw(p + "w_v", lw_l.w_v);
        push_qw(p + "w_o", lw_l.w_o);
        push_qw(p + "w_gate", lw_l.w_gate);
        push_qw(p + "w_up",   lw_l.w_up);
        push_qw(p + "w_down", lw_l.w_down);
        if (lw_l.d_b_q) push_f32(p + "b_q", lw_l.d_b_q, impl_->cfg.num_attention_heads * impl_->cfg.head_dim);
        if (lw_l.d_b_k) push_f32(p + "b_k", lw_l.d_b_k, impl_->cfg.num_key_value_heads * impl_->cfg.head_dim);
        if (lw_l.d_b_v) push_f32(p + "b_v", lw_l.d_b_v, impl_->cfg.num_key_value_heads * impl_->cfg.head_dim);
    }

    if (!impl_->tokenizer_obj.empty()) {
        const TokenizerSpec& ts = impl_->tokenizer_obj.spec();
        PendingTensor pt;
        pt.name = "__tokenizer__";
        pt.kind = LwqBlobKind::TOKENIZER;
        pt.rows = static_cast<int>(ts.id_to_token.size());
        pt.cols = static_cast<int>(ts.merges.size());

        LwqTokBlobHeader th {};
        th.kind             = static_cast<uint32_t>(ts.kind);
        th.chat_style       = static_cast<uint32_t>(ts.chat_style);
        th.vocab_size       = static_cast<int32_t>(ts.id_to_token.size());
        th.bos_id           = ts.bos_id;
        th.eos_id           = ts.eos_id;
        th.eot_id           = ts.eot_id;
        th.add_bos          = ts.add_bos ? 1 : 0;
        th.add_prefix_space = ts.add_prefix_space ? 1 : 0;
        th.num_merges       = static_cast<uint32_t>(ts.merges.size());

        size_t est_bytes = sizeof(LwqTokBlobHeader) + ts.merges.size() * sizeof(MergeRule);
        for (const auto& tok : ts.id_to_token) est_bytes += 3 + tok.size();
        pt.data.reserve(est_bytes);

        auto append_bytes = [&](const void* src, size_t n) {
            const uint8_t* p = static_cast<const uint8_t*>(src);
            pt.data.insert(pt.data.end(), p, p + n);
        };
        append_bytes(&th, sizeof(th));
        for (size_t i = 0; i < ts.id_to_token.size(); ++i) {
            const std::string& tok = ts.id_to_token[i];
            uint16_t len = static_cast<uint16_t>(std::min<size_t>(tok.size(), 65535));
            uint8_t sp   = (i < ts.is_special.size()) ? ts.is_special[i] : 0;
            append_bytes(&len, sizeof(len));
            append_bytes(&sp, sizeof(sp));
            if (len > 0) append_bytes(tok.data(), len);
        }
        if (!ts.merges.empty()) {
            append_bytes(ts.merges.data(), ts.merges.size() * sizeof(MergeRule));
        }
        blobs.push_back(std::move(pt));
    }

    int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
        throw std::system_error(errno, std::generic_category(), "POSIX open failed: " + path);
    }

    try {
        LwqFileHeader hdr {};
        hdr.magic       = LWQ_MAGIC;
        hdr.version     = LWQ_VERSION;
        hdr.config      = impl_->cfg;
        hdr.num_tensors = static_cast<uint32_t>(blobs.size());

        std::vector<LwqTensorDesc> descs(blobs.size());
        uint64_t cur_off = sizeof(LwqFileHeader) + blobs.size() * sizeof(LwqTensorDesc);
        cur_off = (cur_off + 63ULL) & ~63ULL;

        for (size_t i = 0; i < blobs.size(); ++i) {
            LwqTensorDesc& d = descs[i];
            std::memset(&d, 0, sizeof(d));
            std::snprintf(d.name, sizeof(d.name), "%s", blobs[i].name.c_str());
            d.kind = static_cast<uint32_t>(blobs[i].kind);
            d.rows = blobs[i].rows;
            d.cols = blobs[i].cols;

            d.data_offset = cur_off;
            d.data_bytes  = blobs[i].data.size();
            cur_off = (cur_off + d.data_bytes + 63ULL) & ~63ULL;

            if (!blobs[i].scales.empty()) {
                d.scale_offset = cur_off;
                d.scale_bytes  = blobs[i].scales.size();
                cur_off = (cur_off + d.scale_bytes + 63ULL) & ~63ULL;
            }
            if (!blobs[i].mins_or_sums.empty()) {
                d.min_or_sum_offset = cur_off;
                d.min_or_sum_bytes  = blobs[i].mins_or_sums.size();
                cur_off = (cur_off + d.min_or_sum_bytes + 63ULL) & ~63ULL;
            }
        }

        uint64_t file_pos = 0;
        write_all_posix(fd, &hdr, sizeof(hdr));
        file_pos += sizeof(hdr);
        write_all_posix(fd, descs.data(), descs.size() * sizeof(LwqTensorDesc));
        file_pos += descs.size() * sizeof(LwqTensorDesc);
        pad_to_64(fd, file_pos);

        for (size_t i = 0; i < blobs.size(); ++i) {
            write_all_posix(fd, blobs[i].data.data(), blobs[i].data.size());
            file_pos += blobs[i].data.size();
            pad_to_64(fd, file_pos);

            if (!blobs[i].scales.empty()) {
                write_all_posix(fd, blobs[i].scales.data(), blobs[i].scales.size());
                file_pos += blobs[i].scales.size();
                pad_to_64(fd, file_pos);
            }
            if (!blobs[i].mins_or_sums.empty()) {
                write_all_posix(fd, blobs[i].mins_or_sums.data(), blobs[i].mins_or_sums.size());
                file_pos += blobs[i].mins_or_sums.size();
                pad_to_64(fd, file_pos);
            }
        }
        ::close(fd);
    } catch (...) {
        ::close(fd);
        throw;
    }
}

LwEngine* LwEngine::load_lwq(const std::string& path, int override_max_seq) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        throw std::system_error(errno, std::generic_category(), "POSIX open failed: " + path);
    }

    struct stat st {};
    if (::fstat(fd, &st) != 0) {
        int e = errno;
        ::close(fd);
        throw std::system_error(e, std::generic_category(), "POSIX fstat failed: " + path);
    }
    size_t file_size = static_cast<size_t>(st.st_size);
    if (file_size < sizeof(LwqFileHeader)) {
        ::close(fd);
        throw std::runtime_error("Corrupt .lwq file (too small): " + path);
    }

    void* mapped = ::mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (mapped == MAP_FAILED) {
        throw std::system_error(errno, std::generic_category(), "POSIX mmap failed: " + path);
    }
    ::madvise(mapped, file_size, MADV_SEQUENTIAL);

    LwEngine* engine = nullptr;
    try {
        const uint8_t* base = static_cast<const uint8_t*>(mapped);
        const LwqFileHeader* hdr = reinterpret_cast<const LwqFileHeader*>(base);
        if (hdr->magic != LWQ_MAGIC || (hdr->version != LWQ_VERSION_1 && hdr->version != LWQ_VERSION)) {
            throw std::runtime_error("Invalid .lwq header magic/version");
        }

        ModelConfig cfg = hdr->config;
        if (override_max_seq > 0) cfg.max_seq_len = override_max_seq;
        engine = new LwEngine(cfg);

        const LwqTensorDesc* descs = reinterpret_cast<const LwqTensorDesc*>(base + sizeof(LwqFileHeader));
        std::unordered_map<std::string, const LwqTensorDesc*> table;
        table.reserve(hdr->num_tensors);
        for (uint32_t i = 0; i < hdr->num_tensors; ++i) {
            table[std::string(descs[i].name)] = &descs[i];
        }

        auto load_f32 = [&](const std::string& name) -> float* {
            auto it = table.find(name);
            if (it == table.end()) return nullptr;
            const LwqTensorDesc* d = it->second;
            float* dev = nullptr;
            CUDA_CHECK(cudaMalloc(&dev, d->data_bytes));
            CUDA_CHECK(cudaMemcpy(dev, base + d->data_offset, d->data_bytes, cudaMemcpyHostToDevice));
            return dev;
        };

        auto load_qw = [&](const std::string& name) -> QuantWeight {
            auto it = table.find(name);
            if (it == table.end()) {
                throw std::runtime_error("Missing tensor in .lwq: " + name);
            }
            const LwqTensorDesc* d = it->second;
            QuantWeight qw;
            auto kind = static_cast<LwqBlobKind>(d->kind);
            if (kind == LwqBlobKind::Q8_0) {
                qw.type = EngineQuantType::Q8_0;
                qw.q8 = alloc_q8_device(d->rows, d->cols, false);
                CUDA_CHECK(cudaMemcpy(qw.q8.data, base + d->data_offset, d->data_bytes, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(qw.q8.scales, base + d->scale_offset, d->scale_bytes, cudaMemcpyHostToDevice));
            } else {
                bool asym = (kind == LwqBlobKind::Q4_1);
                qw.type = asym ? EngineQuantType::Q4_1 : EngineQuantType::Q4_0;
                qw.q4 = alloc_q4_device(d->rows, d->cols, asym);
                CUDA_CHECK(cudaMemcpy(qw.q4.data, base + d->data_offset, d->data_bytes, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(qw.q4.scales, base + d->scale_offset, d->scale_bytes, cudaMemcpyHostToDevice));
                if (asym && d->min_or_sum_bytes > 0) {
                    CUDA_CHECK(cudaMemcpy(qw.q4.mins, base + d->min_or_sum_offset, d->min_or_sum_bytes, cudaMemcpyHostToDevice));
                }
            }
            return qw;
        };

        engine->impl_->w_embed = load_qw("embed_tokens");
        engine->impl_->has_embed = true;
        engine->impl_->d_final_norm = load_f32("final_norm");
        if (table.count("lm_head")) {
            engine->impl_->w_lm_head = load_qw("lm_head");
            engine->impl_->has_lm_head = true;
        }

        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            std::string p = "layers." + std::to_string(l) + ".";
            LayerWeights& dst = engine->impl_->layers[l];
            dst.d_attn_norm = load_f32(p + "attn_norm");
            dst.d_ffn_norm  = load_f32(p + "ffn_norm");
            dst.w_q    = load_qw(p + "w_q");
            dst.w_k    = load_qw(p + "w_k");
            dst.w_v    = load_qw(p + "w_v");
            dst.w_o    = load_qw(p + "w_o");
            dst.w_gate = load_qw(p + "w_gate");
            dst.w_up   = load_qw(p + "w_up");
            dst.w_down = load_qw(p + "w_down");
            dst.d_b_q  = load_f32(p + "b_q");
            dst.d_b_k  = load_f32(p + "b_k");
            dst.d_b_v  = load_f32(p + "b_v");
        }

        auto tok_it = table.find("__tokenizer__");
        if (tok_it != table.end()) {
            const LwqTensorDesc* td = tok_it->second;
            const uint8_t* ptr = base + td->data_offset;
            const uint8_t* end = ptr + td->data_bytes;
            if (static_cast<size_t>(end - ptr) >= sizeof(LwqTokBlobHeader)) {
                LwqTokBlobHeader th {};
                std::memcpy(&th, ptr, sizeof(th));
                ptr += sizeof(th);

                TokenizerSpec ts;
                ts.kind             = static_cast<TokenizerKind>(th.kind);
                ts.chat_style       = static_cast<ChatTemplateStyle>(th.chat_style);
                ts.vocab_size       = th.vocab_size;
                ts.bos_id           = th.bos_id;
                ts.eos_id           = th.eos_id;
                ts.eot_id           = th.eot_id;
                ts.add_bos          = (th.add_bos != 0);
                ts.add_prefix_space = (th.add_prefix_space != 0);

                ts.id_to_token.resize(static_cast<size_t>(th.vocab_size));
                ts.is_special.resize(static_cast<size_t>(th.vocab_size), 0);
                for (int32_t i = 0; i < th.vocab_size && ptr + 3 <= end; ++i) {
                    uint16_t len = 0;
                    std::memcpy(&len, ptr, sizeof(len));
                    uint8_t sp = ptr[2];
                    ptr += 3;
                    if (ptr + len <= end) {
                        ts.id_to_token[i].assign(reinterpret_cast<const char*>(ptr), len);
                        ts.is_special[i] = sp;
                        ptr += len;
                    }
                }
                size_t merge_bytes = static_cast<size_t>(th.num_merges) * sizeof(MergeRule);
                if (th.num_merges > 0 && ptr + merge_bytes <= end) {
                    ts.merges.resize(th.num_merges);
                    std::memcpy(ts.merges.data(), ptr, merge_bytes);
                }
                engine->impl_->tokenizer_obj = BpeTokenizer(std::move(ts));
            }
        }
    } catch (...) {
        delete engine;
        ::munmap(mapped, file_size);
        throw;
    }

    ::munmap(mapped, file_size);
    return engine;
}

// ---------------------------------------------------------------------------
// Standalone Host Quantizers & GPU Kernel Dispatchers (for pybind11)
// ---------------------------------------------------------------------------
void quantize_q4_host(
    const float* src,
    int rows,
    int cols,
    bool asym,
    std::vector<uint8_t>& out_qdata,
    std::vector<uint16_t>& out_scales_f16,
    std::vector<uint16_t>& out_mins_f16
) {
    std::vector<half> s, m;
    quantize_f32_to_q4_host(src, rows, cols, asym, out_qdata, s, m);
    out_scales_f16.resize(s.size());
    std::memcpy(out_scales_f16.data(), s.data(), s.size() * sizeof(uint16_t));
    out_mins_f16.resize(m.size());
    if (!m.empty()) {
        std::memcpy(out_mins_f16.data(), m.data(), m.size() * sizeof(uint16_t));
    }
}

void dequantize_q4_host(
    const uint8_t* qdata,
    const uint16_t* scales_f16,
    const uint16_t* mins_f16,
    int rows,
    int cols,
    bool asym,
    std::vector<float>& out_f32
) {
    size_t nq = static_cast<size_t>(rows) * (cols / 2);
    size_t ns = static_cast<size_t>(rows) * (cols / QK4);
    std::vector<uint8_t> q(qdata, qdata + nq);
    std::vector<half> s(ns), m;
    for (size_t i = 0; i < ns; ++i) s[i] = __ushort_as_half(scales_f16[i]);
    if (asym && mins_f16) {
        m.resize(ns);
        for (size_t i = 0; i < ns; ++i) m[i] = __ushort_as_half(mins_f16[i]);
    }
    out_f32 = dequantize_q4_to_f32_host(q, s, m, rows, cols, asym);
}

void quantize_q8_host(
    const float* src,
    int rows,
    int cols,
    std::vector<int8_t>& out_qdata,
    std::vector<uint16_t>& out_scales_f16,
    std::vector<int32_t>& out_sums
) {
    std::vector<half> s;
    quantize_f32_to_q8_host(src, rows, cols, out_qdata, s, out_sums);
    out_scales_f16.resize(s.size());
    std::memcpy(out_scales_f16.data(), s.data(), s.size() * sizeof(uint16_t));
}

void gpu_gemm_w4a8(
    const float* A_f32,
    const uint8_t* W_qdata,
    const uint16_t* W_scales_f16,
    const uint16_t* W_mins_f16,
    bool asym,
    float* C_f32,
    int M,
    int N,
    int K
) {
    float* d_A = nullptr;
    float* d_C = nullptr;
    CUDA_CHECK(cudaMalloc(&d_A, static_cast<size_t>(M) * K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_C, static_cast<size_t>(M) * N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_A, A_f32, static_cast<size_t>(M) * K * sizeof(float), cudaMemcpyHostToDevice));

    Q8Tensor A_q8 = alloc_q8_device(M, K, true);
    launch_quantize_f32_to_q8(d_A, A_q8);

    Q4Tensor W = alloc_q4_device(N, K, asym);
    CUDA_CHECK(cudaMemcpy(W.data, W_qdata, static_cast<size_t>(N) * (K / 2), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(W.scales, W_scales_f16, static_cast<size_t>(N) * (K / QK4) * sizeof(half), cudaMemcpyHostToDevice));
    if (asym && W_mins_f16) {
        CUDA_CHECK(cudaMemcpy(W.mins, W_mins_f16, static_cast<size_t>(N) * (K / QK4) * sizeof(half), cudaMemcpyHostToDevice));
    }

    launch_gemm_w4a8_dp4a(A_q8, W, d_C, M, N, K);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(C_f32, d_C, static_cast<size_t>(M) * N * sizeof(float), cudaMemcpyDeviceToHost));

    free_q8_device(A_q8);
    free_q4_device(W);
    cudaFree(d_A);
    cudaFree(d_C);
}

void gpu_gemv_q4(
    const float* x_f32,
    const uint8_t* W_qdata,
    const uint16_t* W_scales_f16,
    const uint16_t* W_mins_f16,
    bool asym,
    float* y_f32,
    int N,
    int K
) {
    float* d_x = nullptr;
    float* d_y = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, static_cast<size_t>(K) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y, static_cast<size_t>(N) * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_x, x_f32, static_cast<size_t>(K) * sizeof(float), cudaMemcpyHostToDevice));

    Q8Tensor x_q8 = alloc_q8_device(1, K, true);
    launch_quantize_f32_to_q8(d_x, x_q8);

    Q4Tensor W = alloc_q4_device(N, K, asym);
    CUDA_CHECK(cudaMemcpy(W.data, W_qdata, static_cast<size_t>(N) * (K / 2), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(W.scales, W_scales_f16, static_cast<size_t>(N) * (K / QK4) * sizeof(half), cudaMemcpyHostToDevice));
    if (asym && W_mins_f16) {
        CUDA_CHECK(cudaMemcpy(W.mins, W_mins_f16, static_cast<size_t>(N) * (K / QK4) * sizeof(half), cudaMemcpyHostToDevice));
    }

    launch_q4_gemv_dp4a(x_q8, W, d_y, N, K);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(y_f32, d_y, static_cast<size_t>(N) * sizeof(float), cudaMemcpyDeviceToHost));

    free_q8_device(x_q8);
    free_q4_device(W);
    cudaFree(d_x);
    cudaFree(d_y);
}

} // namespace lw
