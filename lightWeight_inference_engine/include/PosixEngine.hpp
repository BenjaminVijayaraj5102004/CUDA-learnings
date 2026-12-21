#pragma once

#include "RadixCache.hpp"
#include "Tokenizer.hpp"

#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

namespace lw {

enum class EngineQuantType : int {
    Q8_0 = 2,
    Q4_0 = 3,
    Q4_1 = 4
};

struct ModelConfig {
    int vocab_size          = 32000;
    int hidden_size         = 512;
    int intermediate_size   = 1024;
    int num_hidden_layers   = 4;
    int num_attention_heads = 8;
    int num_key_value_heads = 2;
    int head_dim            = 64;
    int max_seq_len         = 1024;
    float rms_norm_eps      = 1e-5f;
    float rope_theta        = 10000.0f;
    bool tie_word_embeddings = false;
    bool has_qkv_bias       = false;
    bool rope_interleaved   = false; // HuggingFace LLaMA/Qwen2/Mistral default is half-split
    EngineQuantType quant_type = EngineQuantType::Q4_0;
    bool kv_use_int8        = true;
    int kv_block_size       = 16;
    int bos_token_id        = 1;
    int eos_token_id        = 2;
};

struct GenerationStats {
    int prompt_tokens    = 0;
    int radix_hit_tokens = 0;
    int generated_tokens = 0;
    double prefill_ms    = 0.0;
    double decode_ms     = 0.0;
    double tokens_per_sec = 0.0;
};

struct VramStats {
    double weights_mb  = 0.0;
    double kv_cache_mb = 0.0;
    double scratch_mb  = 0.0;
    double free_mb     = 0.0;
    double total_mb    = 0.0;
};

// ---------------------------------------------------------------------------
// Quantized Weight & Layer Structures (implemented via opaque PIMPL in .cu
// so pure POSIX C++17 translation units like pybind11/lw_cli need zero CUDA
// headers to compile!)
// ---------------------------------------------------------------------------
class LwEngine {
public:
    explicit LwEngine(const ModelConfig& cfg);
    ~LwEngine();

    LwEngine(const LwEngine&) = delete;
    LwEngine& operator=(const LwEngine&) = delete;

    const ModelConfig& config() const;

    // Embedded BPE Tokenizer (llama.cpp-style self-contained .lwq)
    void set_tokenizer(const TokenizerSpec& spec);
    const BpeTokenizer& tokenizer() const;
    bool has_tokenizer() const;

    // Host weight uploaders (quantizes weights according to config.quant_type)
    void set_embed_tokens(const float* data, int vocab_size, int hidden_size);
    void set_final_norm(const float* data, int hidden_size);
    void set_lm_head(const float* data, int vocab_size, int hidden_size);

    void set_layer_weights(
        int layer_idx,
        const float* attn_norm,
        const float* ffn_norm,
        const float* w_q,  // [num_q_heads * head_dim, hidden_size]
        const float* w_k,  // [num_kv_heads * head_dim, hidden_size]
        const float* w_v,  // [num_kv_heads * head_dim, hidden_size]
        const float* w_o,  // [hidden_size, num_q_heads * head_dim]
        const float* w_gate, // [intermediate_size, hidden_size]
        const float* w_up,   // [intermediate_size, hidden_size]
        const float* w_down, // [hidden_size, intermediate_size]
        const float* b_q = nullptr,
        const float* b_k = nullptr,
        const float* b_v = nullptr
    );

    // POSIX Binary Serialization (.lwq) using open/write/fstat/mmap
    void save_lwq(const std::string& path) const;
    static LwEngine* load_lwq(const std::string& path, int override_max_seq = -1);

    // Inference API
    void reset_kv();
    int prefill(
        const std::vector<int>& tokens,
        float temperature = 0.8f,
        int top_k = 40,
        float top_p = 0.9f,
        uint64_t seed = 42ULL
    );
    int decode_step(
        int token_id,
        float temperature = 0.8f,
        int top_k = 40,
        float top_p = 0.9f,
        uint64_t seed = 42ULL
    );

    std::vector<int> generate(
        const std::vector<int>& prompt_tokens,
        int max_new_tokens = 128,
        float temperature = 0.8f,
        int top_k = 40,
        float top_p = 0.9f,
        int eos_token_id = -1,
        uint64_t seed = 42ULL,
        const std::function<bool(int)>& on_token = nullptr,
        GenerationStats* out_stats = nullptr
    );

    VramStats vram_stats() const;

private:
    struct Impl;
    Impl* impl_;
};

// Standalone host/CUDA utilities exposed for pybind11 & unit testing
void quantize_q4_host(
    const float* src,
    int rows,
    int cols,
    bool asym,
    std::vector<uint8_t>& out_qdata,
    std::vector<uint16_t>& out_scales_f16,
    std::vector<uint16_t>& out_mins_f16
);

void dequantize_q4_host(
    const uint8_t* qdata,
    const uint16_t* scales_f16,
    const uint16_t* mins_f16,
    int rows,
    int cols,
    bool asym,
    std::vector<float>& out_f32
);

void quantize_q8_host(
    const float* src,
    int rows,
    int cols,
    std::vector<int8_t>& out_qdata,
    std::vector<uint16_t>& out_scales_f16,
    std::vector<int32_t>& out_sums
);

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
);

void gpu_gemv_q4(
    const float* x_f32,
    const uint8_t* W_qdata,
    const uint16_t* W_scales_f16,
    const uint16_t* W_mins_f16,
    bool asym,
    float* y_f32,
    int N,
    int K
);

} // namespace lw
