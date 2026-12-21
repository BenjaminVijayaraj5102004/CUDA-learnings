#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace lw {

enum class TokenizerKind : uint32_t {
    NONE          = 0,
    BYTE_LEVEL    = 1, // GPT-2 / Qwen2 / Llama-3 / SmolLM2
    SENTENCEPIECE = 2  // Llama-2 / TinyLlama / Mistral (U+2581 space prefix + <0xXX>)
};

enum class ChatTemplateStyle : uint32_t {
    RAW    = 0,
    CHATML = 1, // <|im_start|>role\ncontent<|im_end|>\n
    LLAMA3 = 2, // <|begin_of_text|><|start_header_id|>role<|end_header_id|>\n\n...<|eot_id|>
    LLAMA2 = 3  // <s>[INST] ... [/INST]
};

struct MergeRule {
    int32_t left   = -1;
    int32_t right  = -1;
    int32_t merged = -1;
};

struct TokenizerSpec {
    TokenizerKind kind = TokenizerKind::NONE;
    ChatTemplateStyle chat_style = ChatTemplateStyle::RAW;
    int32_t vocab_size = 0;
    int32_t bos_id = 1;
    int32_t eos_id = 2;
    int32_t eot_id = -1; // End-of-turn special token (<|im_end|>, <|eot_id|>, </s>)
    bool add_bos = false;
    bool add_prefix_space = true; // Used by SentencePiece BPE
    std::vector<std::string> id_to_token;
    std::vector<uint8_t> is_special;
    std::vector<MergeRule> merges;
};

struct ChatTurn {
    std::string role;
    std::string content;
};

// ---------------------------------------------------------------------------
// Zero-Dependency Pure C++17 BPE Tokenizer (llama.cpp-style runtime)
// Supports ByteLevel BPE (Qwen2/2.5, Llama-3, SmolLM2) and SentencePiece BPE
// (TinyLlama, Llama-2, Mistral) directly from .lwq embedded vocab data.
// ---------------------------------------------------------------------------
class BpeTokenizer {
public:
    BpeTokenizer() = default;
    explicit BpeTokenizer(TokenizerSpec spec);

    bool empty() const { return spec_.kind == TokenizerKind::NONE || spec_.id_to_token.empty(); }
    const TokenizerSpec& spec() const { return spec_; }

    std::vector<int> encode(const std::string& text, bool apply_bos = false) const;
    std::string decode_token(int token_id, bool skip_special = true) const;
    std::string decode(const std::vector<int>& tokens, bool skip_special = true) const;

    bool is_stop_token(int token_id) const;

    std::vector<int> format_chat(
        const std::vector<ChatTurn>& history,
        const std::string& user_message,
        const std::string& system_prompt = ""
    ) const;

private:
    TokenizerSpec spec_;
    std::unordered_map<std::string, int32_t> token_to_id_;
    std::unordered_map<uint64_t, std::pair<int32_t, int32_t>> pair_rank_; // (left<<32|right) -> (rank, merged_id)
    std::vector<std::pair<std::string, int32_t>> special_tokens_desc_;    // Sorted longest-first

    std::string byte_to_gpt2_utf8_[256];
    std::unordered_map<uint32_t, uint8_t> gpt2_cp_to_byte_;
    int32_t byte_fallback_ids_[256];

    void init_tables();
    std::vector<std::string> pretokenize_byte_level(const std::string& text) const;
    void encode_bpe_chunk_byte_level(const std::string& chunk, std::vector<int>& out) const;
    void encode_bpe_sentencepiece(const std::string& text, std::vector<int>& out) const;
    void apply_bpe_merges(std::vector<int>& ids) const;
};

} // namespace lw
