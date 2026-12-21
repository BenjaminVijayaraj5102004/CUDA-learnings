#include "Tokenizer.hpp"

#include <algorithm>
#include <cctype>
#include <climits>
#include <cstdio>

namespace lw {

namespace {

std::string cp_to_utf8(uint32_t cp) {
    std::string s;
    if (cp < 0x80u) {
        s.push_back(static_cast<char>(cp));
    } else if (cp < 0x800u) {
        s.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp < 0x10000u) {
        s.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        s.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        s.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        s.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        s.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
    return s;
}

uint32_t next_utf8_cp(const std::string& s, size_t& i) {
    uint8_t c0 = static_cast<uint8_t>(s[i]);
    if (c0 < 0x80u) {
        ++i;
        return c0;
    }
    if ((c0 & 0xE0u) == 0xC0u && i + 1 < s.size()) {
        uint32_t cp = ((c0 & 0x1Fu) << 6) | (static_cast<uint8_t>(s[i + 1]) & 0x3Fu);
        i += 2;
        return cp;
    }
    if ((c0 & 0xF0u) == 0xE0u && i + 2 < s.size()) {
        uint32_t cp = ((c0 & 0x0Fu) << 12) |
                      ((static_cast<uint8_t>(s[i + 1]) & 0x3Fu) << 6) |
                      (static_cast<uint8_t>(s[i + 2]) & 0x3Fu);
        i += 3;
        return cp;
    }
    if ((c0 & 0xF8u) == 0xF0u && i + 3 < s.size()) {
        uint32_t cp = ((c0 & 0x07u) << 18) |
                      ((static_cast<uint8_t>(s[i + 1]) & 0x3Fu) << 12) |
                      ((static_cast<uint8_t>(s[i + 2]) & 0x3Fu) << 6) |
                      (static_cast<uint8_t>(s[i + 3]) & 0x3Fu);
        i += 4;
        return cp;
    }
    ++i;
    return c0;
}

uint64_t pack_pair(int32_t a, int32_t b) {
    return (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) |
           static_cast<uint64_t>(static_cast<uint32_t>(b));
}

bool is_ascii_letter(unsigned char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= 0x80u);
}

bool is_ascii_digit(unsigned char c) {
    return (c >= '0' && c <= '9');
}

bool is_ascii_space(unsigned char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
}

} // namespace

BpeTokenizer::BpeTokenizer(TokenizerSpec spec) : spec_(std::move(spec)) {
    init_tables();
}

void BpeTokenizer::init_tables() {
    token_to_id_.clear();
    pair_rank_.clear();
    special_tokens_desc_.clear();
    gpt2_cp_to_byte_.clear();
    for (int i = 0; i < 256; ++i) byte_fallback_ids_[i] = -1;

    // GPT-2 bytes_to_unicode bijection
    bool direct[256] = {};
    for (int b = 33;  b <= 126; ++b) direct[b] = true;
    for (int b = 161; b <= 172; ++b) direct[b] = true;
    for (int b = 174; b <= 255; ++b) direct[b] = true;

    int next_cp = 256;
    for (int b = 0; b < 256; ++b) {
        uint32_t cp = direct[b] ? static_cast<uint32_t>(b) : static_cast<uint32_t>(next_cp++);
        byte_to_gpt2_utf8_[b] = cp_to_utf8(cp);
        gpt2_cp_to_byte_[cp] = static_cast<uint8_t>(b);
    }

    int32_t n = static_cast<int32_t>(spec_.id_to_token.size());
    token_to_id_.reserve(static_cast<size_t>(n) * 2 + 1);
    for (int32_t id = 0; id < n; ++id) {
        const std::string& tok = spec_.id_to_token[id];
        if (!tok.empty() && token_to_id_.find(tok) == token_to_id_.end()) {
            token_to_id_[tok] = id;
        }
        if (id < static_cast<int32_t>(spec_.is_special.size()) && spec_.is_special[id] && !tok.empty()) {
            special_tokens_desc_.emplace_back(tok, id);
        }
    }

    std::sort(special_tokens_desc_.begin(), special_tokens_desc_.end(),
              [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

    // Check SentencePiece <0xXX> byte fallback tokens
    for (int b = 0; b < 256; ++b) {
        char buf[8];
        std::snprintf(buf, sizeof(buf), "<0x%02X>", b);
        auto it = token_to_id_.find(buf);
        if (it != token_to_id_.end()) {
            byte_fallback_ids_[b] = it->second;
        }
    }

    pair_rank_.reserve(spec_.merges.size() * 2 + 1);
    for (int32_t rank = 0; rank < static_cast<int32_t>(spec_.merges.size()); ++rank) {
        const auto& m = spec_.merges[rank];
        uint64_t key = pack_pair(m.left, m.right);
        if (pair_rank_.find(key) == pair_rank_.end()) {
            pair_rank_[key] = {rank, m.merged};
        }
    }
}

std::vector<std::string> BpeTokenizer::pretokenize_byte_level(const std::string& text) const {
    std::vector<std::string> chunks;
    size_t i = 0;
    const size_t n = text.size();

    while (i < n) {
        unsigned char c = static_cast<unsigned char>(text[i]);

        // English contractions ('s, 't, 're, 've, 'm, 'll, 'd)
        if (c == '\'' && i + 1 < n) {
            char c1 = static_cast<char>(std::tolower(static_cast<unsigned char>(text[i + 1])));
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                chunks.push_back(text.substr(i, 2));
                i += 2;
                continue;
            }
            if (i + 2 < n) {
                char c2 = static_cast<char>(std::tolower(static_cast<unsigned char>(text[i + 2])));
                if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                    chunks.push_back(text.substr(i, 3));
                    i += 3;
                    continue;
                }
            }
        }

        // Newlines / whitespace runs
        if (c == '\r' || c == '\n') {
            size_t start = i;
            while (i < n && (text[i] == '\r' || text[i] == '\n')) ++i;
            chunks.push_back(text.substr(start, i - start));
            continue;
        }

        if (c == ' ' && i + 1 < n) {
            unsigned char nx = static_cast<unsigned char>(text[i + 1]);
            if (is_ascii_letter(nx)) {
                size_t start = i;
                i += 2;
                while (i < n && is_ascii_letter(static_cast<unsigned char>(text[i]))) ++i;
                chunks.push_back(text.substr(start, i - start));
                continue;
            }
            if (is_ascii_digit(nx)) {
                chunks.push_back(text.substr(i, 2)); // Single leading space + digit (Llama-3/Qwen2 style)
                i += 2;
                continue;
            }
            if (!is_ascii_space(nx)) {
                size_t start = i;
                i += 2;
                while (i < n) {
                    unsigned char cur = static_cast<unsigned char>(text[i]);
                    if (is_ascii_space(cur) || is_ascii_letter(cur) || is_ascii_digit(cur)) break;
                    ++i;
                }
                chunks.push_back(text.substr(start, i - start));
                continue;
            }
        }

        if (is_ascii_space(c)) {
            size_t start = i;
            while (i < n && is_ascii_space(static_cast<unsigned char>(text[i])) &&
                   text[i] != '\n' && text[i] != '\r') {
                // Keep trailing space attached to next non-space token when possible
                if (i + 1 < n && !is_ascii_space(static_cast<unsigned char>(text[i + 1])) && i > start) {
                    break;
                }
                ++i;
            }
            chunks.push_back(text.substr(start, i - start));
            continue;
        }

        if (is_ascii_letter(c)) {
            size_t start = i;
            while (i < n && is_ascii_letter(static_cast<unsigned char>(text[i]))) ++i;
            chunks.push_back(text.substr(start, i - start));
            continue;
        }

        if (is_ascii_digit(c)) {
            chunks.push_back(text.substr(i, 1));
            ++i;
            continue;
        }

        size_t start = i;
        while (i < n) {
            unsigned char cur = static_cast<unsigned char>(text[i]);
            if (is_ascii_space(cur) || is_ascii_letter(cur) || is_ascii_digit(cur) || cur == '\'') break;
            ++i;
        }
        chunks.push_back(text.substr(start, i - start));
    }

    return chunks;
}

void BpeTokenizer::apply_bpe_merges(std::vector<int>& ids) const {
    if (ids.size() < 2) return;
    while (ids.size() >= 2) {
        int best_rank = INT_MAX;
        size_t best_pos = 0;
        int32_t best_merged = -1;

        for (size_t i = 0; i + 1 < ids.size(); ++i) {
            auto it = pair_rank_.find(pack_pair(ids[i], ids[i + 1]));
            if (it != pair_rank_.end() && it->second.first < best_rank) {
                best_rank   = it->second.first;
                best_merged = it->second.second;
                best_pos    = i;
            }
        }

        if (best_merged < 0) break;
        ids[best_pos] = best_merged;
        ids.erase(ids.begin() + static_cast<std::ptrdiff_t>(best_pos + 1));
    }
}

void BpeTokenizer::encode_bpe_chunk_byte_level(const std::string& chunk, std::vector<int>& out) const {
    std::vector<int> ids;
    ids.reserve(chunk.size());
    for (unsigned char b : chunk) {
        auto it = token_to_id_.find(byte_to_gpt2_utf8_[b]);
        if (it != token_to_id_.end()) {
            ids.push_back(it->second);
        }
    }
    apply_bpe_merges(ids);
    out.insert(out.end(), ids.begin(), ids.end());
}

void BpeTokenizer::encode_bpe_sentencepiece(const std::string& text, std::vector<int>& out) const {
    if (text.empty()) return;
    const std::string sp_space = "\xE2\x96\x81"; // U+2581

    std::string norm;
    norm.reserve(text.size() + 8);
    if (spec_.add_prefix_space && text[0] != ' ') {
        norm += sp_space;
    }
    for (char ch : text) {
        if (ch == ' ') norm += sp_space;
        else norm.push_back(ch);
    }

    std::vector<int> ids;
    size_t i = 0;
    while (i < norm.size()) {
        size_t start = i;
        next_utf8_cp(norm, i);
        std::string sym = norm.substr(start, i - start);
        auto it = token_to_id_.find(sym);
        if (it != token_to_id_.end()) {
            ids.push_back(it->second);
        } else {
            for (size_t k = start; k < i; ++k) {
                uint8_t b = static_cast<uint8_t>(norm[k]);
                if (byte_fallback_ids_[b] >= 0) {
                    ids.push_back(byte_fallback_ids_[b]);
                }
            }
        }
    }
    apply_bpe_merges(ids);
    out.insert(out.end(), ids.begin(), ids.end());
}

std::vector<int> BpeTokenizer::encode(const std::string& text, bool apply_bos) const {
    std::vector<int> out;
    if (apply_bos && spec_.bos_id >= 0) {
        out.push_back(spec_.bos_id);
    }
    if (empty() || text.empty()) return out;

    size_t pos = 0;
    while (pos < text.size()) {
        // Find earliest special token match
        size_t next_sp_pos = std::string::npos;
        size_t next_sp_len = 0;
        int32_t next_sp_id = -1;

        for (const auto& sp : special_tokens_desc_) {
            size_t found = text.find(sp.first, pos);
            if (found != std::string::npos) {
                if (found < next_sp_pos || (found == next_sp_pos && sp.first.size() > next_sp_len)) {
                    next_sp_pos = found;
                    next_sp_len = sp.first.size();
                    next_sp_id  = sp.second;
                }
            }
        }

        size_t seg_end = (next_sp_pos == std::string::npos) ? text.size() : next_sp_pos;
        if (seg_end > pos) {
            std::string seg = text.substr(pos, seg_end - pos);
            if (spec_.kind == TokenizerKind::BYTE_LEVEL) {
                for (const std::string& chunk : pretokenize_byte_level(seg)) {
                    encode_bpe_chunk_byte_level(chunk, out);
                }
            } else {
                encode_bpe_sentencepiece(seg, out);
            }
        }

        if (next_sp_id >= 0) {
            out.push_back(next_sp_id);
            pos = next_sp_pos + next_sp_len;
        } else {
            break;
        }
    }

    return out;
}

std::string BpeTokenizer::decode_token(int token_id, bool skip_special) const {
    if (token_id < 0 || token_id >= static_cast<int>(spec_.id_to_token.size())) {
        return "";
    }
    if (skip_special && token_id < static_cast<int>(spec_.is_special.size()) && spec_.is_special[token_id]) {
        return "";
    }

    const std::string& tok = spec_.id_to_token[token_id];
    if (spec_.kind == TokenizerKind::BYTE_LEVEL) {
        std::string raw;
        raw.reserve(tok.size());
        size_t i = 0;
        while (i < tok.size()) {
            uint32_t cp = next_utf8_cp(tok, i);
            auto it = gpt2_cp_to_byte_.find(cp);
            if (it != gpt2_cp_to_byte_.end()) {
                raw.push_back(static_cast<char>(it->second));
            }
        }
        return raw;
    }

    // SentencePiece BPE: <0xXX> byte fallback and U+2581 -> ' '
    if (tok.size() == 6 && tok[0] == '<' && tok[1] == '0' && tok[2] == 'x' && tok[5] == '>') {
        unsigned int val = 0;
        if (std::sscanf(tok.c_str() + 3, "%02X", &val) == 1) {
            return std::string(1, static_cast<char>(val));
        }
    }

    std::string out;
    const std::string sp_space = "\xE2\x96\x81";
    for (size_t i = 0; i < tok.size();) {
        if (i + 3 <= tok.size() && tok.compare(i, 3, sp_space) == 0) {
            out.push_back(' ');
            i += 3;
        } else {
            out.push_back(tok[i++]);
        }
    }
    return out;
}

std::string BpeTokenizer::decode(const std::vector<int>& tokens, bool skip_special) const {
    std::string out;
    for (int id : tokens) {
        out += decode_token(id, skip_special);
    }
    return out;
}

bool BpeTokenizer::is_stop_token(int token_id) const {
    if (token_id == spec_.eos_id) return true;
    if (spec_.eot_id >= 0 && token_id == spec_.eot_id) return true;
    if (token_id >= 0 && token_id < static_cast<int>(spec_.is_special.size()) && spec_.is_special[token_id]) {
        const std::string& t = spec_.id_to_token[token_id];
        if (t == "<|im_end|>" || t == "<|eot_id|>" || t == "<|endoftext|>" || t == "</s>") {
            return true;
        }
    }
    return false;
}

std::vector<int> BpeTokenizer::format_chat(
    const std::vector<ChatTurn>& history,
    const std::string& user_message,
    const std::string& system_prompt
) const {
    if (spec_.chat_style == ChatTemplateStyle::CHATML) {
        std::string text;
        if (!system_prompt.empty()) {
            text += "<|im_start|>system\n" + system_prompt + "<|im_end|>\n";
        }
        for (const auto& turn : history) {
            text += "<|im_start|>" + turn.role + "\n" + turn.content + "<|im_end|>\n";
        }
        text += "<|im_start|>user\n" + user_message + "<|im_end|>\n<|im_start|>assistant\n";
        return encode(text, false);
    }

    if (spec_.chat_style == ChatTemplateStyle::LLAMA3) {
        std::string text = "<|begin_of_text|>";
        if (!system_prompt.empty()) {
            text += "<|start_header_id|>system<|end_header_id|>\n\n" + system_prompt + "<|eot_id|>";
        }
        for (const auto& turn : history) {
            text += "<|start_header_id|>" + turn.role + "<|end_header_id|>\n\n" + turn.content + "<|eot_id|>";
        }
        text += "<|start_header_id|>user<|end_header_id|>\n\n" + user_message + "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n";
        return encode(text, false);
    }

    if (spec_.chat_style == ChatTemplateStyle::LLAMA2) {
        std::string text;
        bool first = true;
        for (size_t i = 0; i < history.size(); i += 2) {
            std::string u = history[i].content;
            if (first && !system_prompt.empty()) {
                u = "<<SYS>>\n" + system_prompt + "\n<</SYS>>\n\n" + u;
            }
            first = false;
            text += "<s>[INST] " + u + " [/INST]";
            if (i + 1 < history.size()) {
                text += " " + history[i + 1].content + " </s>";
            }
        }
        std::string cur = user_message;
        if (first && !system_prompt.empty()) {
            cur = "<<SYS>>\n" + system_prompt + "\n<</SYS>>\n\n" + cur;
        }
        text += "<s>[INST] " + cur + " [/INST]";
        return encode(text, false);
    }

    std::string raw;
    if (!system_prompt.empty()) raw += system_prompt + "\n";
    for (const auto& turn : history) {
        raw += turn.role + ": " + turn.content + "\n";
    }
    raw += user_message;
    return encode(raw, spec_.add_bos);
}

} // namespace lw
