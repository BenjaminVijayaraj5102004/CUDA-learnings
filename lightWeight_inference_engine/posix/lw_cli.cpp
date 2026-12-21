#include "PosixEngine.hpp"

#include <getopt.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

static void print_usage(const char* prog) {
    std::cout << "Usage: " << prog << " -m <file.lwq> [options]\n"
              << "llama.cpp-style Standalone C++/CUDA CLI (Turing sm_75)\n\n"
              << "Options:\n"
              << "  -m, --model <path>        Path to POSIX mmap .lwq quantized model\n"
              << "  -p, --prompt <text>       Text prompt (requires .lwq with embedded tokenizer)\n"
              << "      --system <text>       Optional system prompt for conversation mode\n"
              << "  -t, --tokens <ids>        Comma/space-separated raw token IDs\n"
              << "  -n, --n-predict, --max-tokens <int>  Max new tokens to generate (default: 128)\n"
              << "  -c, --ctx-size, --ctx <int>          Override max_seq_len context window\n"
              << "  -T, --temp <float>        Sampling temperature (default: 0.7, 0=greedy)\n"
              << "  -k, --top-k <int>         Top-K cutoff (default: 40)\n"
              << "      --top-p <float>       Top-P nucleus cutoff (default: 0.9)\n"
              << "  -s, --seed <uint64>       RNG seed (default: 42)\n"
              << "      --cnv, -i, --interactive  Interactive conversation REPL with /cmd codes\n"
              << "  -b, --bench               Run prefill + decode tok/s benchmark\n"
              << "      --info                Print model config, tokenizer & VRAM stats and exit\n"
              << "  -h, --help                Show this help\n";
}

static void print_repl_help(bool has_tok) {
    std::cout << "Terminal Command Codes:\n"
              << "  /help            Show this command list\n"
              << "  /info            Show model architecture, tokenizer & quantization config\n"
              << "  /vram            Show GPU VRAM usage (weights, KV, scratch, free)\n"
              << "  /bench [n]       Benchmark decode throughput for n tokens (default 32)\n"
              << "  /temp <float>    Set sampling temperature (0 = greedy)\n"
              << "  /topk <int>      Set Top-K sampling cutoff\n"
              << "  /topp <float>    Set Top-P nucleus cutoff\n"
              << "  /max <int>       Set max generated tokens\n"
              << "  /seed <uint64>   Set RNG seed\n"
              << "  /system <text>   Set system prompt ('/system clear' to clear)\n"
              << "  /tokens <ids>    Generate directly from comma/space token IDs\n"
              << "  /reset           Reset conversation history and KV/Radix cache\n"
              << "  /quit, /exit     Exit CLI\n";
    if (has_tok) {
        std::cout << "  <text>           Chat directly in plain text\n";
    } else {
        std::cout << "  <id1,id2,...>    Generate continuation from token IDs\n";
    }
}

static std::vector<int> parse_token_list(const std::string& text) {
    std::vector<int> tokens;
    std::string cleaned = text;
    std::replace(cleaned.begin(), cleaned.end(), ',', ' ');
    std::stringstream ss(cleaned);
    std::string item;
    while (ss >> item) {
        tokens.push_back(std::stoi(item));
    }
    return tokens;
}

static void print_model_info(const lw::LwEngine& engine) {
    const auto& cfg = engine.config();
    const char* qname = (cfg.quant_type == lw::EngineQuantType::Q8_0) ? "Q8_0"
                      : (cfg.quant_type == lw::EngineQuantType::Q4_1) ? "Q4_1" : "Q4_0";
    const char* tname = "none";
    if (engine.has_tokenizer()) {
        tname = (engine.tokenizer().spec().kind == lw::TokenizerKind::BYTE_LEVEL)
            ? "ByteLevel-BPE" : "SentencePiece-BPE";
    }
    std::cout << "[Config] quant=" << qname
              << " layers=" << cfg.num_hidden_layers
              << " hidden=" << cfg.hidden_size
              << " ffn=" << cfg.intermediate_size
              << " heads=" << cfg.num_attention_heads << "/" << cfg.num_key_value_heads
              << " head_dim=" << cfg.head_dim
              << " vocab=" << cfg.vocab_size
              << " ctx=" << cfg.max_seq_len
              << " kv=" << (cfg.kv_use_int8 ? "INT8" : "FP16")
              << " qkv_bias=" << (cfg.has_qkv_bias ? "true" : "false")
              << " tokenizer=" << tname << "\n";
}

static void print_vram(const lw::LwEngine& engine) {
    auto vram = engine.vram_stats();
    std::cout << "[VRAM] weights=" << vram.weights_mb << " MB"
              << " | kv=" << vram.kv_cache_mb << " MB"
              << " | scratch=" << vram.scratch_mb << " MB"
              << " | free=" << vram.free_mb << "/" << vram.total_mb << " MB\n";
}

static void run_bench(lw::LwEngine& engine, int prompt_len, int gen_len) {
    const auto& cfg = engine.config();
    int p_len = std::min(prompt_len, std::max(1, cfg.max_seq_len - gen_len - 1));
    std::vector<int> prompt(p_len);
    for (int i = 0; i < p_len; ++i) {
        prompt[i] = (i * 17 + 1) % cfg.vocab_size;
    }
    engine.reset_kv();
    lw::GenerationStats stats;
    engine.generate(prompt, gen_len, 0.0f, 1, 1.0f, -999999, 42ULL, nullptr, &stats);
    std::cout << "[Bench] prompt=" << stats.prompt_tokens
              << " | prefill=" << stats.prefill_ms << " ms"
              << " | gen=" << stats.generated_tokens
              << " | decode=" << stats.decode_ms << " ms (" << stats.tokens_per_sec << " tok/s)\n";
    engine.reset_kv();
}

static std::string run_text_generation(
    lw::LwEngine& engine,
    const std::vector<int>& prompt_ids,
    int max_tokens,
    float temp,
    int top_k,
    float top_p,
    uint64_t seed
) {
    const auto& tok = engine.tokenizer();
    const auto& cfg = engine.config();
    std::string full_reply;
    lw::GenerationStats stats;

    engine.generate(
        prompt_ids, max_tokens, temp, top_k, top_p, cfg.eos_token_id, seed,
        [&](int token_id) {
            if (tok.is_stop_token(token_id)) return false;
            std::string piece = tok.decode_token(token_id, true);
            if (!piece.empty()) {
                full_reply += piece;
                std::cout << piece << std::flush;
            }
            return true;
        },
        &stats
    );
    std::cout << "\n[Stats] prompt=" << stats.prompt_tokens
              << " (radix_hit=" << stats.radix_hit_tokens << ")"
              << " gen=" << stats.generated_tokens
              << " prefill=" << stats.prefill_ms << " ms"
              << " decode=" << stats.tokens_per_sec << " tok/s\n";
    return full_reply;
}

int main(int argc, char** argv) {
    // Support llama.cpp-style single-dash -cnv by normalizing before getopt_long
    std::vector<std::string> arg_storage(argc);
    std::vector<char*> norm_argv(argc);
    for (int i = 0; i < argc; ++i) {
        arg_storage[i] = argv[i];
        if (arg_storage[i] == "-cnv") arg_storage[i] = "--cnv";
        norm_argv[i] = const_cast<char*>(arg_storage[i].c_str());
    }

    std::string model_path;
    std::string prompt_text;
    std::string system_prompt;
    std::string tokens_csv;
    int max_tokens = 128;
    int override_ctx = -1;
    float temp = 0.7f;
    int top_k = 40;
    float top_p = 0.9f;
    uint64_t seed = 42ULL;
    bool info_only = false;
    bool interactive = false;
    bool bench_mode = false;

    static struct option long_opts[] = {
        {"model",       required_argument, nullptr, 'm'},
        {"prompt",      required_argument, nullptr, 'p'},
        {"system",      required_argument, nullptr,  2 },
        {"tokens",      required_argument, nullptr, 't'},
        {"max-tokens",  required_argument, nullptr, 'n'},
        {"n-predict",   required_argument, nullptr, 'n'},
        {"ctx",         required_argument, nullptr, 'c'},
        {"ctx-size",    required_argument, nullptr, 'c'},
        {"temp",        required_argument, nullptr, 'T'},
        {"top-k",       required_argument, nullptr, 'k'},
        {"top-p",       required_argument, nullptr,  3 },
        {"seed",        required_argument, nullptr, 's'},
        {"interactive", no_argument,       nullptr, 'i'},
        {"cnv",         no_argument,       nullptr, 'i'},
        {"bench",       no_argument,       nullptr, 'b'},
        {"info",        no_argument,       nullptr,  1 },
        {"help",        no_argument,       nullptr, 'h'},
        {nullptr, 0, nullptr, 0}
    };

    int opt = 0;
    while ((opt = getopt_long(argc, norm_argv.data(), "m:p:t:n:c:T:k:s:ibh", long_opts, nullptr)) != -1) {
        switch (opt) {
            case 'm': model_path = optarg; break;
            case 'p': prompt_text = optarg; break;
            case 't': tokens_csv = optarg; break;
            case 'n': max_tokens = std::atoi(optarg); break;
            case 'c': override_ctx = std::atoi(optarg); break;
            case 'T': temp = std::strtof(optarg, nullptr); break;
            case 'k': top_k = std::atoi(optarg); break;
            case 's': seed = std::strtoull(optarg, nullptr, 10); break;
            case 'i': interactive = true; break;
            case 'b': bench_mode = true; break;
            case 1:   info_only = true; break;
            case 2:   system_prompt = optarg; break;
            case 3:   top_p = std::strtof(optarg, nullptr); break;
            case 'h': print_usage(argv[0]); return 0;
            default:  print_usage(argv[0]); return 1;
        }
    }

    if (model_path.empty()) {
        print_usage(argv[0]);
        return 1;
    }

    std::unique_ptr<lw::LwEngine> engine(lw::LwEngine::load_lwq(model_path, override_ctx));
    const auto& cfg = engine->config();

    std::cout << "[lw_cli] Loaded POSIX mmap model: " << model_path << "\n";
    print_model_info(*engine);
    print_vram(*engine);

    if (info_only) return 0;
    if (bench_mode) {
        run_bench(*engine, 32, std::min(max_tokens, 64));
        return 0;
    }

    if (!prompt_text.empty() && !interactive) {
        if (!engine->has_tokenizer()) {
            std::cerr << "[Error] Model has no embedded tokenizer; re-export with python/lw_hf.py --save or pass --tokens.\n";
            return 1;
        }
        std::vector<int> ids = engine->tokenizer().format_chat({}, prompt_text, system_prompt);
        run_text_generation(*engine, ids, max_tokens, temp, top_k, top_p, seed);
        return 0;
    }

    if (!tokens_csv.empty() && !interactive) {
        std::vector<int> prompt = parse_token_list(tokens_csv);
        lw::GenerationStats stats;
        engine->generate(
            prompt, max_tokens, temp, top_k, top_p, cfg.eos_token_id, seed,
            [](int tok) {
                std::cout << tok << " " << std::flush;
                return true;
            },
            &stats
        );
        std::cout << "\n[Stats] prompt=" << stats.prompt_tokens
                  << " (radix_hit=" << stats.radix_hit_tokens << ")"
                  << " gen=" << stats.generated_tokens
                  << " prefill=" << stats.prefill_ms << " ms"
                  << " decode=" << stats.decode_ms << " ms (" << stats.tokens_per_sec << " tok/s)\n";
        return 0;
    }

    // Interactive POSIX Terminal REPL (conversation mode with /cmd codes)
    bool has_tok = engine->has_tokenizer();
    std::cout << "\nInteractive lw_cli ready ("
              << (has_tok ? "text conversation mode" : "raw token-ID mode")
              << "). Type /help for command codes.\n";

    std::vector<lw::ChatTurn> history;
    uint64_t turn = 0;
    std::string line;
    while (true) {
        std::cout << "\n" << (has_tok ? "You > " : "lw> ") << std::flush;
        if (!std::getline(std::cin, line)) break;

        size_t first = line.find_first_not_of(" \t\r\n");
        if (first == std::string::npos) continue;
        line = line.substr(first, line.find_last_not_of(" \t\r\n") - first + 1);

        if (line == "/quit" || line == "/exit") break;
        if (line == "/help") { print_repl_help(has_tok); continue; }
        if (line == "/info") { print_model_info(*engine); continue; }
        if (line == "/vram") { print_vram(*engine); continue; }
        if (line == "/reset") {
            history.clear();
            engine->reset_kv();
            std::cout << "[Engine] History & KV/Radix cache cleared.\n";
            continue;
        }

        if (line[0] == '/') {
            std::stringstream ss(line);
            std::string cmd;
            ss >> cmd;
            if (cmd == "/temp" && (ss >> temp)) {
                std::cout << "[Param] temp=" << temp << "\n";
            } else if (cmd == "/topk" && (ss >> top_k)) {
                std::cout << "[Param] top_k=" << top_k << "\n";
            } else if (cmd == "/topp" && (ss >> top_p)) {
                std::cout << "[Param] top_p=" << top_p << "\n";
            } else if (cmd == "/max" && (ss >> max_tokens)) {
                std::cout << "[Param] max_tokens=" << max_tokens << "\n";
            } else if (cmd == "/seed" && (ss >> seed)) {
                std::cout << "[Param] seed=" << seed << "\n";
            } else if (cmd == "/system") {
                std::string rest;
                std::getline(ss, rest);
                size_t p = rest.find_first_not_of(" \t");
                rest = (p == std::string::npos) ? "" : rest.substr(p);
                system_prompt = (rest == "clear") ? "" : rest;
                history.clear();
                engine->reset_kv();
                std::cout << "[System] " << (system_prompt.empty() ? "cleared" : system_prompt) << "\n";
            } else if (cmd == "/bench") {
                int n_gen = 32;
                if (!(ss >> n_gen)) n_gen = 32;
                run_bench(*engine, 32, n_gen);
            } else if (cmd == "/tokens") {
                std::string rest;
                std::getline(ss, rest);
                std::vector<int> prompt = parse_token_list(rest);
                if (!prompt.empty()) {
                    lw::GenerationStats stats;
                    std::cout << "out> " << std::flush;
                    engine->generate(
                        prompt, max_tokens, temp, top_k, top_p, cfg.eos_token_id, seed,
                        [](int tok) { std::cout << tok << " " << std::flush; return true; },
                        &stats
                    );
                    std::cout << "\n[Stats] prompt=" << stats.prompt_tokens
                              << " (radix_hit=" << stats.radix_hit_tokens << ")"
                              << " gen=" << stats.generated_tokens
                              << " prefill=" << stats.prefill_ms << " ms"
                              << " decode=" << stats.tokens_per_sec << " tok/s\n";
                }
            } else {
                std::cout << "Unknown or invalid command: " << line << " (type /help)\n";
            }
            continue;
        }

        try {
            if (has_tok) {
                std::cout << "Assistant > " << std::flush;
                std::vector<int> prompt = engine->tokenizer().format_chat(history, line, system_prompt);
                std::string reply = run_text_generation(
                    *engine, prompt, max_tokens, temp, top_k, top_p, seed + turn
                );
                history.push_back({"user", line});
                history.push_back({"assistant", reply});
                ++turn;
            } else {
                std::vector<int> prompt = parse_token_list(line);
                if (prompt.empty()) continue;
                lw::GenerationStats stats;
                std::cout << "out> " << std::flush;
                engine->generate(
                    prompt, max_tokens, temp, top_k, top_p, cfg.eos_token_id, seed,
                    [](int tok) { std::cout << tok << " " << std::flush; return true; },
                    &stats
                );
                std::cout << "\n[Stats] prompt=" << stats.prompt_tokens
                          << " (radix_hit=" << stats.radix_hit_tokens << ")"
                          << " gen=" << stats.generated_tokens
                          << " prefill=" << stats.prefill_ms << " ms"
                          << " decode=" << stats.tokens_per_sec << " tok/s\n";
            }
        } catch (const std::exception& e) {
            std::cout << "[Error] " << e.what() << "\n";
        }
    }
    return 0;
}
