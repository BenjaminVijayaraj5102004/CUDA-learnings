#include <pybind11/pybind11.h>
#include <pybind11/functional.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include "PosixEngine.hpp"

#include <cstring>
#include <stdexcept>

namespace py = pybind11;
using namespace lw;

namespace {

using FloatArray = py::array_t<float, py::array::c_style | py::array::forcecast>;
using UInt8Array = py::array_t<uint8_t, py::array::c_style | py::array::forcecast>;
using UInt16Array = py::array_t<uint16_t, py::array::c_style | py::array::forcecast>;

const float* check_vec(const FloatArray& arr, int expected_len, const char* name) {
    if (arr.ndim() != 1 || arr.shape(0) != expected_len) {
        throw std::invalid_argument(std::string(name) + " shape mismatch: expected 1D len " + std::to_string(expected_len));
    }
    return arr.data();
}

const float* check_mat(const FloatArray& arr, int rows, int cols, const char* name) {
    if (arr.ndim() != 2 || arr.shape(0) != rows || arr.shape(1) != cols) {
        throw std::invalid_argument(
            std::string(name) + " shape mismatch: expected [" + std::to_string(rows) + ", " + std::to_string(cols) + "]"
        );
    }
    return arr.data();
}

} // namespace

PYBIND11_MODULE(_lw_engine, m) {
    m.doc() = "Turing sm_75 (GTX 1650) INT4/INT8 Quantized Inference Engine pybind11 bindings";

    py::enum_<EngineQuantType>(m, "QuantType")
        .value("Q8_0", EngineQuantType::Q8_0)
        .value("Q4_0", EngineQuantType::Q4_0)
        .value("Q4_1", EngineQuantType::Q4_1)
        .export_values();

    py::enum_<TokenizerKind>(m, "TokenizerKind")
        .value("NONE",          TokenizerKind::NONE)
        .value("BYTE_LEVEL",    TokenizerKind::BYTE_LEVEL)
        .value("SENTENCEPIECE", TokenizerKind::SENTENCEPIECE)
        .export_values();

    py::enum_<ChatTemplateStyle>(m, "ChatTemplateStyle")
        .value("RAW",    ChatTemplateStyle::RAW)
        .value("CHATML", ChatTemplateStyle::CHATML)
        .value("LLAMA3", ChatTemplateStyle::LLAMA3)
        .value("LLAMA2", ChatTemplateStyle::LLAMA2)
        .export_values();

    py::class_<TokenizerSpec>(m, "TokenizerSpec")
        .def(py::init<>())
        .def_readwrite("kind",             &TokenizerSpec::kind)
        .def_readwrite("chat_style",       &TokenizerSpec::chat_style)
        .def_readwrite("vocab_size",       &TokenizerSpec::vocab_size)
        .def_readwrite("bos_id",           &TokenizerSpec::bos_id)
        .def_readwrite("eos_id",           &TokenizerSpec::eos_id)
        .def_readwrite("eot_id",           &TokenizerSpec::eot_id)
        .def_readwrite("add_bos",          &TokenizerSpec::add_bos)
        .def_readwrite("add_prefix_space", &TokenizerSpec::add_prefix_space)
        .def_readwrite("id_to_token",      &TokenizerSpec::id_to_token)
        .def_readwrite("is_special",       &TokenizerSpec::is_special)
        .def("set_merges", [](TokenizerSpec& self, const std::vector<std::tuple<int32_t, int32_t, int32_t>>& merges) {
            self.merges.resize(merges.size());
            for (size_t i = 0; i < merges.size(); ++i) {
                self.merges[i] = MergeRule{std::get<0>(merges[i]), std::get<1>(merges[i]), std::get<2>(merges[i])};
            }
        });

    py::class_<ModelConfig>(m, "ModelConfig")
        .def(py::init<>())
        .def_readwrite("vocab_size",          &ModelConfig::vocab_size)
        .def_readwrite("hidden_size",         &ModelConfig::hidden_size)
        .def_readwrite("intermediate_size",   &ModelConfig::intermediate_size)
        .def_readwrite("num_hidden_layers",   &ModelConfig::num_hidden_layers)
        .def_readwrite("num_attention_heads", &ModelConfig::num_attention_heads)
        .def_readwrite("num_key_value_heads", &ModelConfig::num_key_value_heads)
        .def_readwrite("head_dim",            &ModelConfig::head_dim)
        .def_readwrite("max_seq_len",         &ModelConfig::max_seq_len)
        .def_readwrite("rms_norm_eps",        &ModelConfig::rms_norm_eps)
        .def_readwrite("rope_theta",          &ModelConfig::rope_theta)
        .def_readwrite("tie_word_embeddings", &ModelConfig::tie_word_embeddings)
        .def_readwrite("has_qkv_bias",        &ModelConfig::has_qkv_bias)
        .def_readwrite("rope_interleaved",    &ModelConfig::rope_interleaved)
        .def_readwrite("quant_type",          &ModelConfig::quant_type)
        .def_readwrite("kv_use_int8",         &ModelConfig::kv_use_int8)
        .def_readwrite("kv_block_size",       &ModelConfig::kv_block_size)
        .def_readwrite("bos_token_id",        &ModelConfig::bos_token_id)
        .def_readwrite("eos_token_id",        &ModelConfig::eos_token_id);

    py::class_<GenerationStats>(m, "GenerationStats")
        .def(py::init<>())
        .def_readonly("prompt_tokens",    &GenerationStats::prompt_tokens)
        .def_readonly("radix_hit_tokens", &GenerationStats::radix_hit_tokens)
        .def_readonly("generated_tokens", &GenerationStats::generated_tokens)
        .def_readonly("prefill_ms",       &GenerationStats::prefill_ms)
        .def_readonly("decode_ms",        &GenerationStats::decode_ms)
        .def_readonly("tokens_per_sec",   &GenerationStats::tokens_per_sec);

    py::class_<VramStats>(m, "VramStats")
        .def(py::init<>())
        .def_readonly("weights_mb",  &VramStats::weights_mb)
        .def_readonly("kv_cache_mb", &VramStats::kv_cache_mb)
        .def_readonly("scratch_mb",  &VramStats::scratch_mb)
        .def_readonly("free_mb",     &VramStats::free_mb)
        .def_readonly("total_mb",    &VramStats::total_mb);

    py::class_<LwEngine>(m, "InferenceEngine")
        .def(py::init<const ModelConfig&>(), py::arg("config"))
        .def_property_readonly("config", &LwEngine::config)
        .def("set_embed_tokens", [](LwEngine& self, const FloatArray& arr) {
            const auto& c = self.config();
            const float* ptr = check_mat(arr, c.vocab_size, c.hidden_size, "embed_tokens");
            py::gil_scoped_release release;
            self.set_embed_tokens(ptr, c.vocab_size, c.hidden_size);
        }, py::arg("embed_tokens"))
        .def("set_final_norm", [](LwEngine& self, const FloatArray& arr) {
            const auto& c = self.config();
            const float* ptr = check_vec(arr, c.hidden_size, "final_norm");
            py::gil_scoped_release release;
            self.set_final_norm(ptr, c.hidden_size);
        }, py::arg("final_norm"))
        .def("set_lm_head", [](LwEngine& self, const FloatArray& arr) {
            const auto& c = self.config();
            const float* ptr = check_mat(arr, c.vocab_size, c.hidden_size, "lm_head");
            py::gil_scoped_release release;
            self.set_lm_head(ptr, c.vocab_size, c.hidden_size);
        }, py::arg("lm_head"))
        .def("set_layer_weights", [](
            LwEngine& self,
            int layer_idx,
            const FloatArray& attn_norm,
            const FloatArray& ffn_norm,
            const FloatArray& w_q,
            const FloatArray& w_k,
            const FloatArray& w_v,
            const FloatArray& w_o,
            const FloatArray& w_gate,
            const FloatArray& w_up,
            const FloatArray& w_down,
            py::object b_q_obj,
            py::object b_k_obj,
            py::object b_v_obj
        ) {
            const auto& c = self.config();
            int q_dim  = c.num_attention_heads * c.head_dim;
            int kv_dim = c.num_key_value_heads * c.head_dim;

            const float* p_an = check_vec(attn_norm, c.hidden_size, "attn_norm");
            const float* p_fn = check_vec(ffn_norm,  c.hidden_size, "ffn_norm");
            const float* p_q  = check_mat(w_q,    q_dim,               c.hidden_size,       "w_q");
            const float* p_k  = check_mat(w_k,    kv_dim,              c.hidden_size,       "w_k");
            const float* p_v  = check_mat(w_v,    kv_dim,              c.hidden_size,       "w_v");
            const float* p_o  = check_mat(w_o,    c.hidden_size,       q_dim,               "w_o");
            const float* p_g  = check_mat(w_gate, c.intermediate_size, c.hidden_size,       "w_gate");
            const float* p_u  = check_mat(w_up,   c.intermediate_size, c.hidden_size,       "w_up");
            const float* p_d  = check_mat(w_down, c.hidden_size,       c.intermediate_size, "w_down");

            FloatArray bq_arr, bk_arr, bv_arr;
            const float* p_bq = nullptr;
            const float* p_bk = nullptr;
            const float* p_bv = nullptr;
            if (!b_q_obj.is_none()) {
                bq_arr = b_q_obj.cast<FloatArray>();
                p_bq = check_vec(bq_arr, q_dim, "b_q");
            }
            if (!b_k_obj.is_none()) {
                bk_arr = b_k_obj.cast<FloatArray>();
                p_bk = check_vec(bk_arr, kv_dim, "b_k");
            }
            if (!b_v_obj.is_none()) {
                bv_arr = b_v_obj.cast<FloatArray>();
                p_bv = check_vec(bv_arr, kv_dim, "b_v");
            }

            py::gil_scoped_release release;
            self.set_layer_weights(
                layer_idx, p_an, p_fn, p_q, p_k, p_v, p_o, p_g, p_u, p_d, p_bq, p_bk, p_bv
            );
        },
        py::arg("layer_idx"),
        py::arg("attn_norm"), py::arg("ffn_norm"),
        py::arg("w_q"), py::arg("w_k"), py::arg("w_v"), py::arg("w_o"),
        py::arg("w_gate"), py::arg("w_up"), py::arg("w_down"),
        py::arg("b_q") = py::none(), py::arg("b_k") = py::none(), py::arg("b_v") = py::none())
        .def("save_lwq", [](const LwEngine& self, const std::string& path) {
            py::gil_scoped_release release;
            self.save_lwq(path);
        }, py::arg("path"))
        .def("set_tokenizer", &LwEngine::set_tokenizer, py::arg("spec"))
        .def("has_tokenizer", &LwEngine::has_tokenizer)
        .def("encode", [](const LwEngine& self, const std::string& text, bool apply_bos) {
            return self.tokenizer().encode(text, apply_bos);
        }, py::arg("text"), py::arg("apply_bos") = false)
        .def("decode", [](const LwEngine& self, const std::vector<int>& ids, bool skip_special) {
            return self.tokenizer().decode(ids, skip_special);
        }, py::arg("ids"), py::arg("skip_special") = true)
        .def_static("load_lwq", [](const std::string& path, int override_max_seq) {
            py::gil_scoped_release release;
            return LwEngine::load_lwq(path, override_max_seq);
        }, py::arg("path"), py::arg("override_max_seq") = -1, py::return_value_policy::take_ownership)
        .def("reset_kv", &LwEngine::reset_kv)
        .def("prefill", [](LwEngine& self, const std::vector<int>& tokens, float temperature, int top_k, float top_p, uint64_t seed) {
            py::gil_scoped_release release;
            return self.prefill(tokens, temperature, top_k, top_p, seed);
        }, py::arg("tokens"), py::arg("temperature") = 0.8f, py::arg("top_k") = 40, py::arg("top_p") = 0.9f, py::arg("seed") = 42ULL)
        .def("decode_step", [](LwEngine& self, int token_id, float temperature, int top_k, float top_p, uint64_t seed) {
            py::gil_scoped_release release;
            return self.decode_step(token_id, temperature, top_k, top_p, seed);
        }, py::arg("token_id"), py::arg("temperature") = 0.8f, py::arg("top_k") = 40, py::arg("top_p") = 0.9f, py::arg("seed") = 42ULL)
        .def("generate", [](
            LwEngine& self,
            const std::vector<int>& prompt_tokens,
            int max_new_tokens,
            float temperature,
            int top_k,
            float top_p,
            int eos_token_id,
            uint64_t seed,
            py::object callback
        ) {
            GenerationStats stats;
            std::function<bool(int)> cb;
            if (!callback.is_none()) {
                py::function py_cb = callback.cast<py::function>();
                cb = [py_cb](int tok) -> bool {
                    py::gil_scoped_acquire acquire;
                    py::object r = py_cb(tok);
                    if (r.is_none()) return true;
                    return r.cast<bool>();
                };
            }
            std::vector<int> out;
            {
                py::gil_scoped_release release;
                out = self.generate(prompt_tokens, max_new_tokens, temperature, top_k, top_p, eos_token_id, seed, cb, &stats);
            }
            return py::make_tuple(out, stats);
        },
        py::arg("prompt_tokens"),
        py::arg("max_new_tokens") = 128,
        py::arg("temperature") = 0.8f,
        py::arg("top_k") = 40,
        py::arg("top_p") = 0.9f,
        py::arg("eos_token_id") = -1,
        py::arg("seed") = 42ULL,
        py::arg("callback") = py::none())
        .def("vram_stats", &LwEngine::vram_stats);

    // Direct NumPy quantization & CUDA kernel bindings
    m.def("quantize_q4", [](const FloatArray& weights, bool asym) -> py::tuple {
        if (weights.ndim() != 2) throw std::invalid_argument("Expected 2D float array");
        int rows = static_cast<int>(weights.shape(0));
        int cols = static_cast<int>(weights.shape(1));
        std::vector<uint8_t> qd;
        std::vector<uint16_t> sc, mn;
        {
            py::gil_scoped_release release;
            quantize_q4_host(weights.data(), rows, cols, asym, qd, sc, mn);
        }
        py::array_t<uint8_t>  py_q({rows, cols / 2});
        py::array_t<uint16_t> py_s({rows, cols / 32});
        std::memcpy(py_q.mutable_data(), qd.data(), qd.size());
        std::memcpy(py_s.mutable_data(), sc.data(), sc.size() * sizeof(uint16_t));
        if (asym) {
            py::array_t<uint16_t> py_m({rows, cols / 32});
            std::memcpy(py_m.mutable_data(), mn.data(), mn.size() * sizeof(uint16_t));
            return py::make_tuple(py_q, py_s, py_m);
        }
        return py::make_tuple(py_q, py_s, py::none());
    }, py::arg("weights"), py::arg("asym") = false);

    m.def("dequantize_q4", [](const UInt8Array& qdata, const UInt16Array& scales, py::object mins_obj, int rows, int cols, bool asym) {
        const uint16_t* m_ptr = nullptr;
        UInt16Array m_arr;
        if (asym && !mins_obj.is_none()) {
            m_arr = mins_obj.cast<UInt16Array>();
            m_ptr = m_arr.data();
        }
        std::vector<float> out;
        {
            py::gil_scoped_release release;
            dequantize_q4_host(qdata.data(), scales.data(), m_ptr, rows, cols, asym, out);
        }
        py::array_t<float> py_out({rows, cols});
        std::memcpy(py_out.mutable_data(), out.data(), out.size() * sizeof(float));
        return py_out;
    }, py::arg("qdata"), py::arg("scales"), py::arg("mins"), py::arg("rows"), py::arg("cols"), py::arg("asym") = false);

    m.def("quantize_q8", [](const FloatArray& weights) {
        if (weights.ndim() != 2) throw std::invalid_argument("Expected 2D float array");
        int rows = static_cast<int>(weights.shape(0));
        int cols = static_cast<int>(weights.shape(1));
        std::vector<int8_t> qd;
        std::vector<uint16_t> sc;
        std::vector<int32_t> sm;
        {
            py::gil_scoped_release release;
            quantize_q8_host(weights.data(), rows, cols, qd, sc, sm);
        }
        py::array_t<int8_t>   py_q({rows, cols});
        py::array_t<uint16_t> py_s({rows, cols / 32});
        py::array_t<int32_t>  py_m({rows, cols / 32});
        std::memcpy(py_q.mutable_data(), qd.data(), qd.size());
        std::memcpy(py_s.mutable_data(), sc.data(), sc.size() * sizeof(uint16_t));
        std::memcpy(py_m.mutable_data(), sm.data(), sm.size() * sizeof(int32_t));
        return py::make_tuple(py_q, py_s, py_m);
    }, py::arg("weights"));

    m.def("gemm_w4a8", [](const FloatArray& A, const UInt8Array& W_q, const UInt16Array& W_s, py::object W_m_obj, bool asym) {
        int M = static_cast<int>(A.shape(0));
        int K = static_cast<int>(A.shape(1));
        int N = static_cast<int>(W_q.shape(0));
        const uint16_t* m_ptr = nullptr;
        UInt16Array m_arr;
        if (asym && !W_m_obj.is_none()) {
            m_arr = W_m_obj.cast<UInt16Array>();
            m_ptr = m_arr.data();
        }
        py::array_t<float> C({M, N});
        {
            py::gil_scoped_release release;
            gpu_gemm_w4a8(A.data(), W_q.data(), W_s.data(), m_ptr, asym, C.mutable_data(), M, N, K);
        }
        return C;
    }, py::arg("A"), py::arg("W_q"), py::arg("W_s"), py::arg("W_m") = py::none(), py::arg("asym") = false);

    m.def("gemv_q4", [](const FloatArray& x, const UInt8Array& W_q, const UInt16Array& W_s, py::object W_m_obj, bool asym) {
        int K = static_cast<int>(x.shape(0));
        int N = static_cast<int>(W_q.shape(0));
        const uint16_t* m_ptr = nullptr;
        UInt16Array m_arr;
        if (asym && !W_m_obj.is_none()) {
            m_arr = W_m_obj.cast<UInt16Array>();
            m_ptr = m_arr.data();
        }
        py::array_t<float> y({N});
        {
            py::gil_scoped_release release;
            gpu_gemv_q4(x.data(), W_q.data(), W_s.data(), m_ptr, asym, y.mutable_data(), N, K);
        }
        return y;
    }, py::arg("x"), py::arg("W_q"), py::arg("W_s"), py::arg("W_m") = py::none(), py::arg("asym") = false);
}
