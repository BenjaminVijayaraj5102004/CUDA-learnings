#!/usr/bin/env python3
"""Verify pybind11 bindings, GPU Q4/Q8 kernels, and POSIX .lwq mmap save/load + lw_cli."""

import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (os.path.join(ROOT, "bin"), os.path.join(ROOT, "build_cmake")):
    if os.path.isdir(p) and p not in sys.path:
        sys.path.append(p)

import numpy as np
import _lw_engine as lw


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a = a.ravel().astype(np.float64)
    b = b.ravel().astype(np.float64)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def main():
    rng = np.random.default_rng(7)

    # 1. NumPy Q4_0 / Q4_1 quantize + GPU gemm_w4a8 & gemv_q4
    A = rng.standard_normal((64, 128), dtype=np.float32)
    W = rng.standard_normal((96, 128), dtype=np.float32) * 0.25

    q_s, sc_s, _ = lw.quantize_q4(W, asym=False)
    W_deq = lw.dequantize_q4(q_s, sc_s, None, 96, 128, asym=False)
    assert cosine(W, W_deq) > 0.99

    C_gpu = lw.gemm_w4a8(A, q_s, sc_s, None, asym=False)
    C_ref = A @ W.T
    assert cosine(C_ref, C_gpu) > 0.99

    x = A[0]
    y_gpu = lw.gemv_q4(x, q_s, sc_s, None, asym=False)
    assert cosine(W @ x, y_gpu) > 0.99

    # 2. Build a 2-layer Qwen2-style (with QKV bias) Transformer in InferenceEngine,
    #    save via POSIX open/write (.lwq), reload via POSIX mmap, and assert identical output!
    cfg = lw.ModelConfig()
    cfg.vocab_size = 256
    cfg.hidden_size = 128
    cfg.intermediate_size = 256
    cfg.num_hidden_layers = 2
    cfg.num_attention_heads = 4
    cfg.num_key_value_heads = 2
    cfg.head_dim = 32
    cfg.max_seq_len = 128
    cfg.has_qkv_bias = True
    cfg.rope_interleaved = False
    cfg.quant_type = lw.QuantType.Q4_0
    cfg.kv_use_int8 = True
    cfg.eos_token_id = 2

    eng = lw.InferenceEngine(cfg)
    eng.set_embed_tokens(rng.standard_normal((cfg.vocab_size, cfg.hidden_size), dtype=np.float32) * 0.2)
    eng.set_final_norm(np.ones(cfg.hidden_size, dtype=np.float32))
    eng.set_lm_head(rng.standard_normal((cfg.vocab_size, cfg.hidden_size), dtype=np.float32) * 0.2)

    q_dim = cfg.num_attention_heads * cfg.head_dim
    kv_dim = cfg.num_key_value_heads * cfg.head_dim
    for l in range(cfg.num_hidden_layers):
        eng.set_layer_weights(
            l,
            np.ones(cfg.hidden_size, dtype=np.float32),
            np.ones(cfg.hidden_size, dtype=np.float32),
            rng.standard_normal((q_dim, cfg.hidden_size), dtype=np.float32) * 0.15,
            rng.standard_normal((kv_dim, cfg.hidden_size), dtype=np.float32) * 0.15,
            rng.standard_normal((kv_dim, cfg.hidden_size), dtype=np.float32) * 0.15,
            rng.standard_normal((cfg.hidden_size, q_dim), dtype=np.float32) * 0.15,
            rng.standard_normal((cfg.intermediate_size, cfg.hidden_size), dtype=np.float32) * 0.15,
            rng.standard_normal((cfg.intermediate_size, cfg.hidden_size), dtype=np.float32) * 0.15,
            rng.standard_normal((cfg.hidden_size, cfg.intermediate_size), dtype=np.float32) * 0.15,
            rng.standard_normal(q_dim, dtype=np.float32) * 0.05,
            rng.standard_normal(kv_dim, dtype=np.float32) * 0.05,
            rng.standard_normal(kv_dim, dtype=np.float32) * 0.05,
        )

    # Attach a minimal ByteLevel BPE tokenizer to verify .lwq v2 embedded tokenizer & C++ text CLI
    spec = lw.TokenizerSpec()
    spec.kind = lw.TokenizerKind.BYTE_LEVEL
    spec.chat_style = lw.ChatTemplateStyle.CHATML
    spec.vocab_size = 256
    spec.bos_id = 1
    spec.eos_id = 2
    spec.eot_id = 255
    id_to_tok = [f"<t{i}>" for i in range(256)]
    is_spec = [0] * 256
    # Map lowercase ASCII + space (GPT-2 ByteLevel encodes ' ' as U+0120 'Ġ')
    id_to_tok[0] = "<unk>"
    id_to_tok[1] = "<s>"
    id_to_tok[2] = "</s>"
    id_to_tok[253] = "<|im_start|>"
    id_to_tok[254] = "\u010a" # GPT-2 byte 10 ('\n')
    id_to_tok[255] = "<|im_end|>"
    is_spec[0] = is_spec[1] = is_spec[2] = is_spec[253] = is_spec[255] = 1
    for b in range(ord("a"), ord("z") + 1):
        id_to_tok[10 + (b - ord("a"))] = chr(b)
    id_to_tok[40] = "\u0120" # GPT-2 byte 32 (' ')
    # Add merged words: "he", "ll", "hell", "hello"
    id_to_tok[50] = "he"
    id_to_tok[51] = "ll"
    id_to_tok[52] = "hell"
    id_to_tok[53] = "hello"
    spec.id_to_token = id_to_tok
    spec.is_special = is_spec
    # h=17, e=14, l=21, o=24
    spec.set_merges([(17, 14, 50), (21, 21, 51), (50, 51, 52), (52, 24, 53)])
    eng.set_tokenizer(spec)
    assert eng.has_tokenizer()
    enc = eng.encode("hello")
    assert enc == [53] and eng.decode(enc) == "hello"

    prompt = [1, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160, 170]
    streamed = []
    out1, stats1 = eng.generate(
        prompt, max_new_tokens=8, temperature=0.0, top_k=1,
        callback=lambda t: (streamed.append(t), True)[1]
    )
    assert out1 == streamed and len(out1) > 0

    with tempfile.TemporaryDirectory() as tmpd:
        lwq_path = os.path.join(tmpd, "test_model.lwq")
        eng.save_lwq(lwq_path)
        assert os.path.getsize(lwq_path) > 0

        # Reload via POSIX mmap
        eng2 = lw.InferenceEngine.load_lwq(lwq_path)
        assert eng2.has_tokenizer() and eng2.encode("hello") == [53]
        out2, stats2 = eng2.generate(prompt, max_new_tokens=8, temperature=0.0, top_k=1)
        assert out1 == out2, f"Mismatch after POSIX mmap reload: {out1} vs {out2}"

        # Test second call hits RadixCache prefix
        out3, stats3 = eng2.generate(prompt + [12], max_new_tokens=4, temperature=0.0, top_k=1)
        assert stats3.radix_hit_tokens >= 16, f"Expected Radix hit >= 16, got {stats3.radix_hit_tokens}"

        # Test native POSIX CLI binary (bin/lw_cli) flags, llama.cpp -p/-cnv text mode, and /cmd codes
        cli_bin = os.path.join(ROOT, "bin", "lw_cli")
        if os.path.isfile(cli_bin):
            proc = subprocess.run(
                [cli_bin, "--model", lwq_path, "--tokens", "1,10,20,30", "--max-tokens", "4", "--temp", "0"],
                check=True, capture_output=True, text=True
            )
            assert "[Stats]" in proc.stdout

            proc_txt = subprocess.run(
                [cli_bin, "-m", lwq_path, "-p", "hello", "-n", "4", "-T", "0"],
                check=True, capture_output=True, text=True
            )
            assert "[Stats]" in proc_txt.stdout

            proc_bench = subprocess.run(
                [cli_bin, "--model", lwq_path, "--bench", "--max-tokens", "8"],
                check=True, capture_output=True, text=True
            )
            assert "[Bench]" in proc_bench.stdout

            proc_repl = subprocess.run(
                [cli_bin, "-m", lwq_path, "-cnv"],
                input="/help\n/info\n/vram\n/temp 0\n/max 4\n/bench 4\nhello\n/quit\n",
                check=True, capture_output=True, text=True
            )
            assert "ByteLevel-BPE" in proc_repl.stdout and "[VRAM]" in proc_repl.stdout and "[Bench]" in proc_repl.stdout

    vs = eng.vram_stats()
    print(f"[pybind+POSIX] Q4 GEMM/GEMV OK | mmap roundtrip={out1} | radix_hit={stats3.radix_hit_tokens} | VRAM weights={vs.weights_mb:.2f} MB")
    print("Result: PASS")


if __name__ == "__main__":
    main()
