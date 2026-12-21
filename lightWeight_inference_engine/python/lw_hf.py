#!/usr/bin/env python3
"""
Hugging Face INT4/INT8 Quantizer & Terminal Inference CLI
for the Turing sm_75 (GTX 1650) Lightweight Inference Engine.

Examples:
  # Quantize a Hugging Face model to Q4_0 and chat in terminal:
  python3 python/lw_hf.py --model Qwen/Qwen2.5-0.5B-Instruct --quant q4_0 --save qwen05b_q4.lwq

  # Reload saved POSIX mmap .lwq model directly for fast startup:
  python3 python/lw_hf.py --model qwen05b_q4.lwq --tokenizer Qwen/Qwen2.5-0.5B-Instruct

  # Single-shot prompt:
  python3 python/lw_hf.py --model HuggingFaceTB/SmolLM2-360M-Instruct --quant q4_1 --prompt "Explain CUDA warps:"
"""

import argparse
import glob
import json
import os
import sys
import time
from typing import Dict, Optional

# Ensure built _lw_engine*.so in ./bin or ./build_cmake is importable
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _cand in (os.path.join(_ROOT, "bin"), os.path.join(_ROOT, "build_cmake"), _ROOT):
    if os.path.isdir(_cand) and _cand not in sys.path:
        sys.path.append(_cand)

import numpy as np
import _lw_engine as lw


QUANT_MAP = {
    "q4_0": lw.QuantType.Q4_0,
    "q4_1": lw.QuantType.Q4_1,
    "q8_0": lw.QuantType.Q8_0,
}


class SafetensorsLoader:
    """Streams tensors layer-by-layer from HF safetensors files to keep CPU RAM low."""

    def __init__(self, model_dir: str):
        self.files = []
        self.weight_map: Dict[str, str] = {}
        index_path = os.path.join(model_dir, "model.safetensors.index.json")
        single_path = os.path.join(model_dir, "model.safetensors")

        if os.path.isfile(index_path):
            with open(index_path, "r", encoding="utf-8") as f:
                wm = json.load(f)["weight_map"]
            for k, rel in wm.items():
                self.weight_map[k] = os.path.join(model_dir, rel)
        elif os.path.isfile(single_path):
            from safetensors import safe_open
            with safe_open(single_path, framework="pt", device="cpu") as sf:
                for k in sf.keys():
                    self.weight_map[k] = single_path
        else:
            st_files = sorted(glob.glob(os.path.join(model_dir, "*.safetensors")))
            if st_files:
                from safetensors import safe_open
                for p in st_files:
                    with safe_open(p, framework="pt", device="cpu") as sf:
                        for k in sf.keys():
                            self.weight_map[k] = p

    def available(self) -> bool:
        return len(self.weight_map) > 0

    def has(self, key: str) -> bool:
        return key in self.weight_map

    def get_f32(self, key: str) -> np.ndarray:
        from safetensors import safe_open
        path = self.weight_map[key]
        with safe_open(path, framework="pt", device="cpu") as sf:
            t = sf.get_tensor(key)
            return np.ascontiguousarray(t.detach().float().cpu().numpy(), dtype=np.float32)


def resolve_hf_dir(model_id_or_dir: str) -> str:
    if os.path.isdir(model_id_or_dir):
        return model_id_or_dir
    from huggingface_hub import snapshot_download
    print(f"[HF] Downloading/locating {model_id_or_dir} ...")
    return snapshot_download(repo_id=model_id_or_dir)


def extract_tokenizer_spec(tokenizer, hf_cfg) -> Optional[lw.TokenizerSpec]:
    """Extracts vocab, BPE merges, special tokens & chat template for .lwq embedding."""
    raw_json = None
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is not None and hasattr(backend, "to_str"):
        raw_json = json.loads(backend.to_str())
    if raw_json is None:
        return None

    model_obj = raw_json.get("model", {})
    if model_obj.get("type", "BPE") != "BPE":
        return None

    vocab_dict = dict(model_obj.get("vocab", {}))
    added_tokens = raw_json.get("added_tokens", [])
    special_ids = set()
    for at in added_tokens:
        tid = int(at["id"])
        content = at["content"]
        vocab_dict[content] = tid
        if at.get("special", False):
            special_ids.add(tid)

    max_id = max(max(vocab_dict.values(), default=0) + 1, int(hf_cfg.vocab_size))
    id_to_token = [""] * max_id
    is_special = [0] * max_id
    for tok_str, tid in vocab_dict.items():
        if 0 <= tid < max_id:
            id_to_token[tid] = tok_str
            if tid in special_ids:
                is_special[tid] = 1

    # Handle both "a b" strings and ["a", "b"] list entries (tokenizers >= 0.20)
    merges_tuples = []
    for entry in model_obj.get("merges", []):
        if isinstance(entry, str):
            parts = entry.split(" ")
            if len(parts) != 2:
                continue
            a, b = parts
        elif isinstance(entry, (list, tuple)) and len(entry) == 2:
            a, b = entry[0], entry[1]
        else:
            continue
        la = vocab_dict.get(a)
        rb = vocab_dict.get(b)
        mg = vocab_dict.get(a + b)
        if la is not None and rb is not None and mg is not None:
            merges_tuples.append((int(la), int(rb), int(mg)))

    pre_tok = json.dumps(raw_json.get("pre_tokenizer", {}))
    is_byte_level = ("ByteLevel" in pre_tok) or any(
        d.get("type") == "ByteLevel" for d in ([raw_json.get("decoder")] if isinstance(raw_json.get("decoder"), dict) else [])
    )

    spec = lw.TokenizerSpec()
    spec.kind = lw.TokenizerKind.BYTE_LEVEL if is_byte_level else lw.TokenizerKind.SENTENCEPIECE
    spec.vocab_size = max_id
    spec.bos_id = int(getattr(hf_cfg, "bos_token_id", None) or getattr(tokenizer, "bos_token_id", None) or 1)
    eos = getattr(hf_cfg, "eos_token_id", None)
    if isinstance(eos, list):
        eos = eos[0]
    spec.eos_id = int(eos if eos is not None else (getattr(tokenizer, "eos_token_id", None) or 2))

    # Detect chat template style for pure C++ lw_cli -cnv / -p
    tmpl = str(getattr(tokenizer, "chat_template", "") or "")
    if "<|im_start|>" in tmpl or "<|im_start|>" in vocab_dict:
        spec.chat_style = lw.ChatTemplateStyle.CHATML
        spec.eot_id = int(vocab_dict.get("<|im_end|>", spec.eos_id))
    elif "<|start_header_id|>" in tmpl or "<|eot_id|>" in vocab_dict:
        spec.chat_style = lw.ChatTemplateStyle.LLAMA3
        spec.eot_id = int(vocab_dict.get("<|eot_id|>", spec.eos_id))
    elif "[INST]" in tmpl:
        spec.chat_style = lw.ChatTemplateStyle.LLAMA2
        spec.eot_id = spec.eos_id
    else:
        spec.chat_style = lw.ChatTemplateStyle.RAW
        spec.eot_id = spec.eos_id

    spec.add_bos = bool(getattr(tokenizer, "add_bos_token", False))
    spec.add_prefix_space = bool(getattr(tokenizer, "add_prefix_space", True))
    spec.id_to_token = id_to_token
    spec.is_special = is_special
    spec.set_merges(merges_tuples)
    return spec


def quantize_from_hf(
    model_id_or_dir: str,
    quant_name: str,
    max_seq_len: int,
    kv_use_int8: bool,
) -> tuple[lw.InferenceEngine, object]:
    from transformers import AutoConfig, AutoTokenizer

    model_dir = resolve_hf_dir(model_id_or_dir)
    hf_cfg = AutoConfig.from_pretrained(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)

    cfg = lw.ModelConfig()
    cfg.vocab_size = int(hf_cfg.vocab_size)
    cfg.hidden_size = int(hf_cfg.hidden_size)
    cfg.intermediate_size = int(hf_cfg.intermediate_size)
    cfg.num_hidden_layers = int(hf_cfg.num_hidden_layers)
    cfg.num_attention_heads = int(hf_cfg.num_attention_heads)
    cfg.num_key_value_heads = int(getattr(hf_cfg, "num_key_value_heads", hf_cfg.num_attention_heads))
    cfg.head_dim = int(getattr(hf_cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads))
    cfg.max_seq_len = int(max_seq_len)
    cfg.rms_norm_eps = float(getattr(hf_cfg, "rms_norm_eps", 1e-5))
    cfg.rope_theta = float(getattr(hf_cfg, "rope_theta", 10000.0))
    cfg.tie_word_embeddings = bool(getattr(hf_cfg, "tie_word_embeddings", False))
    cfg.rope_interleaved = False  # HF LLaMA/Qwen2/Mistral/SmolLM half-split RoPE
    cfg.quant_type = QUANT_MAP[quant_name]
    cfg.kv_use_int8 = bool(kv_use_int8)
    cfg.kv_block_size = 16
    cfg.bos_token_id = int(getattr(hf_cfg, "bos_token_id", None) or 1)
    eos = getattr(hf_cfg, "eos_token_id", None)
    if isinstance(eos, list):
        eos = eos[0]
    if eos is None:
        eos = getattr(tokenizer, "eos_token_id", 2)
    cfg.eos_token_id = int(eos if eos is not None else 2)

    st_loader = SafetensorsLoader(model_dir)
    if st_loader.available():
        get_tensor = st_loader.get_f32
        has_tensor = st_loader.has
    else:
        import torch
        from transformers import AutoModelForCausalLM
        print("[HF] No safetensors found; falling back to AutoModelForCausalLM...")
        hf_model = AutoModelForCausalLM.from_pretrained(
            model_dir, torch_dtype=torch.float16, low_cpu_mem_usage=True
        )
        sd = hf_model.state_dict()
        has_tensor = lambda k: k in sd
        get_tensor = lambda k: np.ascontiguousarray(sd[k].detach().float().cpu().numpy(), dtype=np.float32)

    cfg.has_qkv_bias = has_tensor("model.layers.0.self_attn.q_proj.bias")

    print(
        f"[Quantize] Building sm_75 engine ({quant_name.upper()}, "
        f"KV={'INT8' if kv_use_int8 else 'FP16'}) for {cfg.num_hidden_layers} layers..."
    )
    t0 = time.time()
    engine = lw.InferenceEngine(cfg)

    engine.set_embed_tokens(get_tensor("model.embed_tokens.weight"))
    engine.set_final_norm(get_tensor("model.norm.weight"))
    if has_tensor("lm_head.weight") and not cfg.tie_word_embeddings:
        engine.set_lm_head(get_tensor("lm_head.weight"))

    for l in range(cfg.num_hidden_layers):
        p = f"model.layers.{l}."
        bq = get_tensor(p + "self_attn.q_proj.bias") if cfg.has_qkv_bias else None
        bk = get_tensor(p + "self_attn.k_proj.bias") if cfg.has_qkv_bias else None
        bv = get_tensor(p + "self_attn.v_proj.bias") if cfg.has_qkv_bias else None
        engine.set_layer_weights(
            l,
            get_tensor(p + "input_layernorm.weight"),
            get_tensor(p + "post_attention_layernorm.weight"),
            get_tensor(p + "self_attn.q_proj.weight"),
            get_tensor(p + "self_attn.k_proj.weight"),
            get_tensor(p + "self_attn.v_proj.weight"),
            get_tensor(p + "self_attn.o_proj.weight"),
            get_tensor(p + "mlp.gate_proj.weight"),
            get_tensor(p + "mlp.up_proj.weight"),
            get_tensor(p + "mlp.down_proj.weight"),
            bq, bk, bv,
        )
        if (l + 1) % 4 == 0 or (l + 1) == cfg.num_hidden_layers:
            print(f"  Quantized & uploaded layer {l + 1}/{cfg.num_hidden_layers}")

    elapsed = time.time() - t0
    tok_spec = extract_tokenizer_spec(tokenizer, hf_cfg)
    if tok_spec is not None:
        engine.set_tokenizer(tok_spec)
        print(f"[Tokenizer] Embedded {tok_spec.kind.name} ({tok_spec.vocab_size} tokens, chat={tok_spec.chat_style.name})")

    vs = engine.vram_stats()
    print(
        f"[Ready] Quantized in {elapsed:.2f}s | VRAM: weights={vs.weights_mb:.1f} MB, "
        f"KV={vs.kv_cache_mb:.1f} MB, free={vs.free_mb:.1f}/{vs.total_mb:.1f} MB"
    )
    return engine, tokenizer


def format_prompt(tokenizer, user_text: str, history: list, system_prompt: Optional[str] = None) -> list[int]:
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        msgs = []
        if system_prompt:
            msgs.append({"role": "system", "content": system_prompt})
        msgs.extend(history)
        msgs.append({"role": "user", "content": user_text})
        out = tokenizer.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
        if hasattr(out, "input_ids"):
            out = out.input_ids
        elif isinstance(out, dict) and "input_ids" in out:
            out = out["input_ids"]
        if hasattr(out, "tolist"):
            out = out.tolist()
        if out and isinstance(out[0], list):
            out = out[0]
        return [int(x) for x in out]
    prefix = f"{system_prompt}\n" if system_prompt else ""
    return [int(x) for x in tokenizer.encode(prefix + user_text)]


def print_repl_help():
    print(
        "Terminal Command Codes:\n"
        "  /help             Show this command list\n"
        "  /info             Show model config & quantization scheme\n"
        "  /vram, /stats     Show GPU VRAM usage & last generation stats\n"
        "  /save <path.lwq>  Save quantized model as POSIX mmap .lwq file\n"
        "  /bench [n]        Run prefill + decode tok/s benchmark (default 32 tokens)\n"
        "  /temp <float>     Set sampling temperature (0 = greedy)\n"
        "  /topk <int>       Set Top-K cutoff\n"
        "  /topp <float>     Set Top-P nucleus cutoff\n"
        "  /max <int>        Set max new tokens per turn\n"
        "  /seed <int>       Set RNG seed\n"
        "  /system <text>    Set system prompt (use '/system clear' to remove)\n"
        "  /reset            Clear chat history and KV/Radix cache\n"
        "  /quit, /exit      Exit terminal chat"
    )


def print_model_info(engine: lw.InferenceEngine):
    c = engine.config
    print(
        f"[Config] quant={c.quant_type.name} | layers={c.num_hidden_layers} | "
        f"hidden={c.hidden_size} | ffn={c.intermediate_size} | "
        f"heads={c.num_attention_heads}/{c.num_key_value_heads} | head_dim={c.head_dim} | "
        f"vocab={c.vocab_size} | ctx={c.max_seq_len} | kv={'INT8' if c.kv_use_int8 else 'FP16'} | "
        f"qkv_bias={c.has_qkv_bias}"
    )


def run_benchmark(engine: lw.InferenceEngine, gen_tokens: int = 32):
    c = engine.config
    p_len = min(64, max(1, c.max_seq_len - gen_tokens - 1))
    prompt_ids = [(i * 17 + 1) % c.vocab_size for i in range(p_len)]
    engine.reset_kv()
    _, st = engine.generate(
        prompt_ids, max_new_tokens=gen_tokens, temperature=0.0, top_k=1, eos_token_id=-999999
    )
    engine.reset_kv()
    print(
        f"[Bench] prompt={st.prompt_tokens} toks | prefill={st.prefill_ms:.1f} ms | "
        f"gen={st.generated_tokens} toks | decode={st.decode_ms:.1f} ms ({st.tokens_per_sec:.2f} tok/s)"
    )


def collect_eos_ids(tokenizer, default_eos: int) -> set[int]:
    ids = {int(default_eos)}
    tok_eos = getattr(tokenizer, "eos_token_id", None)
    if isinstance(tok_eos, list):
        ids.update(int(x) for x in tok_eos)
    elif tok_eos is not None:
        ids.add(int(tok_eos))
    for special in ("<|im_end|>", "<|eot_id|>", "<|endoftext|>", "</s>"):
        tid = tokenizer.convert_tokens_to_ids(special)
        if isinstance(tid, int) and tid >= 0:
            ids.add(tid)
    return ids


def run_generation(
    engine: lw.InferenceEngine,
    tokenizer,
    prompt_ids: list[int],
    max_tokens: int,
    temperature: float,
    top_k: int,
    top_p: float,
    seed: int,
) -> tuple[str, lw.GenerationStats]:
    generated_ids: list[int] = []
    printed_len = 0
    eos_ids = collect_eos_ids(tokenizer, engine.config.eos_token_id)

    def on_token(tok_id: int) -> bool:
        nonlocal printed_len
        if tok_id in eos_ids:
            return False
        generated_ids.append(tok_id)
        text = tokenizer.decode(generated_ids, skip_special_tokens=True)
        delta = text[printed_len:]
        if delta:
            print(delta, end="", flush=True)
            printed_len = len(text)
        return True

    _, stats = engine.generate(
        prompt_ids,
        max_new_tokens=max_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        eos_token_id=engine.config.eos_token_id,
        seed=seed,
        callback=on_token,
    )
    print()
    print(
        f"[Stats] prompt={stats.prompt_tokens} (radix_hit={stats.radix_hit_tokens}) | "
        f"gen={stats.generated_tokens} | prefill={stats.prefill_ms:.1f} ms | "
        f"decode={stats.tokens_per_sec:.2f} tok/s"
    )
    return tokenizer.decode(generated_ids, skip_special_tokens=True), stats


def main():
    parser = argparse.ArgumentParser(description="Quantize & Run HuggingFace LLMs on GTX 1650 (sm_75)")
    parser.add_argument("--model", required=True, help="HF repo ID, local model dir, or .lwq file")
    parser.add_argument("--tokenizer", default=None, help="Tokenizer repo/dir (required when loading .lwq)")
    parser.add_argument("--quant", choices=list(QUANT_MAP.keys()), default="q4_0", help="Quantization scheme")
    parser.add_argument("--save", default=None, help="Save quantized POSIX mmap .lwq file to path")
    parser.add_argument("--quantize-only", action="store_true", help="Exit after saving .lwq file")
    parser.add_argument("--info", action="store_true", help="Print model config & VRAM stats and exit")
    parser.add_argument("--bench", action="store_true", help="Run prefill/decode tok/s benchmark and exit")
    parser.add_argument("--max-seq-len", type=int, default=1024, help="Max KV cache sequence length")
    parser.add_argument("--kv-fp16", action="store_true", help="Use FP16 KV cache instead of INT8 KV")
    parser.add_argument("--prompt", default=None, help="Single prompt to run; omit for interactive terminal chat")
    parser.add_argument("--system", default=None, help="Optional system prompt")
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.model.endswith(".lwq") and os.path.isfile(args.model):
        from transformers import AutoTokenizer
        tok_src = args.tokenizer
        if not tok_src:
            raise SystemExit("Please pass --tokenizer <hf_repo_or_dir> when loading a .lwq file.")
        t0 = time.time()
        engine = lw.InferenceEngine.load_lwq(args.model, args.max_seq_len)
        tokenizer = AutoTokenizer.from_pretrained(tok_src)
        vs = engine.vram_stats()
        print(
            f"[mmap] Loaded {args.model} in {time.time() - t0:.2f}s | "
            f"VRAM weights={vs.weights_mb:.1f} MB, KV={vs.kv_cache_mb:.1f} MB, free={vs.free_mb:.1f} MB"
        )
    else:
        engine, tokenizer = quantize_from_hf(
            args.model, args.quant, args.max_seq_len, kv_use_int8=(not args.kv_fp16)
        )
        if args.save:
            print(f"[POSIX] Saving quantized model to {args.save} ...")
            engine.save_lwq(args.save)
            print(f"[POSIX] Saved ({os.path.getsize(args.save) / (1024 * 1024):.1f} MB)")

    if args.info:
        print_model_info(engine)
        return

    if args.bench:
        run_benchmark(engine, min(32, args.max_tokens))
        return

    if args.quantize_only:
        return

    if args.prompt is not None:
        ids = format_prompt(tokenizer, args.prompt, [], args.system)
        run_generation(engine, tokenizer, ids, args.max_tokens, args.temperature, args.top_k, args.top_p, args.seed)
        return

    # Interactive Terminal REPL
    print("\nInteractive terminal chat ready! Type /help for command codes.")
    history: list[dict] = []
    system_prompt = args.system
    last_stats: Optional[lw.GenerationStats] = None
    turn = 0
    while True:
        try:
            user_text = input("\nYou > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break
        if not user_text:
            continue

        if user_text.startswith("/"):
            parts = user_text.split(maxsplit=1)
            cmd = parts[0].lower()
            arg = parts[1].strip() if len(parts) > 1 else ""
            if cmd in ("/quit", "/exit"):
                break
            if cmd == "/help":
                print_repl_help()
            elif cmd == "/info":
                print_model_info(engine)
            elif cmd in ("/stats", "/vram"):
                vs = engine.vram_stats()
                print(
                    f"[VRAM] weights={vs.weights_mb:.1f} MB | kv={vs.kv_cache_mb:.1f} MB | "
                    f"scratch={vs.scratch_mb:.1f} MB | free={vs.free_mb:.1f}/{vs.total_mb:.1f} MB"
                )
                if last_stats is not None:
                    print(
                        f"[Last] prompt={last_stats.prompt_tokens} (radix_hit={last_stats.radix_hit_tokens}) | "
                        f"gen={last_stats.generated_tokens} | prefill={last_stats.prefill_ms:.1f} ms | "
                        f"decode={last_stats.tokens_per_sec:.2f} tok/s"
                    )
            elif cmd == "/reset":
                history.clear()
                engine.reset_kv()
                print("[Engine] Conversation & Radix KV cleared.")
            elif cmd == "/save":
                if not arg:
                    print("Usage: /save <output.lwq>")
                else:
                    engine.save_lwq(arg)
                    print(f"[POSIX] Saved {arg} ({os.path.getsize(arg) / (1024 * 1024):.1f} MB)")
            elif cmd == "/bench":
                n_tok = int(arg) if arg else 32
                run_benchmark(engine, n_tok)
            elif cmd == "/temp" and arg:
                args.temperature = float(arg)
                print(f"[Param] temperature={args.temperature}")
            elif cmd == "/topk" and arg:
                args.top_k = int(arg)
                print(f"[Param] top_k={args.top_k}")
            elif cmd == "/topp" and arg:
                args.top_p = float(arg)
                print(f"[Param] top_p={args.top_p}")
            elif cmd == "/max" and arg:
                args.max_tokens = int(arg)
                print(f"[Param] max_tokens={args.max_tokens}")
            elif cmd == "/seed" and arg:
                args.seed = int(arg)
                print(f"[Param] seed={args.seed}")
            elif cmd == "/system":
                system_prompt = None if arg.lower() == "clear" or not arg else arg
                history.clear()
                engine.reset_kv()
                print(f"[System] {'cleared' if system_prompt is None else system_prompt}")
            else:
                print(f"Unknown or incomplete command: {user_text} (type /help)")
            continue

        print("Assistant > ", end="", flush=True)
        prompt_ids = format_prompt(tokenizer, user_text, history, system_prompt)
        reply, last_stats = run_generation(
            engine, tokenizer, prompt_ids, args.max_tokens,
            args.temperature, args.top_k, args.top_p, args.seed + turn
        )
        history.append({"role": "user", "content": user_text})
        history.append({"role": "assistant", "content": reply})
        turn += 1


if __name__ == "__main__":
    main()
