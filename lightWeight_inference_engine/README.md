# Lightweight CUDA Inference Engine (`-arch=sm_75` / GTX 1650)

A custom INT4/INT8 quantized LLM inference engine built from scratch in **CUDA C++17**, **POSIX C++ (`mmap` / `getopt_long`)**, and **pybind11**, tuned specifically for **NVIDIA Turing (`sm_75`, GeForce GTX 1650 / TU117, 4 GB VRAM)**.

Because TU117 (`sm_75` on GTX 1650) has **no Tensor Cores**, all quantized compute is designed around:
- Native **`__dp4a`** 4-way INT8 dot-product instructions (`W4A8` & `W8A8` with concurrent Turing FP32/INT32 execution).
- Vectorized **128-bit `uint4` / `int4` / `float4`** coalesced loads and **`half2`** packed FP16 ops.
- Warp-shuffle reductions (`__shfl_xor_sync`) and single-instruction SFU math (`rsqrtf`, `__sincosf`, `__expf`).
- **INT8 quantized Paged KV Cache** (`KVCache`) + **Split-KV FlashDecoding** + **SGLang-style Radix Tree prefix caching** (`RadixCache`) to fit models cleanly into 4 GB VRAM.

---

## Project Layout

```text
include/
  common.cuh          # Shared CUDA macros, __dp4a helpers, warp/block reductions, Q4/Q8 layouts
  RadixCache.hpp      # Block-aligned Radix Tree prefix cache interface
  Tokenizer.hpp       # Pure C++17 BPE tokenizer (ByteLevel & SentencePiece) interface
  PosixEngine.hpp     # POSIX mmap .lwq engine API & quantization dispatchers
prefill/
  Embedding.cu        # Vectorized FP32, Q8_0, and Q4_0/Q4_1 token embedding lookup
  RMSnorm.cu          # Warp-shuffle RMSNorm (FP32, FP16) + Fused RMSNorm-to-Q8 quantization
  Rope.cu             # Fused Q/K RoPE (GQA, interleaved & HuggingFace half-split)
  resuidal.cu         # Vectorized residual add + Fused Residual-Add + RMSNorm
  gemm.cu             # 64x64x32 shared/register-tiled W8A8, W4A8 (__dp4a), and W4A16 GEMM
  softmax.cu          # Warp-per-row & block-per-row numerically stable causal softmax
  flashattention.cu   # Tiled FlashAttention (Q/O in registers, causal + GQA, FP32/FP16)
  Swiglu.cu           # Vectorized SiLU*up + Fused Dual-Projection Q4 __dp4a SwiGLU
decode/
  Q4Gemv.cu           # Bandwidth-saturated warp-per-row Q4_0/Q4_1/Q8 __dp4a decode GEMV
  KVCache.cu          # Paged KV cache append kernels (FP16 & INT8 per-token-per-head KV)
  PagedAttention.cu   # Multi-warp GQA PagedAttention over FP16 / INT8 physical KV blocks
  FlashDecoding.cu    # 2-phase Split-KV FlashDecoding saturating GTX 1650's 14 SMs
  RadixCache.cpp      # Prefix matching, edge splitting, ref pinning, and LRU eviction
  sampler.cu          # Greedy argmax & zero-scratch 4-pass Radix Top-K + Top-P GPU sampler
posix/
  Tokenizer.cpp       # Zero-dependency C++ BPE encoder/decoder & ChatML/Llama3/Llama2 formatter
  PosixEngine.cu      # Full quantized Transformer runtime + POSIX open/mmap .lwq serialization
  lw_cli.cpp          # Standalone llama.cpp-style C++/CUDA CLI (-m, -p, -cnv, /cmd codes)
python/
  bindings.cpp        # pybind11 extension (_lw_engine) with NumPy & GIL-free CUDA bindings
  lw_hf.py            # Hugging Face quantizer -> self-contained .lwq v2 (weights + tokenizer)
lw.bat                # Windows Command Prompt wrapper (runs like llama-cli directly in cmd.exe)
tests/
  engine_e2e.cu       # End-to-end C++/CUDA prefill + RadixCache + FlashDecoding test
  test_posix_pybind.py# Python + NumPy + POSIX mmap + C++ BPE + lw_cli verification test
```

---

## 1. Build Instructions (WSL / Linux with CUDA + GTX 1650)

### Option A: Using `Makefile`
```bash
# Build static library, POSIX shared library (.so), lw_cli, pybind11 _lw_engine, and tests
make -j4

# Build and run all 16 unit, E2E, POSIX, and pybind11 tests on GTX 1650
make -j4 test

# Inspect Turing sm_75 register & shared memory usage (ptxas)
make ptxas
```

### Option B: Using `CMake` and `CTest`
```bash
cmake -B build_cmake
cmake --build build_cmake -j4
ctest --test-dir build_cmake --output-on-failure
```

Artifacts produced:
- `build/liblightweight_engine.a` & `build/liblightweight_engine.so` (or in `build_cmake/`)
- `bin/lw_cli` — native POSIX terminal CLI
- `bin/_lw_engine.cpython-*.so` — pybind11 Python extension module
- `bin/engine_e2e` & `bin/test_*` — standalone kernel tests

---

## 2. Quantize & Run Hugging Face Models in Your Terminal

Activate your Python environment (with `transformers`, `safetensors`, `huggingface_hub`, `torch`, `numpy`, and `pybind11` — e.g. `~/vllm-env`):

```bash
source ~/vllm-env/bin/activate
```

### Quantize a Hugging Face Model & Save to POSIX `.lwq`
Supports LLaMA, Qwen2 / Qwen2.5, SmolLM2, TinyLlama, and Mistral architectures (`q4_0`, `q4_1`, `q8_0`):

```bash
# Quantize Qwen2.5-0.5B-Instruct to INT4 (Q4_0) with INT8 KV cache and save .lwq
python3 python/lw_hf.py \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --quant q4_0 \
  --max-seq-len 1024 \
  --save qwen05b_q4.lwq \
  --quantize-only

# Or quantize SmolLM2-360M-Instruct to asymmetric INT4 (Q4_1) and immediately chat
python3 python/lw_hf.py \
  --model HuggingFaceTB/SmolLM2-360M-Instruct \
  --quant q4_1 \
  --save smollm_q4_1.lwq
```

### Run from a Saved POSIX `mmap` `.lwq` File (Fast Startup)
```bash
# Interactive terminal chat (streaming output + tok/s + RadixCache prefix hits)
python3 python/lw_hf.py \
  --model qwen05b_q4.lwq \
  --tokenizer Qwen/Qwen2.5-0.5B-Instruct

# Single-shot prompt in terminal
python3 python/lw_hf.py \
  --model qwen05b_q4.lwq \
  --tokenizer Qwen/Qwen2.5-0.5B-Instruct \
  --prompt "Explain CUDA warp shuffle reductions concisely." \
  --max-tokens 128 --temperature 0.7 --top-k 40 --top-p 0.9

# Benchmark prefill + decode tok/s
python3 python/lw_hf.py \
  --model qwen05b_q4.lwq \
  --tokenizer Qwen/Qwen2.5-0.5B-Instruct \
  --bench
```

### Run from Windows Command Prompt (`cmd.exe`) like `llama.cpp`
A root launcher [`lw.bat`](file:///E:/c++%20(cuda)/lightWeight_inference_engine/lw.bat) lets you quantize once and run pure C++/CUDA inference straight from Windows Command Prompt with zero Python required at runtime:

```bat
:: 1. Convert & quantize a Hugging Face model to self-contained .lwq (weights + BPE tokenizer)
lw quantize --model Qwen/Qwen2.5-0.5B-Instruct --quant q4_0 --save qwen05b_q4.lwq

:: 2. Run a text prompt in pure C++/CUDA (like llama-cli -m ... -p "...")
lw -m qwen05b_q4.lwq -p "Explain CUDA warps in 2 sentences." -n 128

:: 3. Interactive conversation mode in pure C++/CUDA (like llama-cli -m ... -cnv)
lw -m qwen05b_q4.lwq -cnv
```

### Run the Native POSIX C++ CLI in WSL (`bin/lw_cli`)
Zero Python overhead; loads `.lwq` (with embedded BPE tokenizer & chat template) directly via POSIX `open()` + `fstat()` + `mmap()`:

```bash
# Print model config, tokenizer & GPU VRAM footprint
./bin/lw_cli --model qwen05b_q4.lwq --info

# Benchmark tok/s directly in C++/CUDA
./bin/lw_cli --model qwen05b_q4.lwq --bench -n 64

# Run a plain-text prompt
./bin/lw_cli -m qwen05b_q4.lwq -p "Explain CUDA warps:" -n 128 -T 0.7

# Enter interactive conversation mode (with /cmd codes)
./bin/lw_cli -m qwen05b_q4.lwq -cnv
```

---

## 3. Terminal Command Codes (Inside Interactive REPL)

Both `python/lw_hf.py` and `./bin/lw_cli -cnv` (`lw -m ... -cnv`) accept interactive slash command codes:

| Command Code | Description | Supported In |
|---|---|---|
| `/help` | Print all available command codes | `lw_hf.py`, `lw_cli` |
| `/info` | Print model layers, hidden size, GQA heads, tokenizer, quant type | `lw_hf.py`, `lw_cli` |
| `/vram` / `/stats` | Print live GPU VRAM breakdown (weights, KV cache, scratch, free/total) | `lw_hf.py`, `lw_cli` |
| `/save <file.lwq>` | Export current quantized model + tokenizer to POSIX `.lwq` binary | `lw_hf.py` |
| `/bench [n]` | Benchmark prefill latency and decode tok/s for `n` tokens (default `32`) | `lw_hf.py`, `lw_cli` |
| `/temp <float>` | Update sampling temperature live (`0` = greedy argmax) | `lw_hf.py`, `lw_cli` |
| `/topk <int>` | Update Top-K sampling cutoff live | `lw_hf.py`, `lw_cli` |
| `/topp <float>` | Update Top-P nucleus probability cutoff live | `lw_hf.py`, `lw_cli` |
| `/max <int>` | Update max generated tokens per turn | `lw_hf.py`, `lw_cli` |
| `/seed <int>` | Update deterministic RNG seed | `lw_hf.py`, `lw_cli` |
| `/system <text>` | Set system prompt (or `/system clear` to reset) | `lw_hf.py`, `lw_cli` |
| `/tokens <ids>` | Generate directly from comma/space-separated raw token IDs | `lw_cli` |
| `/reset` | Clear conversation history and reset KV/RadixCache sequence lock | `lw_hf.py`, `lw_cli` |
| `/quit` / `/exit` | Exit interactive session | `lw_hf.py`, `lw_cli` |

---

## 4. Python `pybind11` API Quick Reference

```python
import sys
sys.path.insert(0, "bin")
import numpy as np
import _lw_engine as lw

# Quantize any 2D NumPy float32 weight matrix (cols multiple of 32) to INT4
W = np.random.randn(256, 512).astype(np.float32) * 0.1
A = np.random.randn(64, 512).astype(np.float32)

qdata, scales, mins = lw.quantize_q4(W, asym=False)   # Q4_0
C = lw.gemm_w4a8(A, qdata, scales, mins, asym=False)  # Turing __dp4a GEMM
y = lw.gemv_q4(A[0], qdata, scales, mins, asym=False) # Turing __dp4a GEMV

# Load a saved .lwq model directly via POSIX mmap and run generation
engine = lw.InferenceEngine.load_lwq("qwen05b_q4.lwq")
tokens, stats = engine.generate([1, 2, 3, 4], max_new_tokens=32, temperature=0.7)
print(stats.tokens_per_sec, engine.vram_stats().weights_mb)
```

---

## 5. Observed GTX 1650 (`sm_75`) Microbenchmark Highlights

Measured directly on **NVIDIA GeForce GTX 1650 (4096 MiB, `sm_75`)** with CUDA 13.5:
- **Prefill GEMM (`256x2048x2048`, `W4_0 x A8 __dp4a`)**: `0.80 ms` (**~2.70 TOPS**)
- **Decode GEMV (`4096x4096`, `Q4_0 x A8 __dp4a`)**: `0.056 ms` (**~169 GB/s effective bandwidth**, ~8x faster than W4A16)
- **FlashDecoding (`Split=8, Seq=1024, INT8 KV`)**: `0.065 ms` (`cos_sim = 1.0`)
- **FlashAttention Prefill (`GQA Causal FP32/FP16`)**: `0.34 ms` (`max_err = 3.2e-7` FP32)
