NVCC       ?= $(shell which nvcc 2>/dev/null || echo /usr/local/cuda/bin/nvcc)
CXX        ?= g++
CUDA_ARCH  ?= -arch=sm_75
INC_DIR    := -Iinclude
NVCC_FLAGS := -O3 -std=c++17 $(CUDA_ARCH) $(INC_DIR) -Xcompiler -fPIC,-Wall
CXX_FLAGS  := -O3 -std=c++17 $(INC_DIR) -fPIC -Wall -Wextra

# Auto-detect Python & pybind11 (prefers ~/vllm-env if present, else python3)
PYTHON     ?= $(shell [ -x "$(HOME)/vllm-env/bin/python" ] && echo "$(HOME)/vllm-env/bin/python" || which python3)
PY_INCS    := $(shell $(PYTHON) -m pybind11 --includes 2>/dev/null)
PY_EXT     := $(shell $(PYTHON) -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX') or '.so')" 2>/dev/null)
CUDA_LIB   := $(shell dirname $(shell dirname $(NVCC)))/lib64

BUILD_DIR  := build
BIN_DIR    := bin

PREFILL_CU := prefill/Embedding.cu \
              prefill/RMSnorm.cu \
              prefill/Rope.cu \
              prefill/resuidal.cu \
              prefill/gemm.cu \
              prefill/softmax.cu \
              prefill/flashattention.cu \
              prefill/Swiglu.cu

DECODE_CU  := decode/Q4Gemv.cu \
              decode/KVCache.cu \
              decode/PagedAttention.cu \
              decode/FlashDecoding.cu \
              decode/sampler.cu

POSIX_CU   := posix/PosixEngine.cu
POSIX_CPP  := posix/Tokenizer.cpp
DECODE_CPP := decode/RadixCache.cpp

LIB_OBJS   := $(patsubst %.cu,$(BUILD_DIR)/%.o,$(PREFILL_CU) $(DECODE_CU) $(POSIX_CU)) \
              $(patsubst %.cpp,$(BUILD_DIR)/%.o,$(DECODE_CPP) $(POSIX_CPP))
LIB_STATIC := $(BUILD_DIR)/liblightweight_engine.a
LIB_SHARED := $(BUILD_DIR)/liblightweight_engine.so
CLI_BIN    := $(BIN_DIR)/lw_cli
PY_MOD     := $(BIN_DIR)/_lw_engine$(PY_EXT)

UNIT_TESTS := $(BIN_DIR)/test_embedding \
              $(BIN_DIR)/test_rmsnorm \
              $(BIN_DIR)/test_rope \
              $(BIN_DIR)/test_residual \
              $(BIN_DIR)/test_gemm \
              $(BIN_DIR)/test_softmax \
              $(BIN_DIR)/test_flashattention \
              $(BIN_DIR)/test_swiglu \
              $(BIN_DIR)/test_q4gemv \
              $(BIN_DIR)/test_kvcache \
              $(BIN_DIR)/test_paged_attention \
              $(BIN_DIR)/test_flash_decoding \
              $(BIN_DIR)/test_radix_cache \
              $(BIN_DIR)/test_sampler

.PHONY: all lib shared cli pybind tests test ptxas clean

all: lib shared cli $(BIN_DIR)/engine_e2e tests pybind

lib: $(LIB_STATIC)
shared: $(LIB_SHARED)
cli: $(CLI_BIN)
tests: $(UNIT_TESTS)

pybind: $(if $(PY_INCS),$(PY_MOD),)
	@if [ -z "$(PY_INCS)" ]; then echo "[pybind] skipped (install pybind11 in $(PYTHON) to build _lw_engine)"; fi

$(BUILD_DIR)/%.o: %.cu include/common.cuh
	@mkdir -p $(dir $@)
	$(NVCC) $(NVCC_FLAGS) -DENGINE_LIB -c $< -o $@

$(BUILD_DIR)/posix/PosixEngine.o: posix/PosixEngine.cu include/common.cuh include/PosixEngine.hpp include/RadixCache.hpp include/Tokenizer.hpp
	@mkdir -p $(dir $@)
	$(NVCC) $(NVCC_FLAGS) -DENGINE_LIB -c $< -o $@

$(BUILD_DIR)/posix/Tokenizer.o: posix/Tokenizer.cpp include/Tokenizer.hpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXX_FLAGS) -DENGINE_LIB -c $< -o $@

$(BUILD_DIR)/%.o: %.cpp include/RadixCache.hpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXX_FLAGS) -DENGINE_LIB -c $< -o $@

$(LIB_STATIC): $(LIB_OBJS)
	@mkdir -p $(dir $@)
	ar rcs $@ $^

$(LIB_SHARED): $(LIB_OBJS)
	@mkdir -p $(dir $@)
	$(NVCC) $(CUDA_ARCH) -shared $^ -o $@

$(CLI_BIN): posix/lw_cli.cpp $(LIB_STATIC) include/PosixEngine.hpp
	@mkdir -p $(BIN_DIR)
	$(CXX) $(CXX_FLAGS) $< $(LIB_STATIC) -L$(CUDA_LIB) -lcudart -o $@

$(PY_MOD): python/bindings.cpp $(LIB_STATIC) include/PosixEngine.hpp
	@mkdir -p $(BIN_DIR)
	$(CXX) $(CXX_FLAGS) -shared $(PY_INCS) $< $(LIB_STATIC) -L$(CUDA_LIB) -lcudart -Wl,-rpath,$(CUDA_LIB) -o $@

$(BIN_DIR)/engine_e2e: tests/engine_e2e.cu $(LIB_STATIC) include/common.cuh include/RadixCache.hpp
	@mkdir -p $(BIN_DIR)
	$(NVCC) $(NVCC_FLAGS) $< $(LIB_STATIC) -o $@

$(BIN_DIR)/test_embedding: prefill/Embedding.cu include/common.cuh
	@mkdir -p $(BIN_DIR)
	$(NVCC) $(NVCC_FLAGS) $< -o $@

$(BIN_DIR)/test_rmsnorm: prefill/RMSnorm.cu include/common.cuh
	@mkdir -p $(BIN_DIR)
	$(NVCC) $(NVCC_FLAGS) $< -o $@

$(BIN_DIR)/test_rope: prefill/Rope.cu include/common.cuh
	@mkdir -p $(BIN_DIR)
	$(NVCC) $(NVCC_FLAGS) $< -o $@

$(BIN_DIR)/test_residual: prefill/resuidal.cu include/common.cuh
	@mkdir -p $(BIN_DIR)
	$(NVCC) $(NVCC_FLAGS) $< -o $@

$(BIN_DIR)/test_gemm: prefill/gemm.cu include/common.cuh
	@mkdir -p $(BIN_DIR)
	$(NVCC) $(NVCC_FLAGS) $< -o $@

$(BIN_DIR)/test_softmax: prefill/softmax.cu include/common.cuh
	@mkdir -p $(BIN_DIR)
	$(NVCC) $(NVCC_FLAGS) $< -o $@

$(BIN_DIR)/test_flashattention: prefill/flashattention.cu include/common.cuh
	@mkdir -p $(BIN_DIR)
	$(NVCC) $(NVCC_FLAGS) $< -o $@

$(BIN_DIR)/test_swiglu: prefill/Swiglu.cu include/common.cuh
	@mkdir -p $(BIN_DIR)
	$(NVCC) $(NVCC_FLAGS) $< -o $@

$(BIN_DIR)/test_q4gemv: decode/Q4Gemv.cu include/common.cuh
	@mkdir -p $(BIN_DIR)
	$(NVCC) $(NVCC_FLAGS) $< -o $@

$(BIN_DIR)/test_kvcache: decode/KVCache.cu include/common.cuh
	@mkdir -p $(BIN_DIR)
	$(NVCC) $(NVCC_FLAGS) $< -o $@

$(BIN_DIR)/test_paged_attention: decode/PagedAttention.cu include/common.cuh
	@mkdir -p $(BIN_DIR)
	$(NVCC) $(NVCC_FLAGS) $< -o $@

$(BIN_DIR)/test_flash_decoding: decode/FlashDecoding.cu include/common.cuh
	@mkdir -p $(BIN_DIR)
	$(NVCC) $(NVCC_FLAGS) $< -o $@

$(BIN_DIR)/test_radix_cache: decode/RadixCache.cpp include/RadixCache.hpp
	@mkdir -p $(BIN_DIR)
	$(CXX) $(CXX_FLAGS) $< -o $@

$(BIN_DIR)/test_sampler: decode/sampler.cu include/common.cuh
	@mkdir -p $(BIN_DIR)
	$(NVCC) $(NVCC_FLAGS) $< -o $@

test: all
	@set -e; \
	for t in $(UNIT_TESTS) $(BIN_DIR)/engine_e2e; do \
		echo ">>> Running $$t"; \
		./$$t; \
	done
	@if [ -n "$(PY_INCS)" ]; then \
		echo ">>> Running tests/test_posix_pybind.py"; \
		$(PYTHON) tests/test_posix_pybind.py; \
	fi

ptxas:
	$(NVCC) $(NVCC_FLAGS) -Xptxas -v -DENGINE_LIB -c prefill/gemm.cu -o /tmp/gemm_ptxas.o
	$(NVCC) $(NVCC_FLAGS) -Xptxas -v -DENGINE_LIB -c decode/Q4Gemv.cu -o /tmp/q4gemv_ptxas.o
	$(NVCC) $(NVCC_FLAGS) -Xptxas -v -DENGINE_LIB -c prefill/flashattention.cu -o /tmp/fa_ptxas.o
	$(NVCC) $(NVCC_FLAGS) -Xptxas -v -DENGINE_LIB -c decode/FlashDecoding.cu -o /tmp/fd_ptxas.o

clean:
	rm -rf $(BUILD_DIR) $(BIN_DIR) build_cmake
