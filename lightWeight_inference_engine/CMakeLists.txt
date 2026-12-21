cmake_minimum_required(VERSION 3.18)

# Ensure nvcc is discoverable if CUDA is installed in /usr/local/cuda (WSL/Linux)
if(NOT DEFINED CMAKE_CUDA_COMPILER AND EXISTS "/usr/local/cuda/bin/nvcc")
    set(CMAKE_CUDA_COMPILER "/usr/local/cuda/bin/nvcc")
endif()

project(lightWeight_inference_engine LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Target Turing architecture (NVIDIA GeForce GTX 1650 - TU117, sm_75)
set(CMAKE_CUDA_ARCHITECTURES 75)
find_package(CUDAToolkit REQUIRED)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(ENGINE_SOURCES
    prefill/Embedding.cu
    prefill/RMSnorm.cu
    prefill/Rope.cu
    prefill/resuidal.cu
    prefill/gemm.cu
    prefill/softmax.cu
    prefill/flashattention.cu
    prefill/Swiglu.cu
    decode/Q4Gemv.cu
    decode/KVCache.cu
    decode/PagedAttention.cu
    decode/FlashDecoding.cu
    decode/RadixCache.cpp
    decode/sampler.cu
    posix/Tokenizer.cpp
    posix/PosixEngine.cu
)

add_library(lightweight_engine STATIC ${ENGINE_SOURCES})
target_include_directories(lightweight_engine PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_definitions(lightweight_engine PRIVATE ENGINE_LIB)
target_compile_options(lightweight_engine PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3>
    $<$<COMPILE_LANGUAGE:CXX>:-O3>
)
target_link_libraries(lightweight_engine PUBLIC CUDA::cudart)

# POSIX Shared Library (.so) for dynamic linking / FFI
add_library(lightweight_engine_shared SHARED ${ENGINE_SOURCES})
set_target_properties(lightweight_engine_shared PROPERTIES OUTPUT_NAME lightweight_engine)
target_include_directories(lightweight_engine_shared PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_definitions(lightweight_engine_shared PRIVATE ENGINE_LIB)
target_compile_options(lightweight_engine_shared PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3>
    $<$<COMPILE_LANGUAGE:CXX>:-O3>
)
target_link_libraries(lightweight_engine_shared PUBLIC CUDA::cudart)

# Native POSIX Terminal CLI (mmap .lwq quantized models)
add_executable(lw_cli posix/lw_cli.cpp)
target_include_directories(lw_cli PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(lw_cli PRIVATE lightweight_engine)
target_compile_options(lw_cli PRIVATE -O3)

# End-to-end quantized inference pipeline test linking all modules
add_executable(engine_e2e tests/engine_e2e.cu)
target_link_libraries(engine_e2e PRIVATE lightweight_engine)
target_compile_options(engine_e2e PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3>)

enable_testing()
add_test(NAME engine_e2e COMMAND engine_e2e)

function(add_kernel_test target_name src_file)
    add_executable(${target_name} ${src_file})
    target_include_directories(${target_name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    if(src_file MATCHES "\\.cu$")
        target_compile_options(${target_name} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3>)
    else()
        target_compile_options(${target_name} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-O3>)
    endif()
    add_test(NAME ${target_name} COMMAND ${target_name})
endfunction()

add_kernel_test(test_embedding       prefill/Embedding.cu)
add_kernel_test(test_rmsnorm         prefill/RMSnorm.cu)
add_kernel_test(test_rope            prefill/Rope.cu)
add_kernel_test(test_residual        prefill/resuidal.cu)
add_kernel_test(test_gemm            prefill/gemm.cu)
add_kernel_test(test_softmax         prefill/softmax.cu)
add_kernel_test(test_flashattention  prefill/flashattention.cu)
add_kernel_test(test_swiglu          prefill/Swiglu.cu)
add_kernel_test(test_q4gemv          decode/Q4Gemv.cu)
add_kernel_test(test_kvcache         decode/KVCache.cu)
add_kernel_test(test_paged_attention decode/PagedAttention.cu)
add_kernel_test(test_flash_decoding  decode/FlashDecoding.cu)
add_kernel_test(test_radix_cache     decode/RadixCache.cpp)
add_kernel_test(test_sampler         decode/sampler.cu)

# Optional pybind11 Python extension module (_lw_engine)
if(NOT DEFINED Python3_EXECUTABLE AND EXISTS "$ENV{HOME}/vllm-env/bin/python")
    set(Python3_EXECUTABLE "$ENV{HOME}/vllm-env/bin/python")
endif()
find_package(Python3 COMPONENTS Interpreter Development.Module QUIET)
if(Python3_EXECUTABLE AND NOT DEFINED pybind11_DIR)
    execute_process(
        COMMAND ${Python3_EXECUTABLE} -m pybind11 --cmakedir
        OUTPUT_VARIABLE _PYBIND11_CMAKEDIR
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
    )
    if(_PYBIND11_CMAKEDIR)
        set(pybind11_DIR "${_PYBIND11_CMAKEDIR}")
    endif()
endif()
find_package(pybind11 CONFIG QUIET)
if(pybind11_FOUND)
    pybind11_add_module(_lw_engine NO_EXTRAS python/bindings.cpp)
    target_include_directories(_lw_engine PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(_lw_engine PRIVATE lightweight_engine)
    target_compile_options(_lw_engine PRIVATE -O3)
    set_target_properties(_lw_engine PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    )
    if(Python3_EXECUTABLE)
        add_test(
            NAME test_posix_pybind
            COMMAND ${CMAKE_COMMAND} -E env PYTHONPATH=${CMAKE_BINARY_DIR}
                    ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_posix_pybind.py
        )
    endif()
endif()
