cmake_minimum_required(VERSION 3.24)
project(titanverse LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_ARCHITECTURES OFF)

find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

# Target NVIDIA DGX Spark GB10 (Blackwell sm_121a) exclusively for maximum PTX optimization
set(TITANVERSE_CUDA_FLAGS
    -O3
    -gencode arch=compute_121a,code=sm_121a
    -lineinfo
    -Xcompiler=-O3,-march=native,-Wno-unknown-pragmas
)

set(TITANVERSE_CXX_FLAGS
    -O3
    -march=native
    -Wall
    -Wextra
    -Wno-unused-parameter
    -Wno-missing-field-initializers
)

add_library(titanverse_kernels STATIC
    src/kernels/quantize.cu
    src/kernels/gemv_nvfp4.cu
    src/kernels/gemv_fp8.cu
    src/kernels/gemv_bf16.cu
    src/kernels/moe_nvfp4.cu
    src/kernels/wide_residual.cu
    src/kernels/gdp.cu
    src/kernels/dsa.cu
    src/kernels/sampler.cu
    src/kernels/vision.cu
)
target_include_directories(titanverse_kernels PUBLIC
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/third_party
)
target_compile_options(titanverse_kernels PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:${TITANVERSE_CUDA_FLAGS}>
    $<$<COMPILE_LANGUAGE:CXX>:${TITANVERSE_CXX_FLAGS}>
)
target_link_libraries(titanverse_kernels PUBLIC CUDA::cudart CUDA::cublas CUDA::cublasLt)

add_library(titanverse_core STATIC
    src/core/config.cpp
    src/core/safetensors.cpp
    src/core/weights.cpp
    src/core/kv_cache.cpp
    src/tokenizer/tekken.cpp
    src/model/engine.cpp
    src/server/http_server.cpp
)
target_include_directories(titanverse_core PUBLIC
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/third_party
)
target_compile_options(titanverse_core PRIVATE ${TITANVERSE_CXX_FLAGS})
target_link_libraries(titanverse_core PUBLIC titanverse_kernels Threads::Threads)

add_executable(titanverse src/main.cpp)
target_link_libraries(titanverse PRIVATE titanverse_core)
target_compile_options(titanverse PRIVATE ${TITANVERSE_CXX_FLAGS})

add_executable(test_kernels tests/test_kernels.cu)
target_include_directories(test_kernels PRIVATE ${CMAKE_SOURCE_DIR}/include ${CMAKE_SOURCE_DIR}/third_party)
target_compile_options(test_kernels PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${TITANVERSE_CUDA_FLAGS}>)
target_link_libraries(test_kernels PRIVATE titanverse_kernels)
