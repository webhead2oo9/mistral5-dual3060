cmake_minimum_required(VERSION 3.25)
cmake_policy(SET CMP0141 NEW)
if(MSVC)
    set(CMAKE_MSVC_DEBUG_INFORMATION_FORMAT "" CACHE STRING "" FORCE)
endif()
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    if(WIN32)
        set(CMAKE_CUDA_ARCHITECTURES "86;89" CACHE STRING "CUDA archs")
    else()
        set(CMAKE_CUDA_ARCHITECTURES "86" CACHE STRING "CUDA archs (RTX 3060 Ampere)")
    endif()
endif()
project(mistral5 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)
if(NOT WIN32)
    find_package(CURL QUIET)
endif()

if(MSVC)
    set(M5_CXX_FLAGS /O2 /W3 /EHsc /utf-8 /DNOMINMAX /DWIN32_LEAN_AND_MEAN /D_CRT_SECURE_NO_WARNINGS)
    set(M5_CUDA_FLAGS -O3 --use_fast_math -lineinfo -Xcompiler=/O2,/EHsc,/utf-8,/Zc:preprocessor,/DNOMINMAX,/DWIN32_LEAN_AND_MEAN,/D_CRT_SECURE_NO_WARNINGS)
else()
    set(M5_CXX_FLAGS -O3 -Wall -Wextra -Wno-unused-parameter -pthread)
    set(M5_CUDA_FLAGS -O3 --use_fast_math -lineinfo -Xcompiler=-O3,-pthread)
endif()

add_library(mistral5core STATIC
    src/config.cpp
    src/safetensors.cpp
    src/tokenizer.cpp
    src/chat.cpp
    src/cpu_moe.cpp
    src/gpu1_worker.cu
    src/weights.cu
    src/kernels.cu
    src/sample.cu
    src/vision_io.cpp
    src/vision.cu
    src/engine.cu
    src/server.cpp
)
target_include_directories(mistral5core PUBLIC src)
target_link_libraries(mistral5core PUBLIC CUDA::cudart CUDA::cublas Threads::Threads)
if(WIN32)
    target_link_libraries(mistral5core PUBLIC ws2_32 winhttp windowscodecs ole32)
else()
    target_link_libraries(mistral5core PUBLIC ${CMAKE_DL_LIBS})
    if(CURL_FOUND)
        target_compile_definitions(mistral5core PRIVATE MISTRAL5_HAVE_CURL=1)
        target_link_libraries(mistral5core PRIVATE CURL::libcurl)
    endif()
endif()
target_compile_options(mistral5core PUBLIC
    "$<$<COMPILE_LANGUAGE:CXX>:${M5_CXX_FLAGS}>"
    "$<$<COMPILE_LANGUAGE:CUDA>:${M5_CUDA_FLAGS}>"
)

# Enable Skylake-W AVX-512F/CD/BW/DQ/VL on cpu_moe.cpp (NEVER enable -mavx512vnni globally;
# VNNI is isolated via __attribute__((target("avx512vnni"))) and selected at runtime via CPUID!)
if(MSVC)
    set_source_files_properties(src/cpu_moe.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
else()
    set_source_files_properties(src/cpu_moe.cpp PROPERTIES COMPILE_OPTIONS
        "-mavx512f;-mavx512cd;-mavx512bw;-mavx512dq;-mavx512vl;-mfma")
endif()

add_executable(mistral5 src/main.cpp)
target_link_libraries(mistral5 PRIVATE mistral5core)
