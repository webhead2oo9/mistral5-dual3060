cmake_minimum_required(VERSION 3.25)
cmake_policy(SET CMP0141 NEW)
set(CMAKE_MSVC_DEBUG_INFORMATION_FORMAT "" CACHE STRING "" FORCE)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES "86;89" CACHE STRING "CUDA archs")
endif()
project(mistral5 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(CUDAToolkit REQUIRED)

set(M5_CXX_FLAGS /O2 /W3 /EHsc /utf-8 /DNOMINMAX /DWIN32_LEAN_AND_MEAN /D_CRT_SECURE_NO_WARNINGS)
set(M5_CUDA_FLAGS -O3 --use_fast_math -lineinfo -Xcompiler=/O2,/EHsc,/utf-8,/Zc:preprocessor,/DNOMINMAX,/DWIN32_LEAN_AND_MEAN,/D_CRT_SECURE_NO_WARNINGS)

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
target_link_libraries(mistral5core PUBLIC CUDA::cudart CUDA::cublas ws2_32 winhttp windowscodecs ole32)
target_compile_options(mistral5core PUBLIC
    "$<$<COMPILE_LANGUAGE:CXX>:${M5_CXX_FLAGS}>"
    "$<$<COMPILE_LANGUAGE:CUDA>:${M5_CUDA_FLAGS}>"
)
# Enable AVX-512F/BW on cpu_moe.cpp (runtime CPUID selects AVX-512BW on Xeon W-2155 / Skylake-W vs VNNI on newer CPUs)
set_source_files_properties(src/cpu_moe.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")

add_executable(mistral5 src/main.cpp)
target_link_libraries(mistral5 PRIVATE mistral5core)
