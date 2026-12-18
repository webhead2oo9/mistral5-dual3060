#pragma once

#include "common.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#define CUDA_CHECK(call)                                                                                     \
    do {                                                                                                     \
        const cudaError_t cuda_err_ = (call);                                                                \
        if (cuda_err_ != cudaSuccess) {                                                                      \
            throw std::runtime_error(mistral5::strfmt("%s:%d: %s failed: %s", __FILE__, __LINE__, #call,     \
                                                      cudaGetErrorString(cuda_err_)));                       \
        }                                                                                                    \
    } while (0)

#define CUBLAS_CHECK(call)                                                                                   \
    do {                                                                                                     \
        const cublasStatus_t cb_err_ = (call);                                                               \
        if (cb_err_ != CUBLAS_STATUS_SUCCESS) {                                                              \
            throw std::runtime_error(mistral5::strfmt("%s:%d: %s failed: cublas status %d", __FILE__,        \
                                                      __LINE__, #call, (int)cb_err_));                       \
        }                                                                                                    \
    } while (0)
