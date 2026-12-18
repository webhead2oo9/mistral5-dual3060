#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace mistral5 {

struct GpuQActBlock32 {
    int32_t even[4]; // 16 signed int8s (indices 0,2,4,...,30)
    int32_t odd[4];  // 16 signed int8s (indices 1,3,5,...,31)
    float   scale;   // 0.5f * (amax / 127.0f) -> folds E2M1*2 factor
};

#ifdef __CUDACC__

__device__ __forceinline__ float sys_ld_f32(const volatile float* p) {
    return *p;
}
__device__ __forceinline__ int32_t sys_ld_i32(const volatile int32_t* p) {
    return *p;
}
__device__ __forceinline__ uint32_t sys_ld_u32(const volatile uint32_t* p) {
    return *p;
}

__device__ __forceinline__ float ue8m0_to_f32_dev(uint8_t e8) {
    return (e8 == 0) ? 5.877471754111438e-39f : __uint_as_float((uint32_t)e8 << 23);
}

// Register-only E2M1 * 2 -> signed int8 {-12..+12}
__device__ __forceinline__ int32_t e2m1_nib_to_i8x2(uint32_t n) {
    uint32_t m = n & 7u;
    int32_t v = (int32_t)(((m < 4u ? 0x03020100u : 0x0C080604u) >> ((m & 3u) * 8u)) & 0xFFu);
    return (n & 8u) ? -v : v;
}

__device__ __forceinline__ float e2m1_nib_to_f32(uint32_t n) {
    return 0.5f * (float)e2m1_nib_to_i8x2(n);
}

// Decode 4 low nibbles (even positions) of 4 packed bytes into 4 packed signed int8s for __dp4a
__device__ __forceinline__ int32_t decode_4nib_even_i8(uint32_t word) {
    uint32_t r0 = (uint32_t)(e2m1_nib_to_i8x2((word >>  0) & 0xFu) & 0xFF);
    uint32_t r1 = (uint32_t)(e2m1_nib_to_i8x2((word >>  8) & 0xFu) & 0xFF);
    uint32_t r2 = (uint32_t)(e2m1_nib_to_i8x2((word >> 16) & 0xFu) & 0xFF);
    uint32_t r3 = (uint32_t)(e2m1_nib_to_i8x2((word >> 24) & 0xFu) & 0xFF);
    return (int32_t)(r0 | (r1 << 8) | (r2 << 16) | (r3 << 24));
}

__device__ __forceinline__ int32_t decode_4nib_odd_i8(uint32_t word) {
    return decode_4nib_even_i8(word >> 4);
}

// Warp-level quantization of 32 floats -> 1 GpuQActBlock32
__device__ __forceinline__ void quantize_block32_warp(const float* __restrict__ x32,
                                                      GpuQActBlock32* __restrict__ out,
                                                      int lane)
{
    float v = x32[lane];
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * inv);
    if (q > 127) q = 127; else if (q < -127) q = -127;
    // Gather even/odd across ALL 32 lanes unconditionally (Volta+ __shfl_sync must not diverge!)
    int b_even = __shfl_sync(0xFFFFFFFFu, q, (lane & 15) * 2);
    int b_odd  = __shfl_sync(0xFFFFFFFFu, q, (lane & 15) * 2 + 1);
    uint32_t be0 = (uint32_t)(b_even & 0xFF);
    uint32_t be1 = (uint32_t)(__shfl_down_sync(0xFFFFFFFFu, b_even, 1) & 0xFF);
    uint32_t be2 = (uint32_t)(__shfl_down_sync(0xFFFFFFFFu, b_even, 2) & 0xFF);
    uint32_t be3 = (uint32_t)(__shfl_down_sync(0xFFFFFFFFu, b_even, 3) & 0xFF);

    uint32_t bo0 = (uint32_t)(b_odd & 0xFF);
    uint32_t bo1 = (uint32_t)(__shfl_down_sync(0xFFFFFFFFu, b_odd, 1) & 0xFF);
    uint32_t bo2 = (uint32_t)(__shfl_down_sync(0xFFFFFFFFu, b_odd, 2) & 0xFF);
    uint32_t bo3 = (uint32_t)(__shfl_down_sync(0xFFFFFFFFu, b_odd, 3) & 0xFF);

    if ((lane & 3) == 0 && lane < 16) {
        int idx = lane >> 2;
        out->even[idx] = (int32_t)(be0 | (be1 << 8) | (be2 << 16) | (be3 << 24));
        out->odd[idx]  = (int32_t)(bo0 | (bo1 << 8) | (bo2 << 16) | (bo3 << 24));
    }
    if (lane == 0) {
        out->scale = 0.5f * (amax / 127.0f);
    }
}

// Warp-level DP4A OCP MXFP4 row dot product over nb blocks of 32
__device__ __forceinline__ float mxfp4_dot_dp4a_warp(
    const uint8_t* __restrict__ crow,
    const uint8_t* __restrict__ srow,
    const GpuQActBlock32* __restrict__ xq,
    int nb,
    int lane)
{
    float acc = 0.0f;
    for (int blk = lane; blk < nb; blk += 32) {
        uint4 v = reinterpret_cast<const uint4*>(crow)[blk];
        float sc = ue8m0_to_f32_dev(srow[blk]) * xq[blk].scale;
        int32_t dot = 0;
        dot = __dp4a(decode_4nib_even_i8(v.x), xq[blk].even[0], dot);
        dot = __dp4a(decode_4nib_odd_i8(v.x),  xq[blk].odd[0],  dot);
        dot = __dp4a(decode_4nib_even_i8(v.y), xq[blk].even[1], dot);
        dot = __dp4a(decode_4nib_odd_i8(v.y),  xq[blk].odd[1],  dot);
        dot = __dp4a(decode_4nib_even_i8(v.z), xq[blk].even[2], dot);
        dot = __dp4a(decode_4nib_odd_i8(v.z),  xq[blk].odd[2],  dot);
        dot = __dp4a(decode_4nib_even_i8(v.w), xq[blk].even[3], dot);
        dot = __dp4a(decode_4nib_odd_i8(v.w),  xq[blk].odd[3],  dot);
        acc += (float)dot * sc;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    return acc;
}

// Exact FP32-act FMA OCP MXFP4 row dot product over nb blocks of 32 (for bit-exact parity tests)
__device__ __forceinline__ float mxfp4_dot_f32_warp(
    const uint8_t* __restrict__ crow,
    const uint8_t* __restrict__ srow,
    const float* __restrict__ x,
    int nb,
    int lane)
{
    float acc = 0.0f;
    for (int blk = lane; blk < nb; blk += 32) {
        uint4 v = reinterpret_cast<const uint4*>(crow)[blk];
        float sc = ue8m0_to_f32_dev(srow[blk]);
        const float* xp = x + blk * 32;
        uint32_t words[4] = {v.x, v.y, v.z, v.w};
        float bsum = 0.0f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            uint32_t wd = words[w];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t b = (wd >> (j * 8)) & 0xFFu;
                bsum = fmaf(e2m1_nib_to_f32(b & 0xFu), xp[w * 8 + j * 2 + 0], bsum);
                bsum = fmaf(e2m1_nib_to_f32(b >> 4),   xp[w * 8 + j * 2 + 1], bsum);
            }
        }
        acc += bsum * sc;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    return acc;
}

// Multi-token (MC = 2..4) DP4A OCP MXFP4 row dot: loads & decodes weight nibbles ONCE for all MC tokens!
template <int MC>
__device__ __forceinline__ void mxfp4_dot_dp4a_multi_warp(
    const uint8_t* __restrict__ crow,
    const uint8_t* __restrict__ srow,
    const GpuQActBlock32* const xq_ptrs[MC],
    int nb,
    int lane,
    float out[MC])
{
    float acc[MC];
    #pragma unroll
    for (int c = 0; c < MC; ++c) acc[c] = 0.0f;

    for (int blk = lane; blk < nb; blk += 32) {
        uint4 v = reinterpret_cast<const uint4*>(crow)[blk];
        float wsc = ue8m0_to_f32_dev(srow[blk]);
        int32_t we0 = decode_4nib_even_i8(v.x), wo0 = decode_4nib_odd_i8(v.x);
        int32_t we1 = decode_4nib_even_i8(v.y), wo1 = decode_4nib_odd_i8(v.y);
        int32_t we2 = decode_4nib_even_i8(v.z), wo2 = decode_4nib_odd_i8(v.z);
        int32_t we3 = decode_4nib_even_i8(v.w), wo3 = decode_4nib_odd_i8(v.w);

        #pragma unroll
        for (int c = 0; c < MC; ++c) {
            const GpuQActBlock32& xb = xq_ptrs[c][blk];
            int32_t dot = 0;
            dot = __dp4a(we0, xb.even[0], dot); dot = __dp4a(wo0, xb.odd[0], dot);
            dot = __dp4a(we1, xb.even[1], dot); dot = __dp4a(wo1, xb.odd[1], dot);
            dot = __dp4a(we2, xb.even[2], dot); dot = __dp4a(wo2, xb.odd[2], dot);
            dot = __dp4a(we3, xb.even[3], dot); dot = __dp4a(wo3, xb.odd[3], dot);
            acc[c] = fmaf((float)dot, wsc * xb.scale, acc[c]);
        }
    }
    #pragma unroll
    for (int c = 0; c < MC; ++c) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc[c] += __shfl_down_sync(0xFFFFFFFFu, acc[c], off);
        out[c] = acc[c];
    }
}

// Multi-token (MC = 2..4) Exact FP32-act FMA OCP MXFP4 row dot: loads & decodes weight nibbles ONCE!
template <int MC>
__device__ __forceinline__ void mxfp4_dot_f32_multi_warp(
    const uint8_t* __restrict__ crow,
    const uint8_t* __restrict__ srow,
    const float* const x_ptrs[MC],
    int nb,
    int lane,
    float out[MC])
{
    float acc[MC];
    #pragma unroll
    for (int c = 0; c < MC; ++c) acc[c] = 0.0f;

    for (int blk = lane; blk < nb; blk += 32) {
        uint4 v = reinterpret_cast<const uint4*>(crow)[blk];
        float wsc = ue8m0_to_f32_dev(srow[blk]);
        uint32_t words[4] = {v.x, v.y, v.z, v.w};
        float bsum[MC];
        #pragma unroll
        for (int c = 0; c < MC; ++c) bsum[c] = 0.0f;

        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            uint32_t wd = words[w];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t b = (wd >> (j * 8)) & 0xFFu;
                float fe = e2m1_nib_to_f32(b & 0xFu);
                float fo = e2m1_nib_to_f32(b >> 4);
                int off = blk * 32 + w * 8 + j * 2;
                #pragma unroll
                for (int c = 0; c < MC; ++c) {
                    bsum[c] = fmaf(fe, x_ptrs[c][off + 0], bsum[c]);
                    bsum[c] = fmaf(fo, x_ptrs[c][off + 1], bsum[c]);
                }
            }
        }
        #pragma unroll
        for (int c = 0; c < MC; ++c) acc[c] = fmaf(bsum[c], wsc, acc[c]);
    }
    #pragma unroll
    for (int c = 0; c < MC; ++c) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc[c] += __shfl_down_sync(0xFFFFFFFFu, acc[c], off);
        out[c] = acc[c];
    }
}

#endif // __CUDACC__

} // namespace mistral5
