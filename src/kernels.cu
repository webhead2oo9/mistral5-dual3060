#include "kernels.h"
#include "cuda_util.h"

#include <cmath>
#include <cfloat>

namespace mistral5 {

// ============================================================================
// 1. Dense Matrix-Vector & Small-Batch (T=1..4) Multiply
// ============================================================================
template <int NT>
__global__ void bf16_matvec_T_kernel(const __nv_bfloat16* __restrict__ W,
                                     const float* __restrict__ x,
                                     float* __restrict__ y,
                                     int rows, int cols)
{
    const int row  = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= rows) return;

    const __nv_bfloat16* wrow = W + (size_t)row * cols;
    const int vec_cols = cols >> 3; // 8 BF16s = 16 bytes (uint4)
    const uint4* wv = reinterpret_cast<const uint4*>(wrow);

    float acc[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    for (int i = lane; i < vec_cols; i += 32) {
        uint4 raw = wv[i];
        float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
        float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));

        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float4* xv = reinterpret_cast<const float4*>(x + (size_t)t * cols);
            float4 x0 = __ldg(&xv[i * 2 + 0]);
            float4 x1 = __ldg(&xv[i * 2 + 1]);
            acc[t] = fmaf(f0.x, x0.x, acc[t]); acc[t] = fmaf(f0.y, x0.y, acc[t]);
            acc[t] = fmaf(f1.x, x0.z, acc[t]); acc[t] = fmaf(f1.y, x0.w, acc[t]);
            acc[t] = fmaf(f2.x, x1.x, acc[t]); acc[t] = fmaf(f2.y, x1.y, acc[t]);
            acc[t] = fmaf(f3.x, x1.z, acc[t]); acc[t] = fmaf(f3.y, x1.w, acc[t]);
        }
    }
    for (int c = (vec_cols << 3) + lane; c < cols; c += 32) {
        float wf = __bfloat162float(wrow[c]);
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            acc[t] = fmaf(wf, x[(size_t)t * cols + c], acc[t]);
        }
    }
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc[t] += __shfl_down_sync(0xFFFFFFFFu, acc[t], off);
        if (lane == 0) y[(size_t)t * rows + row] = acc[t];
    }
}

template <int NT>
__global__ void bf16_matvec_smallrow_T_kernel(const __nv_bfloat16* __restrict__ W,
                                              const float* __restrict__ x,
                                              float* __restrict__ y,
                                              int rows, int cols)
{
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid  = threadIdx.x; // 0..127
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const __nv_bfloat16* wrow = W + (size_t)row * cols;
    const int vec_cols = cols >> 3;
    const uint4* wv = reinterpret_cast<const uint4*>(wrow);

    float acc[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    for (int i = tid; i < vec_cols; i += 128) {
        uint4 raw = wv[i];
        float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
        float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float4* xv = reinterpret_cast<const float4*>(x + (size_t)t * cols);
            float4 x0 = __ldg(&xv[i * 2 + 0]);
            float4 x1 = __ldg(&xv[i * 2 + 1]);
            acc[t] = fmaf(f0.x, x0.x, acc[t]); acc[t] = fmaf(f0.y, x0.y, acc[t]);
            acc[t] = fmaf(f1.x, x0.z, acc[t]); acc[t] = fmaf(f1.y, x0.w, acc[t]);
            acc[t] = fmaf(f2.x, x1.x, acc[t]); acc[t] = fmaf(f2.y, x1.y, acc[t]);
            acc[t] = fmaf(f3.x, x1.z, acc[t]); acc[t] = fmaf(f3.y, x1.w, acc[t]);
        }
    }
    __shared__ float s_w[NT][4];
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc[t] += __shfl_down_sync(0xFFFFFFFFu, acc[t], off);
        if (lane == 0) s_w[t][wid] = acc[t];
    }
    __syncthreads();
    if (tid < NT) {
        y[(size_t)tid * rows + row] = s_w[tid][0] + s_w[tid][1] + s_w[tid][2] + s_w[tid][3];
    }
}

// Quantize float x[T * cols] -> DenseQ8Act32[T * (cols/32)] (1 warp per 32-element block)
__global__ void quant_dense_act_kernel(const float* __restrict__ x,
                                       DenseQ8Act32* __restrict__ out,
                                       int n_blocks32)
{
    const int b = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (b >= n_blocks32) return;
    float v = x[b * 32 + lane];
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * inv);
    if (q > 127) q = 127; else if (q < -127) q = -127;
    uint32_t b0 = (uint32_t)(q & 0xFF);
    uint32_t b1 = (uint32_t)(__shfl_down_sync(0xFFFFFFFFu, q, 1) & 0xFF);
    uint32_t b2 = (uint32_t)(__shfl_down_sync(0xFFFFFFFFu, q, 2) & 0xFF);
    uint32_t b3 = (uint32_t)(__shfl_down_sync(0xFFFFFFFFu, q, 3) & 0xFF);
    if ((lane & 3) == 0) {
        out[b].q[lane >> 2] = (int32_t)(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
    }
    if (lane == 0) out[b].scale = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
}

void launch_quant_dense_act(const float* x, DenseQ8Act32* xq, int cols, cudaStream_t s, int T) {
    int nb = T * (cols >> 5);
    quant_dense_act_kernel<<<(nb + 3) / 4, 128, 0, s>>>(x, xq, nb);
}

// DP4A Q8S matvec for T=1..4: reads each weight block ONCE, computes NT tokens in registers!
template <int NT>
__global__ void q8s_dp4a_matvec_T_kernel(const int8_t* __restrict__ W,
                                         const __half* __restrict__ S,
                                         const DenseQ8Act32* __restrict__ xq,
                                         float* __restrict__ y,
                                         int rows, int cols)
{
    const int row  = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= rows) return;

    const int n_blocks32 = cols >> 5;
    const int8_t* wrow = W + (size_t)row * cols;
    const __half* srow = S + (size_t)row * n_blocks32;

    float acc[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    for (int blk = lane; blk < n_blocks32; blk += 32) {
        const int base = blk << 5;
        const int4 w0 = *reinterpret_cast<const int4*>(wrow + base);
        const int4 w1 = *reinterpret_cast<const int4*>(wrow + base + 16);
        const float ws = __half2float(srow[blk]);

        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const DenseQ8Act32& xb = xq[(size_t)t * n_blocks32 + blk];
            int32_t dot = 0;
            dot = __dp4a(w0.x, xb.q[0], dot);
            dot = __dp4a(w0.y, xb.q[1], dot);
            dot = __dp4a(w0.z, xb.q[2], dot);
            dot = __dp4a(w0.w, xb.q[3], dot);
            dot = __dp4a(w1.x, xb.q[4], dot);
            dot = __dp4a(w1.y, xb.q[5], dot);
            dot = __dp4a(w1.z, xb.q[6], dot);
            dot = __dp4a(w1.w, xb.q[7], dot);
            acc[t] = fmaf((float)dot, ws * xb.scale, acc[t]);
        }
    }
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc[t] += __shfl_down_sync(0xFFFFFFFFu, acc[t], off);
        if (lane == 0) y[(size_t)t * rows + row] = acc[t];
    }
}

template <int NT>
__global__ void q8s_dp4a_matvec_smallrow_T_kernel(const int8_t* __restrict__ W,
                                                  const __half* __restrict__ S,
                                                  const DenseQ8Act32* __restrict__ xq,
                                                  float* __restrict__ y,
                                                  int rows, int cols)
{
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid  = threadIdx.x; // 0..127
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const int n_blocks32 = cols >> 5;
    const int8_t* wrow = W + (size_t)row * cols;
    const __half* srow = S + (size_t)row * n_blocks32;

    float acc[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    for (int blk = tid; blk < n_blocks32; blk += 128) {
        const int base = blk << 5;
        const int4 w0 = *reinterpret_cast<const int4*>(wrow + base);
        const int4 w1 = *reinterpret_cast<const int4*>(wrow + base + 16);
        const float ws = __half2float(srow[blk]);

        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const DenseQ8Act32& xb = xq[(size_t)t * n_blocks32 + blk];
            int32_t dot = 0;
            dot = __dp4a(w0.x, xb.q[0], dot);
            dot = __dp4a(w0.y, xb.q[1], dot);
            dot = __dp4a(w0.z, xb.q[2], dot);
            dot = __dp4a(w0.w, xb.q[3], dot);
            dot = __dp4a(w1.x, xb.q[4], dot);
            dot = __dp4a(w1.y, xb.q[5], dot);
            dot = __dp4a(w1.z, xb.q[6], dot);
            dot = __dp4a(w1.w, xb.q[7], dot);
            acc[t] = fmaf((float)dot, ws * xb.scale, acc[t]);
        }
    }
    __shared__ float s_w[NT][4];
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc[t] += __shfl_down_sync(0xFFFFFFFFu, acc[t], off);
        if (lane == 0) s_w[t][wid] = acc[t];
    }
    __syncthreads();
    if (tid < NT) {
        y[(size_t)tid * rows + row] = s_w[tid][0] + s_w[tid][1] + s_w[tid][2] + s_w[tid][3];
    }
}

// Fallback Q8S F32-act kernel when no d_xq_scratch is provided
template <int NT>
__global__ void q8s_matvec_T_kernel(const int8_t* __restrict__ W,
                                    const __half* __restrict__ S,
                                    const float* __restrict__ x,
                                    float* __restrict__ y,
                                    int rows, int cols)
{
    const int row  = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= rows) return;

    const int n_blocks32 = cols >> 5;
    const int8_t* wrow = W + (size_t)row * cols;
    const __half* srow = S + (size_t)row * n_blocks32;

    float acc[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    for (int blk = lane; blk < n_blocks32; blk += 32) {
        const int base = blk << 5;
        const int4 w0 = *reinterpret_cast<const int4*>(wrow + base);
        const int4 w1 = *reinterpret_cast<const int4*>(wrow + base + 16);
        const float sc = __half2float(srow[blk]);
        const int8_t* p0 = reinterpret_cast<const int8_t*>(&w0);
        const int8_t* p1 = reinterpret_cast<const int8_t*>(&w1);

        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float4* xv = reinterpret_cast<const float4*>(x + (size_t)t * cols + base);
            float4 x0 = __ldg(&xv[0]), x1 = __ldg(&xv[1]), x2 = __ldg(&xv[2]), x3 = __ldg(&xv[3]);
            float4 x4 = __ldg(&xv[4]), x5 = __ldg(&xv[5]), x6 = __ldg(&xv[6]), x7 = __ldg(&xv[7]);
            float bsum = 0.0f;
            bsum = fmaf((float)p0[ 0], x0.x, bsum); bsum = fmaf((float)p0[ 1], x0.y, bsum);
            bsum = fmaf((float)p0[ 2], x0.z, bsum); bsum = fmaf((float)p0[ 3], x0.w, bsum);
            bsum = fmaf((float)p0[ 4], x1.x, bsum); bsum = fmaf((float)p0[ 5], x1.y, bsum);
            bsum = fmaf((float)p0[ 6], x1.z, bsum); bsum = fmaf((float)p0[ 7], x1.w, bsum);
            bsum = fmaf((float)p0[ 8], x2.x, bsum); bsum = fmaf((float)p0[ 9], x2.y, bsum);
            bsum = fmaf((float)p0[10], x2.z, bsum); bsum = fmaf((float)p0[11], x2.w, bsum);
            bsum = fmaf((float)p0[12], x3.x, bsum); bsum = fmaf((float)p0[13], x3.y, bsum);
            bsum = fmaf((float)p0[14], x3.z, bsum); bsum = fmaf((float)p0[15], x3.w, bsum);
            bsum = fmaf((float)p1[ 0], x4.x, bsum); bsum = fmaf((float)p1[ 1], x4.y, bsum);
            bsum = fmaf((float)p1[ 2], x4.z, bsum); bsum = fmaf((float)p1[ 3], x4.w, bsum);
            bsum = fmaf((float)p1[ 4], x5.x, bsum); bsum = fmaf((float)p1[ 5], x5.y, bsum);
            bsum = fmaf((float)p1[ 6], x5.z, bsum); bsum = fmaf((float)p1[ 7], x5.w, bsum);
            bsum = fmaf((float)p1[ 8], x6.x, bsum); bsum = fmaf((float)p1[ 9], x6.y, bsum);
            bsum = fmaf((float)p1[10], x6.z, bsum); bsum = fmaf((float)p1[11], x6.w, bsum);
            bsum = fmaf((float)p1[12], x7.x, bsum); bsum = fmaf((float)p1[13], x7.y, bsum);
            bsum = fmaf((float)p1[14], x7.z, bsum); bsum = fmaf((float)p1[15], x7.w, bsum);
            acc[t] = fmaf(bsum, sc, acc[t]);
        }
    }
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc[t] += __shfl_down_sync(0xFFFFFFFFu, acc[t], off);
        if (lane == 0) y[(size_t)t * rows + row] = acc[t];
    }
}

template <int NT>
static void dispatch_matvec_T(const DenseMat& W, const float* x, float* y, int out_rows,
                              cudaStream_t s, DenseQ8Act32* d_xq_scratch, bool prequantized_xq)
{
    if (W.is_q8()) {
        if (d_xq_scratch) {
            if (!prequantized_xq) launch_quant_dense_act(x, d_xq_scratch, W.cols, s, NT);
            if (out_rows <= 1024) {
                q8s_dp4a_matvec_smallrow_T_kernel<NT><<<out_rows, 128, 0, s>>>(W.q8, W.scales, d_xq_scratch, y, out_rows, W.cols);
            } else {
                constexpr int warps_per_blk = 4;
                int grid = (out_rows + warps_per_blk - 1) / warps_per_blk;
                q8s_dp4a_matvec_T_kernel<NT><<<grid, warps_per_blk * 32, 0, s>>>(W.q8, W.scales, d_xq_scratch, y, out_rows, W.cols);
            }
        } else {
            constexpr int warps_per_blk = 4;
            int grid = (out_rows + warps_per_blk - 1) / warps_per_blk;
            q8s_matvec_T_kernel<NT><<<grid, warps_per_blk * 32, 0, s>>>(W.q8, W.scales, x, y, out_rows, W.cols);
        }
    } else {
        if (out_rows <= 1024 && (W.cols % 8 == 0)) {
            bf16_matvec_smallrow_T_kernel<NT><<<out_rows, 128, 0, s>>>(W.bf16, x, y, out_rows, W.cols);
        } else {
            constexpr int warps_per_blk = 4;
            int grid = (out_rows + warps_per_blk - 1) / warps_per_blk;
            bf16_matvec_T_kernel<NT><<<grid, warps_per_blk * 32, 0, s>>>(W.bf16, x, y, out_rows, W.cols);
        }
    }
}

void launch_bf16_matvec_T(const DenseMat& W, const float* x, float* y, int T, cudaStream_t s,
                          DenseQ8Act32* d_xq_scratch, bool prequantized_xq, int row_limit)
{
    int out_rows = (row_limit > 0 && row_limit < W.rows) ? row_limit : W.rows;
    switch (T) {
        case 1: dispatch_matvec_T<1>(W, x, y, out_rows, s, d_xq_scratch, prequantized_xq); break;
        case 2: dispatch_matvec_T<2>(W, x, y, out_rows, s, d_xq_scratch, prequantized_xq); break;
        case 3: dispatch_matvec_T<3>(W, x, y, out_rows, s, d_xq_scratch, prequantized_xq); break;
        case 4: dispatch_matvec_T<4>(W, x, y, out_rows, s, d_xq_scratch, prequantized_xq); break;
        default: {
            const size_t nb_col = (size_t)(W.cols >> 5);
            for (int t = 0; t < T; ) {
                int rem = T - t;
                int sub = (rem >= 4) ? 4 : rem;
                const float* xt = x + (size_t)t * W.cols;
                float*       yt = y + (size_t)t * out_rows;
                DenseQ8Act32* xqt = (d_xq_scratch && prequantized_xq) ? (d_xq_scratch + (size_t)t * nb_col) : d_xq_scratch;
                switch (sub) {
                    case 4: dispatch_matvec_T<4>(W, xt, yt, out_rows, s, xqt, prequantized_xq); break;
                    case 3: dispatch_matvec_T<3>(W, xt, yt, out_rows, s, xqt, prequantized_xq); break;
                    case 2: dispatch_matvec_T<2>(W, xt, yt, out_rows, s, xqt, prequantized_xq); break;
                    default: dispatch_matvec_T<1>(W, xt, yt, out_rows, s, xqt, prequantized_xq); break;
                }
                t += sub;
            }
            break;
        }
    }
}

void launch_bf16_matvec(const DenseMat& W, const float* x, float* y, cudaStream_t s,
                        DenseQ8Act32* d_xq_scratch, bool prequantized_xq, int row_limit)
{
    launch_bf16_matvec_T(W, x, y, 1, s, d_xq_scratch, prequantized_xq, row_limit);
}

// ============================================================================
// 2. Wide Residual (3 FP32 Streams, [T, 3, dim]) & Norms
// ============================================================================
__device__ __forceinline__ float dev_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float dev_silu(float x) {
    return x * dev_sigmoid(x);
}

__device__ __forceinline__ float dev_softplus(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

__global__ void wr_init_kernel(const uint16_t* emb_bf16, float* R, int dim) {
    int t = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dim) return;
    uint32_t u = (uint32_t)emb_bf16[(size_t)t * dim + i] << 16;
    float v = __uint_as_float(u);
    float* Rt = R + (size_t)t * 3 * dim;
    Rt[0 * dim + i] = v;
    Rt[1 * dim + i] = v;
    Rt[2 * dim + i] = v;
}

void launch_wr_init(const uint16_t* d_emb_bf16, float* d_R, int dim, cudaStream_t s, int T) {
    dim3 g((dim + 255) / 256, T);
    wr_init_kernel<<<g, 256, 0, s>>>(d_emb_bf16, d_R, dim);
}

__global__ void wr_read_rmsnorm_kernel(const float* __restrict__ R,
                                       const float* __restrict__ read_logit,
                                       const float* __restrict__ norm_w,
                                       float* __restrict__ out,
                                       int dim, float eps)
{
    const int t = blockIdx.y;
    const float* Rt = R + (size_t)t * 3 * dim;
    float* out_t    = out + (size_t)t * dim;

    __shared__ float s_sum[32];
    const float w0 = dev_sigmoid(read_logit[0]);
    const float w1 = dev_sigmoid(read_logit[1]);
    const float w2 = dev_sigmoid(read_logit[2]);

    float sq = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = w0 * Rt[0 * dim + i] + w1 * Rt[1 * dim + i] + w2 * Rt[2 * dim + i];
        out_t[i] = v;
        sq += v * v;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) s_sum[wid] = sq;
    __syncthreads();
    if (wid == 0) {
        float total = (lane < (blockDim.x >> 5)) ? s_sum[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) total += __shfl_down_sync(0xFFFFFFFFu, total, off);
        if (lane == 0) s_sum[0] = rsqrtf(total / (float)dim + eps);
    }
    __syncthreads();
    float inv = s_sum[0];
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        out_t[i] = out_t[i] * inv * norm_w[i];
    }
}

void launch_wr_read_rmsnorm(const float* d_R, const float* d_read_logit, const float* d_norm_w,
                            float* d_out, int dim, float eps, cudaStream_t s, int T)
{
    dim3 g(1, T);
    wr_read_rmsnorm_kernel<<<g, 256, 0, s>>>(d_R, d_read_logit, d_norm_w, d_out, dim, eps);
}

__global__ void wr_write_kernel(float* __restrict__ R,
                                const float* __restrict__ u,
                                const float* __restrict__ write_logit,
                                const float* __restrict__ retain_logit,
                                int dim, float max_forget)
{
    int t = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dim) return;
    float* Rt = R + (size_t)t * 3 * dim;
    float ui  = u[(size_t)t * dim + i];
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        float gamma = 1.0f - max_forget * dev_sigmoid(-retain_logit[k]);
        float wr = 2.0f * dev_sigmoid(write_logit[k]);
        Rt[k * dim + i] = gamma * Rt[k * dim + i] + wr * ui;
    }
}

void launch_wr_write(float* d_R, const float* d_u, const float* d_write_logit,
                     const float* d_retain_logit, int dim, float max_forget, cudaStream_t s, int T)
{
    dim3 g((dim + 255) / 256, T);
    wr_write_kernel<<<g, 256, 0, s>>>(d_R, d_u, d_write_logit, d_retain_logit, dim, max_forget);
}

__global__ void rmsnorm_kernel(const float* __restrict__ x, const float* __restrict__ w,
                               float* __restrict__ out, int dim, float eps)
{
    const int t = blockIdx.y;
    const float* xt = x + (size_t)t * dim;
    float* out_t    = out + (size_t)t * dim;

    __shared__ float s_sum[32];
    float sq = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = xt[i];
        sq += v * v;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) s_sum[wid] = sq;
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < (blockDim.x >> 5)) ? s_sum[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) tot += __shfl_down_sync(0xFFFFFFFFu, tot, off);
        if (lane == 0) s_sum[0] = rsqrtf(tot / (float)dim + eps);
    }
    __syncthreads();
    float inv = s_sum[0];
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        out_t[i] = xt[i] * inv * w[i];
    }
}

void launch_rmsnorm(const float* x, const float* w, float* out, int dim, float eps, cudaStream_t s, int T) {
    dim3 g(1, T);
    rmsnorm_kernel<<<g, 256, 0, s>>>(x, w, out, dim, eps);
}

__global__ void layernorm_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                 const float* __restrict__ b, float* __restrict__ out,
                                 int dim, float eps)
{
    const int t = blockIdx.y;
    const float* xt = x + (size_t)t * dim;
    float* out_t    = out + (size_t)t * dim;

    __shared__ float s_m[32], s_v[32];
    float sum = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) sum += xt[i];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xFFFFFFFFu, sum, off);
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) s_m[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < (blockDim.x >> 5)) ? s_m[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) tot += __shfl_down_sync(0xFFFFFFFFu, tot, off);
        if (lane == 0) s_m[0] = tot / (float)dim;
    }
    __syncthreads();
    float mean = s_m[0];
    float var = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float d = xt[i] - mean;
        var += d * d;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) var += __shfl_down_sync(0xFFFFFFFFu, var, off);
    if (lane == 0) s_v[wid] = var;
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < (blockDim.x >> 5)) ? s_v[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) tot += __shfl_down_sync(0xFFFFFFFFu, tot, off);
        if (lane == 0) s_v[0] = rsqrtf(tot / (float)dim + eps);
    }
    __syncthreads();
    float inv = s_v[0];
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        out_t[i] = (xt[i] - mean) * inv * w[i] + b[i];
    }
}

void launch_layernorm(const float* x, const float* w, const float* b, float* out,
                      int dim, float eps, cudaStream_t s, int T)
{
    dim3 g(1, T);
    layernorm_kernel<<<g, 256, 0, s>>>(x, w, b, out, dim, eps);
}

__global__ void clamped_sqrelu_kernel(float* x, int n, float clamp_val) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = x[i];
    if (clamp_val > 0.0f) v = clamp_val * tanhf(v / clamp_val);
    x[i] = (v > 0.0f) ? (v * v) : 0.0f;
}

void launch_clamped_sqrelu(float* x, int n, float clamp_val, cudaStream_t s) {
    clamped_sqrelu_kernel<<<(n + 255) / 256, 256, 0, s>>>(x, n, clamp_val);
}

__global__ void vec_add_kernel(const float* a, const float* b, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}

void launch_vec_add(const float* a, const float* b, float* out, int n, cudaStream_t s) {
    vec_add_kernel<<<(n + 255) / 256, 256, 0, s>>>(a, b, out, n);
}

__global__ void bf16_to_f32_kernel(const uint16_t* src, float* dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __uint_as_float((uint32_t)src[i] << 16);
}

void launch_bf16_to_f32(const uint16_t* src, float* dst, int n, cudaStream_t s) {
    bf16_to_f32_kernel<<<(n + 255) / 256, 256, 0, s>>>(src, dst, n);
}

// ============================================================================
// 3. Gated DeltaProduct (GDP) — T=1 fast path & T=2..4 with Rollback Snapshots
// ============================================================================
// conv_hist layout: [k-1, channels] (oldest..newest)
// cw layout:        [channels, k]   (oldest..newest)
__global__ void gdp_conv1d_silu_T_kernel(float* __restrict__ hist,
                                         float* __restrict__ snap_base,
                                         size_t snap_stride,
                                         const float* x_in,
                                         const float* __restrict__ cw,
                                         float* x_out,
                                         int channels, int k, int T)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const float* w = cw + (size_t)c * k;

    float h[4];
    for (int j = 0; j < k - 1; ++j) h[j] = hist[(size_t)j * channels + c];

    for (int t = 0; t < T; ++t) {
        float s = 0.0f;
        for (int j = 0; j < k - 1; ++j) s += w[j] * h[j];
        float xn = x_in[(size_t)t * channels + c];
        s += w[k - 1] * xn;
        x_out[(size_t)t * channels + c] = dev_silu(s);

        for (int j = 0; j < k - 2; ++j) h[j] = h[j + 1];
        h[k - 2] = xn;

        if (snap_base && t < T - 1) {
            float* sp = snap_base + (size_t)t * snap_stride;
            for (int j = 0; j < k - 1; ++j) sp[(size_t)j * channels + c] = h[j];
        }
    }
    for (int j = 0; j < k - 1; ++j) hist[(size_t)j * channels + c] = h[j];
}

__global__ void gdp_conv1d_silu_k4_kernel(float* __restrict__ hist,
                                          float* __restrict__ snap_base,
                                          size_t snap_stride,
                                          const float* x_in,
                                          const float* __restrict__ cw,
                                          float* x_out,
                                          int channels, int T)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const float* w = cw + (size_t)c * 4;
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    float h0 = hist[(size_t)0 * channels + c];
    float h1 = hist[(size_t)1 * channels + c];
    float h2 = hist[(size_t)2 * channels + c];

    int t = 0;
    if (!snap_base) {
        // 4x unrolled loads for 4x memory-level parallelism (no serial load-use stalls across T!)
        for (; t + 3 < T; t += 4) {
            const size_t i0 = (size_t)(t + 0) * channels + c;
            const size_t i1 = i0 + channels;
            const size_t i2 = i1 + channels;
            const size_t i3 = i2 + channels;
            const float x0 = x_in[i0];
            const float x1 = x_in[i1];
            const float x2 = x_in[i2];
            const float x3 = x_in[i3];
            const float s0 = fmaf(w3, x0, fmaf(w2, h2, fmaf(w1, h1, w0 * h0)));
            const float s1 = fmaf(w3, x1, fmaf(w2, x0, fmaf(w1, h2, w0 * h1)));
            const float s2 = fmaf(w3, x2, fmaf(w2, x1, fmaf(w1, x0, w0 * h2)));
            const float s3 = fmaf(w3, x3, fmaf(w2, x2, fmaf(w1, x1, w0 * x0)));
            x_out[i0] = dev_silu(s0);
            x_out[i1] = dev_silu(s1);
            x_out[i2] = dev_silu(s2);
            x_out[i3] = dev_silu(s3);
            h0 = x1;
            h1 = x2;
            h2 = x3;
        }
    }
    for (; t < T; ++t) {
        const size_t idx = (size_t)t * channels + c;
        const float xn = x_in[idx];
        const float s  = fmaf(w3, xn, fmaf(w2, h2, fmaf(w1, h1, w0 * h0)));
        x_out[idx] = dev_silu(s);
        h0 = h1;
        h1 = h2;
        h2 = xn;
        if (snap_base && t < T - 1) {
            float* sp = snap_base + (size_t)t * snap_stride;
            sp[(size_t)0 * channels + c] = h0;
            sp[(size_t)1 * channels + c] = h1;
            sp[(size_t)2 * channels + c] = h2;
        }
    }
    hist[(size_t)0 * channels + c] = h0;
    hist[(size_t)1 * channels + c] = h1;
    hist[(size_t)2 * channels + c] = h2;
}

void launch_gdp_conv1d_silu(float* conv_hist, const float* x_in, const float* cw, float* x_out,
                            int channels, int k, cudaStream_t s,
                            int T, float* conv_snap_base, size_t snap_stride)
{
    if (k == 4) {
        constexpr int kBlk = 64;
        gdp_conv1d_silu_k4_kernel<<<(channels + kBlk - 1) / kBlk, kBlk, 0, s>>>(
            conv_hist, conv_snap_base, snap_stride, x_in, cw, x_out, channels, T);
        return;
    }
    gdp_conv1d_silu_T_kernel<<<(channels + 255) / 256, 256, 0, s>>>(
        conv_hist, conv_snap_base, snap_stride, x_in, cw, x_out, channels, k, T);
}

// L2 norm q [T, qk_heads, qk_dim] (scaled by 1/sqrt(qk_dim)) and k [T, qk_heads * nh, qk_dim]
__global__ void gdp_l2norm_qk_kernel(float* __restrict__ q, float* __restrict__ k,
                                     int qk_heads, int qk_dim, int nh)
{
    int t   = blockIdx.y;
    int idx = blockIdx.x; // 0..qk_heads-1 -> q; qk_heads..qk_heads*(1+nh)-1 -> k
    bool is_q = (idx < qk_heads);
    float* ptr = is_q
        ? (q + (size_t)t * qk_heads * qk_dim + (size_t)idx * qk_dim)
        : (k + (size_t)t * qk_heads * nh * qk_dim + (size_t)(idx - qk_heads) * qk_dim);
    int lane = threadIdx.x & 31;
    float sq = 0.0f;
    for (int d = lane; d < qk_dim; d += 32) {
        float v = ptr[d];
        sq += v * v;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    float inv = rsqrtf(sq + 1e-6f);
    if (is_q) inv *= rsqrtf((float)qk_dim);
    for (int d = lane; d < qk_dim; d += 32) ptr[d] *= inv;
}

void launch_gdp_l2norm_qk(float* q, float* k, int qk_heads, int qk_dim, int nh, cudaStream_t s, int T) {
    dim3 g(qk_heads * (1 + nh), T);
    gdp_l2norm_qk_kernel<<<g, 32, 0, s>>>(q, k, qk_heads, qk_dim, nh);
}

// Rank-3 Householder DeltaProduct recurrent step (T=1 fast path)
template <int QK_D>
__global__ void gdp_recur_step_kernel(float* __restrict__ S_all,
                                      const float* __restrict__ q,
                                      const float* __restrict__ k,
                                      const float* __restrict__ v,
                                      const float* __restrict__ dec_raw,
                                      const float* __restrict__ beta_raw,
                                      const float* __restrict__ a_log,
                                      const float* __restrict__ dt_bias,
                                      float* __restrict__ o_out,
                                      int qk_heads, int v_heads, int v_dim, int nh,
                                      float decay_lb)
{
    const int h = blockIdx.x;
    const int j = threadIdx.x; // 0..v_dim-1
    if (h >= v_heads || j >= v_dim) return;

    const int group_rep = v_heads / qk_heads;
    const int qkh = h / group_rep;

    extern __shared__ float smem[];
    float* s_q = smem;          // [QK_D]
    float* s_k = smem + QK_D;   // [nh * QK_D]
    for (int i = j; i < QK_D; i += v_dim) s_q[i] = q[(size_t)qkh * QK_D + i];
    for (int u = 0; u < nh; ++u) {
        const float* kp = k + (size_t)(qkh * nh + u) * QK_D;
        for (int i = j; i < QK_D; i += v_dim) s_k[u * QK_D + i] = kp[i];
    }
    __syncthreads();

    float ld = -expf(a_log[h]) * dev_softplus(dec_raw[h] + dt_bias[h]);
    if (decay_lb < 0.0f && ld < decay_lb) ld = decay_lb;
    float g_decay = expf(ld);

    float* S_h = S_all + (size_t)h * QK_D * v_dim;
    float col[QK_D];
    #pragma unroll
    for (int i = 0; i < QK_D; ++i) {
        col[i] = S_h[i * v_dim + j] * g_decay;
    }

    for (int u = 0; u < nh; ++u) {
        float beta = dev_sigmoid(beta_raw[h * nh + u]);
        const float* ku = s_k + u * QK_D;
        float v_pred = 0.0f;
        #pragma unroll
        for (int i = 0; i < QK_D; ++i) v_pred = fmaf(col[i], ku[i], v_pred);
        float diff = (v[(size_t)(h * nh + u) * v_dim + j] - v_pred) * beta;
        #pragma unroll
        for (int i = 0; i < QK_D; ++i) col[i] = fmaf(ku[i], diff, col[i]);
    }

    float out_val = 0.0f;
    #pragma unroll
    for (int i = 0; i < QK_D; ++i) {
        out_val = fmaf(col[i], s_q[i], out_val);
        S_h[i * v_dim + j] = col[i];
    }
    o_out[(size_t)h * v_dim + j] = out_val;
}

// Multi-token (T=2..4) GDP recurrent step: loads S ONCE into registers, steps T times, saves S_snap[0..T-2]!
template <int QK_D>
__global__ void gdp_recur_step_T_kernel(float* __restrict__ S_all,
                                        float* __restrict__ S_snap_base,
                                        size_t S_snap_stride,
                                        const float* __restrict__ q,
                                        const float* __restrict__ k,
                                        const float* __restrict__ v,
                                        const float* __restrict__ dec_raw,
                                        const float* __restrict__ beta_raw,
                                        const float* __restrict__ a_log,
                                        const float* __restrict__ dt_bias,
                                        float* __restrict__ o_out,
                                        int qk_heads, int v_heads, int v_dim, int nh,
                                        float decay_lb, int T)
{
    const int h = blockIdx.x;
    const int j = threadIdx.x; // 0..v_dim-1
    if (h >= v_heads || j >= v_dim) return;

    const int group_rep = v_heads / qk_heads;
    const int qkh = h / group_rep;

    extern __shared__ float smem[];
    float* s_q = smem;          // [QK_D]
    float* s_k = smem + QK_D;   // [nh * QK_D]

    const float a_exp = -expf(a_log[h]);
    const float dt_b  = dt_bias[h];

    float* S_h = S_all + (size_t)h * QK_D * v_dim;
    float col[QK_D];
    #pragma unroll
    for (int i = 0; i < QK_D; ++i) col[i] = S_h[i * v_dim + j];

    const size_t q_t_stride    = (size_t)qk_heads * QK_D;
    const size_t k_t_stride    = (size_t)qk_heads * nh * QK_D;
    const size_t v_t_stride    = (size_t)v_heads * nh * v_dim;
    const size_t o_t_stride    = (size_t)v_heads * v_dim;
    const size_t dec_t_stride  = (size_t)v_heads;
    const size_t beta_t_stride = (size_t)v_heads * nh;

    for (int t = 0; t < T; ++t) {
        const float* qt = q + (size_t)t * q_t_stride;
        const float* kt = k + (size_t)t * k_t_stride;
        const float* vt = v + (size_t)t * v_t_stride;
        const float* dect  = dec_raw  + (size_t)t * dec_t_stride;
        const float* betat = beta_raw + (size_t)t * beta_t_stride;

        for (int i = j; i < QK_D; i += v_dim) s_q[i] = qt[(size_t)qkh * QK_D + i];
        for (int u = 0; u < nh; ++u) {
            const float* kp = kt + (size_t)(qkh * nh + u) * QK_D;
            for (int i = j; i < QK_D; i += v_dim) s_k[u * QK_D + i] = kp[i];
        }
        __syncthreads();

        float ld = a_exp * dev_softplus(dect[h] + dt_b);
        if (decay_lb < 0.0f && ld < decay_lb) ld = decay_lb;
        float g_decay = expf(ld);

        #pragma unroll
        for (int i = 0; i < QK_D; ++i) col[i] *= g_decay;

        for (int u = 0; u < nh; ++u) {
            float beta = dev_sigmoid(betat[h * nh + u]);
            const float* ku = s_k + u * QK_D;
            float v_pred = 0.0f;
            #pragma unroll
            for (int i = 0; i < QK_D; ++i) v_pred = fmaf(col[i], ku[i], v_pred);
            float diff = (vt[(size_t)(h * nh + u) * v_dim + j] - v_pred) * beta;
            #pragma unroll
            for (int i = 0; i < QK_D; ++i) col[i] = fmaf(ku[i], diff, col[i]);
        }

        float out_val = 0.0f;
        #pragma unroll
        for (int i = 0; i < QK_D; ++i) out_val = fmaf(col[i], s_q[i], out_val);
        o_out[(size_t)t * o_t_stride + (size_t)h * v_dim + j] = out_val;

        if (S_snap_base && t < T - 1) {
            float* snap_h = S_snap_base + (size_t)t * S_snap_stride + (size_t)h * QK_D * v_dim;
            #pragma unroll
            for (int i = 0; i < QK_D; ++i) snap_h[i * v_dim + j] = col[i];
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < QK_D; ++i) S_h[i * v_dim + j] = col[i];
}

// High-throughput prefill GDP recurrence (T >= 8, no rollback snapshots):
// Splits each head's [QK_D, v_dim] state across (v_dim / 16) blocks (256 blocks = 2/SM on RTX 4090!)
// and 8 k-splits per column -> only QK_D/8 registers/thread (16 regs for QK_D=128, ZERO spills!),
// warp-XOR reduction with ZERO __syncthreads() in Householder loop, and BT=8 token smem tiling!
template <int QK_D>
__global__ void gdp_recur_prefill_kernel(float* __restrict__ S_all,
                                         const float* __restrict__ q,
                                         const float* __restrict__ k,
                                         const float* __restrict__ v,
                                         const float* __restrict__ dec_raw,
                                         const float* __restrict__ beta_raw,
                                         const float* __restrict__ a_log,
                                         const float* __restrict__ dt_bias,
                                         float* __restrict__ o_out,
                                         int qk_heads, int v_heads, int v_dim, int nh,
                                         float decay_lb, int T)
{
    constexpr int BT    = 8;
    constexpr int K_PER = QK_D / 8;

    const int h       = blockIdx.x;
    const int j_tile  = blockIdx.y * 16;
    const int tid     = threadIdx.x; // 0..127
    const int k_split = tid & 7;     // 0..7 (lanes 0..7, 8..15, 16..23, 24..31 share same col!)
    const int c_local = tid >> 3;    // 0..15
    const int j       = j_tile + c_local;
    const int i_base  = k_split * K_PER;
    if (h >= v_heads || j >= v_dim) return;

    const int group_rep = v_heads / qk_heads;
    const int qkh       = h / group_rep;
    const float a_exp   = -expf(a_log[h]);
    const float dt_b    = dt_bias[h];

    extern __shared__ float smem[];
    float* s_q    = smem;                                 // [BT, QK_D]
    float* s_k    = s_q + BT * QK_D;                      // [BT, nh * QK_D]
    float* s_dec  = s_k + BT * nh * QK_D;                 // [BT]
    float* s_beta = s_dec + BT;                           // [BT * nh]

    float* S_h = S_all + (size_t)h * QK_D * v_dim;
    float col[K_PER];
    #pragma unroll
    for (int i = 0; i < K_PER; ++i) {
        col[i] = S_h[(size_t)(i_base + i) * v_dim + j];
    }

    const size_t q_t_stride    = (size_t)qk_heads * QK_D;
    const size_t k_t_stride    = (size_t)qk_heads * nh * QK_D;
    const size_t v_t_stride    = (size_t)v_heads * nh * v_dim;
    const size_t o_t_stride    = (size_t)v_heads * v_dim;
    const size_t dec_t_stride  = (size_t)v_heads;
    const size_t beta_t_stride = (size_t)v_heads * nh;

    for (int tb = 0; tb < T; tb += BT) {
        const int bt = (tb + BT <= T) ? BT : (T - tb);

        // Cooperatively load BT tokens of q, k, decay, beta into shared memory
        const int tot_q = bt * QK_D;
        for (int idx = tid; idx < tot_q; idx += 128) {
            int dt = idx / QK_D;
            int d  = idx % QK_D;
            s_q[idx] = q[(size_t)(tb + dt) * q_t_stride + (size_t)qkh * QK_D + d];
        }
        const int tot_k = bt * nh * QK_D;
        for (int idx = tid; idx < tot_k; idx += 128) {
            int dt  = idx / (nh * QK_D);
            int rem = idx - dt * (nh * QK_D);
            s_k[idx] = k[(size_t)(tb + dt) * k_t_stride + (size_t)qkh * nh * QK_D + rem];
        }
        if (tid < bt) {
            float ld = a_exp * dev_softplus(dec_raw[(size_t)(tb + tid) * dec_t_stride + h] + dt_b);
            if (decay_lb < 0.0f && ld < decay_lb) ld = decay_lb;
            s_dec[tid] = expf(ld);
        }
        if (tid < bt * nh) {
            int dt = tid / nh;
            int u  = tid - dt * nh;
            s_beta[tid] = dev_sigmoid(beta_raw[(size_t)(tb + dt) * beta_t_stride + h * nh + u]);
        }
        __syncthreads();

        for (int dt = 0; dt < bt; ++dt) {
            const int t = tb + dt;
            const float g_decay = s_dec[dt];
            #pragma unroll
            for (int i = 0; i < K_PER; ++i) col[i] *= g_decay;

            for (int u = 0; u < nh; ++u) {
                const float beta = s_beta[dt * nh + u];
                const float* ku  = s_k + (dt * nh + u) * QK_D + i_base;
                float vp = 0.0f;
                #pragma unroll
                for (int i = 0; i < K_PER; ++i) vp = fmaf(col[i], ku[i], vp);
                vp += __shfl_xor_sync(0xFFFFFFFFu, vp, 1);
                vp += __shfl_xor_sync(0xFFFFFFFFu, vp, 2);
                vp += __shfl_xor_sync(0xFFFFFFFFu, vp, 4);

                const float v_val = v[(size_t)t * v_t_stride + (size_t)(h * nh + u) * v_dim + j];
                const float diff  = (v_val - vp) * beta;
                #pragma unroll
                for (int i = 0; i < K_PER; ++i) col[i] = fmaf(ku[i], diff, col[i]);
            }

            const float* qt = s_q + dt * QK_D + i_base;
            float ov = 0.0f;
            #pragma unroll
            for (int i = 0; i < K_PER; ++i) ov = fmaf(col[i], qt[i], ov);
            ov += __shfl_xor_sync(0xFFFFFFFFu, ov, 1);
            ov += __shfl_xor_sync(0xFFFFFFFFu, ov, 2);
            ov += __shfl_xor_sync(0xFFFFFFFFu, ov, 4);
            if (k_split == 0) {
                o_out[(size_t)t * o_t_stride + (size_t)h * v_dim + j] = ov;
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < K_PER; ++i) {
        S_h[(size_t)(i_base + i) * v_dim + j] = col[i];
    }
}

void launch_gdp_recur_step(float* S, const float* q, const float* k, const float* v,
                           const float* dec_raw, const float* beta_raw,
                           const float* a_log, const float* dt_bias,
                           float* o_out,
                           int qk_heads, int v_heads, int qk_dim, int v_dim, int nh, float decay_lb,
                           cudaStream_t s,
                           int T, float* S_snap_base, size_t S_snap_stride)
{
    if (T >= 8 && S_snap_base == nullptr && (v_dim % 16 == 0) && (qk_dim == 64 || qk_dim == 128)) {
        constexpr int BT = 8;
        size_t smem = (size_t)(BT * (1 + nh) * qk_dim + BT * (1 + nh)) * sizeof(float);
        dim3 g(v_heads, v_dim / 16);
        if (qk_dim == 64) {
            gdp_recur_prefill_kernel<64><<<g, 128, smem, s>>>(
                S, q, k, v, dec_raw, beta_raw, a_log, dt_bias, o_out,
                qk_heads, v_heads, v_dim, nh, decay_lb, T);
        } else {
            gdp_recur_prefill_kernel<128><<<g, 128, smem, s>>>(
                S, q, k, v, dec_raw, beta_raw, a_log, dt_bias, o_out,
                qk_heads, v_heads, v_dim, nh, decay_lb, T);
        }
        return;
    }
    size_t smem = (size_t)(1 + nh) * qk_dim * sizeof(float);
    if (T == 1) {
        if (qk_dim == 64) {
            gdp_recur_step_kernel<64><<<v_heads, v_dim, smem, s>>>(
                S, q, k, v, dec_raw, beta_raw, a_log, dt_bias, o_out,
                qk_heads, v_heads, v_dim, nh, decay_lb);
        } else {
            gdp_recur_step_kernel<128><<<v_heads, v_dim, smem, s>>>(
                S, q, k, v, dec_raw, beta_raw, a_log, dt_bias, o_out,
                qk_heads, v_heads, v_dim, nh, decay_lb);
        }
    } else {
        if (qk_dim == 64) {
            gdp_recur_step_T_kernel<64><<<v_heads, v_dim, smem, s>>>(
                S, S_snap_base, S_snap_stride, q, k, v, dec_raw, beta_raw, a_log, dt_bias, o_out,
                qk_heads, v_heads, v_dim, nh, decay_lb, T);
        } else {
            gdp_recur_step_T_kernel<128><<<v_heads, v_dim, smem, s>>>(
                S, S_snap_base, S_snap_stride, q, k, v, dec_raw, beta_raw, a_log, dt_bias, o_out,
                qk_heads, v_heads, v_dim, nh, decay_lb, T);
        }
    }
}

__global__ void gdp_mamba2_gate_norm_kernel(const float* o,
                                            const float* __restrict__ gate_raw,
                                            const float* __restrict__ o_norm,
                                            float* out,
                                            int v_heads, int v_dim, float eps)
{
    int t = blockIdx.y;
    int h = blockIdx.x;
    if (h >= v_heads) return;
    int tid = threadIdx.x; // 0..v_dim-1 (v_dim <= 64)
    const size_t toff = (size_t)t * v_heads * v_dim;
    __shared__ float s_g[128];
    __shared__ float s_inv;
    float g = o[toff + h * v_dim + tid] * dev_silu(gate_raw[toff + h * v_dim + tid]);
    s_g[tid] = g;
    __syncthreads();
    if (tid == 0) {
        float sq = 0.0f;
        for (int i = 0; i < v_dim; ++i) sq += s_g[i] * s_g[i];
        s_inv = rsqrtf(sq / (float)v_dim + eps);
    }
    __syncthreads();
    out[toff + h * v_dim + tid] = g * s_inv * o_norm[h * v_dim + tid];
}

void launch_gdp_mamba2_gate_norm(const float* o, const float* gate_raw, const float* o_norm,
                                 float* out, int v_heads, int v_dim, float eps, cudaStream_t s, int T)
{
    dim3 g(v_heads, T);
    gdp_mamba2_gate_norm_kernel<<<g, v_dim, 0, s>>>(o, gate_raw, o_norm, out, v_heads, v_dim, eps);
}

// ============================================================================
// 4. NoPE Sparse MQA + DSA Indexer (T=1..4 with Causal Masking)
// ============================================================================
__global__ void kv_store_f16_kernel(const float* k, const float* v, const float* idx_k,
                                    __half* k_cache, __half* v_cache, __half* idx_k_cache,
                                    const int32_t* d_pos, int head_dim, int dsa_head_dim)
{
    int t   = blockIdx.y;
    int pos = (*d_pos) + t;
    int i   = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < head_dim) {
        k_cache[(size_t)pos * head_dim + i] = __float2half(k[(size_t)t * head_dim + i]);
        v_cache[(size_t)pos * head_dim + i] = __float2half(v[(size_t)t * head_dim + i]);
    }
    if (i < dsa_head_dim) {
        idx_k_cache[(size_t)pos * dsa_head_dim + i] = __float2half(idx_k[(size_t)t * dsa_head_dim + i]);
    }
}

void launch_kv_store_f16(const float* k, const float* v, const float* idx_k,
                         __half* k_cache, __half* v_cache, __half* idx_k_cache,
                         const int32_t* d_pos, int head_dim, int dsa_head_dim, cudaStream_t s, int T)
{
    int n = (head_dim > dsa_head_dim) ? head_dim : dsa_head_dim;
    dim3 g((n + 255) / 256, T);
    kv_store_f16_kernel<<<g, 256, 0, s>>>(
        k, v, idx_k, k_cache, v_cache, idx_k_cache, d_pos, head_dim, dsa_head_dim);
}

// Block-32 Q8_0 KV store (7-bit mantissa precision, 1.88x smaller than FP16; idx_k kept FP16 for lossless DSA!)
__global__ void kv_store_q8_kernel(const float* __restrict__ k,
                                   const float* __restrict__ v,
                                   const float* __restrict__ idx_k,
                                   int8_t* __restrict__ k_q8, __half* __restrict__ k_sc,
                                   int8_t* __restrict__ v_q8, __half* __restrict__ v_sc,
                                   __half* __restrict__ idx_k_cache,
                                   const int32_t* __restrict__ d_pos,
                                   int head_dim, int dsa_head_dim)
{
    const int blk  = blockIdx.x; // 32-element block index
    const int t    = blockIdx.y;
    const int lane = threadIdx.x; // 0..31
    const int pos  = (*d_pos) + t;
    const int nb_hd  = head_dim >> 5;
    const int nb_dsa = dsa_head_dim >> 5;

    if (blk < nb_hd) {
        const int d = (blk << 5) + lane;
        const float kv = k[(size_t)t * head_dim + d];
        const float vv = v[(size_t)t * head_dim + d];
        float ak = fabsf(kv);
        float av = fabsf(vv);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            ak = fmaxf(ak, __shfl_xor_sync(0xFFFFFFFFu, ak, off));
            av = fmaxf(av, __shfl_xor_sync(0xFFFFFFFFu, av, off));
        }
        const float sk = (ak > 1e-30f) ? (ak / 127.0f) : 1.0f;
        const float sv = (av > 1e-30f) ? (av / 127.0f) : 1.0f;
        int qk = __float2int_rn(kv / sk);
        int qv = __float2int_rn(vv / sv);
        qk = max(-127, min(127, qk));
        qv = max(-127, min(127, qv));
        k_q8[(size_t)pos * head_dim + d] = (int8_t)qk;
        v_q8[(size_t)pos * head_dim + d] = (int8_t)qv;
        if (lane == 0) {
            k_sc[(size_t)pos * nb_hd + blk] = __float2half(sk);
            v_sc[(size_t)pos * nb_hd + blk] = __float2half(sv);
        }
    }
    if (blk < nb_dsa) {
        const int d = (blk << 5) + lane;
        idx_k_cache[(size_t)pos * dsa_head_dim + d] = __float2half(idx_k[(size_t)t * dsa_head_dim + d]);
    }
}

void launch_kv_store_q8(const float* k, const float* v, const float* idx_k,
                        int8_t* k_q8, __half* k_sc, int8_t* v_q8, __half* v_sc, __half* idx_k_cache,
                        const int32_t* d_pos, int head_dim, int dsa_head_dim, cudaStream_t s, int T)
{
    int nb = (head_dim > dsa_head_dim ? head_dim : dsa_head_dim) >> 5;
    dim3 g(nb, T);
    kv_store_q8_kernel<<<g, 32, 0, s>>>(
        k, v, idx_k, k_q8, k_sc, v_q8, v_sc, idx_k_cache, d_pos, head_dim, dsa_head_dim);
}

// Compute DSA indexer scores for j = 0..(*d_pos + t) for each token t in 0..T-1
__global__ void dsa_score_kernel(const float* __restrict__ qi,
                                 const float* __restrict__ wi_raw,
                                 const __half* __restrict__ idx_k_cache,
                                 float* __restrict__ scores,
                                 const int32_t* __restrict__ d_pos,
                                 int max_n_keys,
                                 int dsa_heads, int dsa_head_dim)
{
    int t      = blockIdx.y;
    int n_keys = (*d_pos) + t + 1;
    int j      = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane   = threadIdx.x & 31;
    if (j >= n_keys) return;

    const float* qi_t = qi + (size_t)t * dsa_heads * dsa_head_dim;
    const float* wi_t = wi_raw + (size_t)t * dsa_heads;
    const __half* kj  = idx_k_cache + (size_t)j * dsa_head_dim;
    float w_scale = rsqrtf((float)(dsa_heads * dsa_head_dim));
    float total = 0.0f;
    for (int h = 0; h < dsa_heads; ++h) {
        const float* qh = qi_t + (size_t)h * dsa_head_dim;
        float dot = 0.0f;
        for (int d = lane; d < dsa_head_dim; d += 32) {
            dot = fmaf(qh[d], __half2float(kj[d]), dot);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xFFFFFFFFu, dot, off);
        if (lane == 0 && dot > 0.0f) {
            total += (wi_t[h] * w_scale) * dot;
        }
    }
    if (lane == 0) scores[(size_t)t * max_n_keys + j] = total;
}

void launch_dsa_score(const float* qi, const float* wi_raw, const __half* idx_k_cache,
                      float* scores, const int32_t* d_pos, int max_n_keys,
                      int dsa_heads, int dsa_head_dim, cudaStream_t s, int T)
{
    constexpr int warps = 4;
    dim3 g((max_n_keys + warps - 1) / warps, T);
    dsa_score_kernel<<<g, warps * 32, 0, s>>>(
        qi, wi_raw, idx_k_cache, scores, d_pos, max_n_keys, dsa_heads, dsa_head_dim);
}

// Exact top-k selection by (-score, index) using exact ordered-uint32 IEEE-754 binary search (32 steps = 1-ULP exact!)
__device__ __forceinline__ uint32_t f32_to_ordered_u32(float f) {
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__global__ void dsa_topk_kernel(const float* __restrict__ scores,
                                int32_t* __restrict__ sel_pos,
                                const int32_t* __restrict__ d_pos,
                                int max_n_keys, int topk)
{
    int t      = blockIdx.y;
    int n_keys = (*d_pos) + t + 1;
    if (n_keys <= topk) return;

    const float* sc_t = scores  + (size_t)t * max_n_keys;
    int32_t*     sp_t = sel_pos + (size_t)t * topk;

    __shared__ uint32_t s_lo, s_hi;
    __shared__ uint32_t s_cnt_ge, s_out_idx;

    int tid = threadIdx.x;
    if (tid == 0) { s_lo = 0u; s_hi = 0xFFFFFFFFu; }
    __syncthreads();

    for (int iter = 0; iter < 32; ++iter) {
        uint64_t mid64 = ((uint64_t)s_lo + (uint64_t)s_hi + 1ULL) >> 1;
        uint32_t mid = (uint32_t)mid64;
        if (tid == 0) s_cnt_ge = 0;
        __syncthreads();
        uint32_t local_ge = 0;
        for (int i = tid; i < n_keys; i += blockDim.x) {
            if (f32_to_ordered_u32(sc_t[i]) >= mid) ++local_ge;
        }
        atomicAdd((uint32_t*)&s_cnt_ge, local_ge);
        __syncthreads();
        if (tid == 0) {
            if ((int)s_cnt_ge >= topk) s_lo = mid;
            else                       s_hi = mid - 1u;
        }
        __syncthreads();
    }

    uint32_t thresh = s_lo;
    if (tid == 0) s_out_idx = 0;
    __syncthreads();

    for (int i = tid; i < n_keys; i += blockDim.x) {
        if (f32_to_ordered_u32(sc_t[i]) > thresh) {
            uint32_t dst = atomicAdd((uint32_t*)&s_out_idx, 1u);
            if ((int)dst < topk) sp_t[dst] = i;
        }
    }
    __syncthreads();
    if (tid == 0) {
        int cur = (int)s_out_idx;
        for (int i = 0; i < n_keys && cur < topk; ++i) {
            if (f32_to_ordered_u32(sc_t[i]) == thresh) sp_t[cur++] = i;
        }
    }
}

void launch_dsa_topk(const float* scores, int32_t* sel_pos, const int32_t* d_pos, int max_n_keys,
                     int topk, cudaStream_t s, int T)
{
    dim3 g(1, T);
    dsa_topk_kernel<<<g, 256, 0, s>>>(scores, sel_pos, d_pos, max_n_keys, topk);
}

// Split-K Flash-Decoding NoPE MQA: grid = (n_heads, kSdsaSplits, T), blockDim.x = head_dim
// Saturates all 128 SMs of RTX 4090 with only 1 __syncthreads() per key and 16x shorter serial loop!
__global__ void sdsa_attn_splitk_kernel(const float* __restrict__ q,
                                        const __half* __restrict__ k_cache,
                                        const __half* __restrict__ v_cache,
                                        const int32_t* __restrict__ sel_pos,
                                        const int32_t* __restrict__ d_pos,
                                        int dsa_topk,
                                        float* __restrict__ split_buf, // [T, n_heads, kSdsaSplits, head_dim + 2]
                                        int n_heads, int head_dim)
{
    const int t = blockIdx.z;
    const int s = blockIdx.y;
    const int h = blockIdx.x;
    const int d = threadIdx.x; // 0..head_dim-1

    const int n_keys = (*d_pos) + t + 1;
    const bool use_sparse = (n_keys > dsa_topk);
    const int n_sel = use_sparse ? dsa_topk : n_keys;

    const int chunk = (n_sel + kSdsaSplits - 1) / kSdsaSplits;
    const int i_beg = s * chunk;
    const int i_end = min(n_sel, i_beg + chunk);

    const size_t out_stride = (size_t)(head_dim + 2);
    float* sb = split_buf + (((size_t)t * n_heads + h) * kSdsaSplits + s) * out_stride;

    if (i_beg >= i_end) {
        if (d == 0) { sb[head_dim] = -FLT_MAX; sb[head_dim + 1] = 0.0f; }
        sb[d] = 0.0f;
        return;
    }

    const int32_t* sp_t = sel_pos + (size_t)t * dsa_topk;
    const float qd = q[((size_t)t * n_heads + h) * head_dim + d];
    const float inv_sqrt_hd = rsqrtf((float)head_dim);

    __shared__ float s_red[2][8]; // double-buffered to eliminate WAR race across iterations (head_dim <= 256 -> <= 8 warps)
    const int wid = d >> 5;
    const int lane = d & 31;
    const int n_warps = head_dim >> 5;

    float m = -FLT_MAX;
    float l = 0.0f;
    float acc = 0.0f;

    for (int idx = i_beg; idx < i_end; ++idx) {
        const int rbuf = idx & 1;
        int j = use_sparse ? sp_t[idx] : idx;
        float prod = qd * __half2float(k_cache[(size_t)j * head_dim + d]);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) prod += __shfl_down_sync(0xFFFFFFFFu, prod, off);
        if (lane == 0) s_red[rbuf][wid] = prod;
        __syncthreads();
        float dot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < n_warps) dot += s_red[rbuf][w];
        }
        float sc = dot * inv_sqrt_hd;
        float m_new = fmaxf(m, sc);
        float alpha = (m == -FLT_MAX) ? 0.0f : expf(m - m_new);
        float beta  = expf(sc - m_new);
        acc = acc * alpha + beta * __half2float(v_cache[(size_t)j * head_dim + d]);
        l   = l * alpha + beta;
        m   = m_new;
    }
    sb[d] = acc;
    if (d == 0) {
        sb[head_dim + 0] = m;
        sb[head_dim + 1] = l;
    }
}

__global__ void sdsa_attn_reduce_kernel(const float* __restrict__ split_buf,
                                        float* __restrict__ attn_out,
                                        int n_heads, int head_dim)
{
    const int t = blockIdx.y;
    const int h = blockIdx.x;
    const int d = threadIdx.x;
    const size_t stride = (size_t)(head_dim + 2);
    const float* base = split_buf + ((size_t)t * n_heads + h) * kSdsaSplits * stride;

    float m_max = -FLT_MAX;
    #pragma unroll
    for (int s = 0; s < kSdsaSplits; ++s) {
        float ms = base[(size_t)s * stride + head_dim];
        if (ms > m_max) m_max = ms;
    }
    float l_tot = 0.0f;
    float o_tot = 0.0f;
    #pragma unroll
    for (int s = 0; s < kSdsaSplits; ++s) {
        const float* sb = base + (size_t)s * stride;
        float ls = sb[head_dim + 1];
        if (ls > 0.0f) {
            float scale = expf(sb[head_dim] - m_max);
            l_tot += ls * scale;
            o_tot += sb[d] * scale;
        }
    }
    attn_out[((size_t)t * n_heads + h) * head_dim + d] = (l_tot > 0.0f) ? (o_tot / l_tot) : 0.0f;
}

void launch_sdsa_attn_decode(const float* q, const __half* k_cache, const __half* v_cache,
                             const int32_t* sel_pos, const int32_t* d_pos, int dsa_topk,
                             float* attn_out, float* split_buf, int n_heads, int head_dim,
                             cudaStream_t s, int T)
{
    dim3 g1(n_heads, kSdsaSplits, T);
    sdsa_attn_splitk_kernel<<<g1, head_dim, 0, s>>>(
        q, k_cache, v_cache, sel_pos, d_pos, dsa_topk, split_buf, n_heads, head_dim);
    dim3 g2(n_heads, T);
    sdsa_attn_reduce_kernel<<<g2, head_dim, 0, s>>>(split_buf, attn_out, n_heads, head_dim);
}

__global__ void sdsa_attn_splitk_q8_kernel(const float* __restrict__ q,
                                           const int8_t* __restrict__ k_q8, const __half* __restrict__ k_sc,
                                           const int8_t* __restrict__ v_q8, const __half* __restrict__ v_sc,
                                           const int32_t* __restrict__ sel_pos,
                                           const int32_t* __restrict__ d_pos,
                                           int dsa_topk,
                                           float* __restrict__ split_buf,
                                           int n_heads, int head_dim)
{
    const int t = blockIdx.z;
    const int s = blockIdx.y;
    const int h = blockIdx.x;
    const int d = threadIdx.x;

    const int n_keys = (*d_pos) + t + 1;
    const bool use_sparse = (n_keys > dsa_topk);
    const int n_sel = use_sparse ? dsa_topk : n_keys;

    const int chunk = (n_sel + kSdsaSplits - 1) / kSdsaSplits;
    const int i_beg = s * chunk;
    const int i_end = min(n_sel, i_beg + chunk);

    const size_t out_stride = (size_t)(head_dim + 2);
    float* sb = split_buf + (((size_t)t * n_heads + h) * kSdsaSplits + s) * out_stride;

    if (i_beg >= i_end) {
        if (d == 0) { sb[head_dim] = -FLT_MAX; sb[head_dim + 1] = 0.0f; }
        sb[d] = 0.0f;
        return;
    }

    const int32_t* sp_t = sel_pos + (size_t)t * dsa_topk;
    const float qd = q[((size_t)t * n_heads + h) * head_dim + d];
    const float inv_sqrt_hd = rsqrtf((float)head_dim);

    __shared__ float s_red[2][8];
    const int wid = d >> 5;
    const int lane = d & 31;
    const int n_warps = head_dim >> 5;

    float m = -FLT_MAX;
    float l = 0.0f;
    float acc = 0.0f;

    for (int idx = i_beg; idx < i_end; ++idx) {
        const int rbuf = idx & 1;
        int j = use_sparse ? sp_t[idx] : idx;
        float ks = __half2float(k_sc[(size_t)j * n_warps + wid]);
        float prod = qd * ((float)k_q8[(size_t)j * head_dim + d] * ks);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) prod += __shfl_down_sync(0xFFFFFFFFu, prod, off);
        if (lane == 0) s_red[rbuf][wid] = prod;
        __syncthreads();
        float dot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < n_warps) dot += s_red[rbuf][w];
        }
        float sc = dot * inv_sqrt_hd;
        float m_new = fmaxf(m, sc);
        float alpha = (m == -FLT_MAX) ? 0.0f : expf(m - m_new);
        float beta  = expf(sc - m_new);
        float vs = __half2float(v_sc[(size_t)j * n_warps + wid]);
        acc = acc * alpha + beta * ((float)v_q8[(size_t)j * head_dim + d] * vs);
        l   = l * alpha + beta;
        m   = m_new;
    }
    sb[d] = acc;
    if (d == 0) {
        sb[head_dim + 0] = m;
        sb[head_dim + 1] = l;
    }
}

void launch_sdsa_attn_decode_q8(const float* q,
                                const int8_t* k_q8, const __half* k_sc,
                                const int8_t* v_q8, const __half* v_sc,
                                const int32_t* sel_pos, const int32_t* d_pos, int dsa_topk,
                                float* attn_out, float* split_buf, int n_heads, int head_dim,
                                cudaStream_t s, int T)
{
    dim3 g1(n_heads, kSdsaSplits, T);
    sdsa_attn_splitk_q8_kernel<<<g1, head_dim, 0, s>>>(
        q, k_q8, k_sc, v_q8, v_sc, sel_pos, d_pos, dsa_topk, split_buf, n_heads, head_dim);
    dim3 g2(n_heads, T);
    sdsa_attn_reduce_kernel<<<g2, head_dim, 0, s>>>(split_buf, attn_out, n_heads, head_dim);
}

// ============================================================================
// 4b. Multi-Slot Continuous-Batching GDP & SDSA Decode Kernels (B Independent Slots)
// ============================================================================
__global__ void gdp_conv1d_silu_batch_kernel(float* __restrict__ conv_hist_base,
                                             size_t slot_hist_stride,
                                             const int32_t* __restrict__ d_slots,
                                             const float* __restrict__ x_in,
                                             const float* __restrict__ cw,
                                             float* __restrict__ x_out,
                                             int channels, int k)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const int b = blockIdx.y;
    const int sl = d_slots[b];
    float* hist = conv_hist_base + (size_t)sl * slot_hist_stride;
    const float xn = x_in[(size_t)b * channels + c];
    if (k == 4) {
        const float w0 = cw[(size_t)c * 4 + 0];
        const float w1 = cw[(size_t)c * 4 + 1];
        const float w2 = cw[(size_t)c * 4 + 2];
        const float w3 = cw[(size_t)c * 4 + 3];
        const float h0 = hist[(size_t)0 * channels + c];
        const float h1 = hist[(size_t)1 * channels + c];
        const float h2 = hist[(size_t)2 * channels + c];
        const float sum = fmaf(w3, xn, fmaf(w2, h2, fmaf(w1, h1, w0 * h0)));
        x_out[(size_t)b * channels + c] = dev_silu(sum);
        hist[(size_t)0 * channels + c] = h1;
        hist[(size_t)1 * channels + c] = h2;
        hist[(size_t)2 * channels + c] = xn;
    } else {
        float sum = cw[(size_t)c * k + (k - 1)] * xn;
        for (int i = 0; i < k - 1; ++i) {
            sum = fmaf(cw[(size_t)c * k + i], hist[(size_t)i * channels + c], sum);
        }
        x_out[(size_t)b * channels + c] = dev_silu(sum);
        for (int i = 0; i < k - 2; ++i) {
            hist[(size_t)i * channels + c] = hist[(size_t)(i + 1) * channels + c];
        }
        if (k > 1) hist[(size_t)(k - 2) * channels + c] = xn;
    }
}

void launch_gdp_conv1d_silu_batch(float* conv_hist_base, size_t slot_hist_stride,
                                  const int32_t* d_slots,
                                  const float* x_in, const float* cw, float* x_out,
                                  int channels, int k, int B, cudaStream_t s)
{
    constexpr int kBlk = 64;
    dim3 g((channels + kBlk - 1) / kBlk, B);
    gdp_conv1d_silu_batch_kernel<<<g, kBlk, 0, s>>>(
        conv_hist_base, slot_hist_stride, d_slots, x_in, cw, x_out, channels, k);
}

template <int QK_D>
__global__ void gdp_recur_step_batch_kernel(float* __restrict__ S_base,
                                            size_t slot_S_stride,
                                            const int32_t* __restrict__ d_slots,
                                            const float* __restrict__ q,
                                            const float* __restrict__ k,
                                            const float* __restrict__ v,
                                            const float* __restrict__ dec_raw,
                                            const float* __restrict__ beta_raw,
                                            const float* __restrict__ a_log,
                                            const float* __restrict__ dt_bias,
                                            float* __restrict__ o_out,
                                            int qk_heads, int v_heads, int v_dim, int nh,
                                            float decay_lb)
{
    const int h  = blockIdx.x;
    const int b  = blockIdx.y;
    const int j  = threadIdx.x;
    if (h >= v_heads || j >= v_dim) return;

    const int sl = d_slots[b];
    const int group_rep = v_heads / qk_heads;
    const int qkh = h / group_rep;

    const float* qb    = q        + (size_t)b * qk_heads * QK_D;
    const float* kb    = k        + (size_t)b * qk_heads * nh * QK_D;
    const float* vb    = v        + (size_t)b * v_heads  * nh * v_dim;
    const float* decb  = dec_raw  + (size_t)b * v_heads;
    const float* betab = beta_raw + (size_t)b * v_heads  * nh;
    float*       ob    = o_out    + (size_t)b * v_heads  * v_dim;

    extern __shared__ float smem[];
    float* s_q = smem;
    float* s_k = smem + QK_D;

    for (int i = j; i < QK_D; i += v_dim) s_q[i] = qb[(size_t)qkh * QK_D + i];
    for (int u = 0; u < nh; ++u) {
        const float* kp = kb + (size_t)(qkh * nh + u) * QK_D;
        for (int i = j; i < QK_D; i += v_dim) s_k[u * QK_D + i] = kp[i];
    }
    __syncthreads();

    float ld = -expf(a_log[h]) * dev_softplus(decb[h] + dt_bias[h]);
    if (decay_lb < 0.0f && ld < decay_lb) ld = decay_lb;
    float g_decay = expf(ld);

    float* S_h = S_base + (size_t)sl * slot_S_stride + (size_t)h * QK_D * v_dim;
    float col[QK_D];
    #pragma unroll
    for (int i = 0; i < QK_D; ++i) {
        col[i] = S_h[i * v_dim + j] * g_decay;
    }

    for (int u = 0; u < nh; ++u) {
        float beta = dev_sigmoid(betab[h * nh + u]);
        const float* ku = s_k + u * QK_D;
        float v_pred = 0.0f;
        #pragma unroll
        for (int i = 0; i < QK_D; ++i) v_pred = fmaf(col[i], ku[i], v_pred);
        float diff = (vb[(size_t)(h * nh + u) * v_dim + j] - v_pred) * beta;
        #pragma unroll
        for (int i = 0; i < QK_D; ++i) col[i] = fmaf(ku[i], diff, col[i]);
    }

    float out_val = 0.0f;
    #pragma unroll
    for (int i = 0; i < QK_D; ++i) {
        out_val = fmaf(col[i], s_q[i], out_val);
        S_h[i * v_dim + j] = col[i];
    }
    ob[(size_t)h * v_dim + j] = out_val;
}

void launch_gdp_recur_step_batch(float* S_base, size_t slot_S_stride,
                                 const int32_t* d_slots,
                                 const float* q, const float* k, const float* v,
                                 const float* dec_raw, const float* beta_raw,
                                 const float* a_log, const float* dt_bias,
                                 float* o_out,
                                 int qk_heads, int v_heads, int qk_dim, int v_dim,
                                 int nh, float decay_lb, int B, cudaStream_t s)
{
    size_t smem = (size_t)(1 + nh) * qk_dim * sizeof(float);
    dim3 g(v_heads, B);
    if (qk_dim == 64) {
        gdp_recur_step_batch_kernel<64><<<g, v_dim, smem, s>>>(
            S_base, slot_S_stride, d_slots, q, k, v, dec_raw, beta_raw, a_log, dt_bias, o_out,
            qk_heads, v_heads, v_dim, nh, decay_lb);
    } else {
        gdp_recur_step_batch_kernel<128><<<g, v_dim, smem, s>>>(
            S_base, slot_S_stride, d_slots, q, k, v, dec_raw, beta_raw, a_log, dt_bias, o_out,
            qk_heads, v_heads, v_dim, nh, decay_lb);
    }
}

__global__ void kv_store_f16_batch_kernel(const float* __restrict__ k,
                                          const float* __restrict__ v,
                                          const float* __restrict__ idx_k,
                                          __half* __restrict__ k_cache_base,
                                          __half* __restrict__ v_cache_base,
                                          __half* __restrict__ idx_k_base,
                                          size_t slot_kv_stride, size_t slot_idx_stride,
                                          const int32_t* __restrict__ d_slots,
                                          const int32_t* __restrict__ d_pos_batch,
                                          int head_dim, int dsa_head_dim)
{
    const int b   = blockIdx.y;
    const int sl  = d_slots[b];
    const int pos = d_pos_batch[b];
    const int i   = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < head_dim) {
        k_cache_base[(size_t)sl * slot_kv_stride + (size_t)pos * head_dim + i] = __float2half(k[(size_t)b * head_dim + i]);
        v_cache_base[(size_t)sl * slot_kv_stride + (size_t)pos * head_dim + i] = __float2half(v[(size_t)b * head_dim + i]);
    }
    if (i < dsa_head_dim) {
        idx_k_base[(size_t)sl * slot_idx_stride + (size_t)pos * dsa_head_dim + i] = __float2half(idx_k[(size_t)b * dsa_head_dim + i]);
    }
}

void launch_kv_store_f16_batch(const float* k, const float* v, const float* idx_k,
                               __half* k_cache_base, __half* v_cache_base, __half* idx_k_base,
                               size_t slot_kv_stride, size_t slot_idx_stride,
                               const int32_t* d_slots, const int32_t* d_pos_batch,
                               int head_dim, int dsa_head_dim, int B, cudaStream_t s)
{
    int n = (head_dim > dsa_head_dim) ? head_dim : dsa_head_dim;
    dim3 g((n + 255) / 256, B);
    kv_store_f16_batch_kernel<<<g, 256, 0, s>>>(
        k, v, idx_k, k_cache_base, v_cache_base, idx_k_base,
        slot_kv_stride, slot_idx_stride, d_slots, d_pos_batch, head_dim, dsa_head_dim);
}

__global__ void kv_store_q8_batch_kernel(const float* __restrict__ k,
                                         const float* __restrict__ v,
                                         const float* __restrict__ idx_k,
                                         int8_t* __restrict__ k_q8_base, __half* __restrict__ k_sc_base,
                                         int8_t* __restrict__ v_q8_base, __half* __restrict__ v_sc_base,
                                         __half* __restrict__ idx_k_base,
                                         size_t slot_kv_stride, size_t slot_sc_stride, size_t slot_idx_stride,
                                         const int32_t* __restrict__ d_slots,
                                         const int32_t* __restrict__ d_pos_batch,
                                         int head_dim, int dsa_head_dim)
{
    const int blk  = blockIdx.x;
    const int b    = blockIdx.y;
    const int lane = threadIdx.x;
    const int sl   = d_slots[b];
    const int pos  = d_pos_batch[b];
    const int nb_hd  = head_dim >> 5;
    const int nb_dsa = dsa_head_dim >> 5;

    if (blk < nb_hd) {
        const int d = (blk << 5) + lane;
        const float kv = k[(size_t)b * head_dim + d];
        const float vv = v[(size_t)b * head_dim + d];
        float ak = fabsf(kv);
        float av = fabsf(vv);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            ak = fmaxf(ak, __shfl_xor_sync(0xFFFFFFFFu, ak, off));
            av = fmaxf(av, __shfl_xor_sync(0xFFFFFFFFu, av, off));
        }
        const float sk = (ak > 1e-30f) ? (ak / 127.0f) : 1.0f;
        const float sv = (av > 1e-30f) ? (av / 127.0f) : 1.0f;
        int qk = max(-127, min(127, __float2int_rn(kv / sk)));
        int qv = max(-127, min(127, __float2int_rn(vv / sv)));
        k_q8_base[(size_t)sl * slot_kv_stride + (size_t)pos * head_dim + d] = (int8_t)qk;
        v_q8_base[(size_t)sl * slot_kv_stride + (size_t)pos * head_dim + d] = (int8_t)qv;
        if (lane == 0) {
            k_sc_base[(size_t)sl * slot_sc_stride + (size_t)pos * nb_hd + blk] = __float2half(sk);
            v_sc_base[(size_t)sl * slot_sc_stride + (size_t)pos * nb_hd + blk] = __float2half(sv);
        }
    }
    if (blk < nb_dsa) {
        const int d = (blk << 5) + lane;
        idx_k_base[(size_t)sl * slot_idx_stride + (size_t)pos * dsa_head_dim + d] = __float2half(idx_k[(size_t)b * dsa_head_dim + d]);
    }
}

void launch_kv_store_q8_batch(const float* k, const float* v, const float* idx_k,
                              int8_t* k_q8_base, __half* k_sc_base,
                              int8_t* v_q8_base, __half* v_sc_base,
                              __half* idx_k_base,
                              size_t slot_kv_stride, size_t slot_sc_stride, size_t slot_idx_stride,
                              const int32_t* d_slots, const int32_t* d_pos_batch,
                              int head_dim, int dsa_head_dim, int B, cudaStream_t s)
{
    int nb = (head_dim > dsa_head_dim ? head_dim : dsa_head_dim) >> 5;
    dim3 g(nb, B);
    kv_store_q8_batch_kernel<<<g, 32, 0, s>>>(
        k, v, idx_k, k_q8_base, k_sc_base, v_q8_base, v_sc_base, idx_k_base,
        slot_kv_stride, slot_sc_stride, slot_idx_stride, d_slots, d_pos_batch, head_dim, dsa_head_dim);
}

__global__ void dsa_score_batch_kernel(const float* __restrict__ qi,
                                       const float* __restrict__ wi_raw,
                                       const __half* __restrict__ idx_k_base,
                                       size_t slot_idx_stride,
                                       float* __restrict__ scores,
                                       const int32_t* __restrict__ d_slots,
                                       const int32_t* __restrict__ d_pos_batch,
                                       int max_n_keys, int topk,
                                       int dsa_heads, int dsa_head_dim)
{
    const int b      = blockIdx.y;
    const int n_keys = d_pos_batch[b] + 1;
    if (n_keys <= topk) return;
    const int j    = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (j >= n_keys) return;

    const int sl = d_slots[b];
    const float*  qi_b = qi + (size_t)b * dsa_heads * dsa_head_dim;
    const float*  wi_b = wi_raw + (size_t)b * dsa_heads;
    const __half* kj   = idx_k_base + (size_t)sl * slot_idx_stride + (size_t)j * dsa_head_dim;
    const float w_scale = rsqrtf((float)(dsa_heads * dsa_head_dim));
    float total = 0.0f;
    for (int h = 0; h < dsa_heads; ++h) {
        const float* qh = qi_b + (size_t)h * dsa_head_dim;
        float dot = 0.0f;
        for (int d = lane; d < dsa_head_dim; d += 32) {
            dot = fmaf(qh[d], __half2float(kj[d]), dot);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xFFFFFFFFu, dot, off);
        if (lane == 0 && dot > 0.0f) {
            total += (wi_b[h] * w_scale) * dot;
        }
    }
    if (lane == 0) scores[(size_t)b * max_n_keys + j] = total;
}

void launch_dsa_score_batch(const float* qi, const float* wi_raw,
                            const __half* idx_k_base, size_t slot_idx_stride,
                            float* scores,
                            const int32_t* d_slots, const int32_t* d_pos_batch,
                            int max_n_keys, int topk,
                            int dsa_heads, int dsa_head_dim, int B, cudaStream_t s)
{
    constexpr int warps = 4;
    dim3 g((max_n_keys + warps - 1) / warps, B);
    dsa_score_batch_kernel<<<g, warps * 32, 0, s>>>(
        qi, wi_raw, idx_k_base, slot_idx_stride, scores, d_slots, d_pos_batch,
        max_n_keys, topk, dsa_heads, dsa_head_dim);
}

// Fast 1-ULP exact 4-pass radix-256 warp-aggregated top-k (8x fewer memory passes than 32-step binary search!)
__global__ void dsa_topk_batch_kernel(const float* __restrict__ scores,
                                      int32_t* __restrict__ sel_pos,
                                      const int32_t* __restrict__ d_pos_batch,
                                      int max_n_keys, int topk)
{
    const int b      = blockIdx.y;
    const int n_keys = d_pos_batch[b] + 1;
    if (n_keys <= topk) return;

    const float* sc_b = scores  + (size_t)b * max_n_keys;
    int32_t*     sp_b = sel_pos + (size_t)b * topk;

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ int      s_rem;
    __shared__ uint32_t s_out_idx;

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    if (tid == 0) { s_prefix = 0u; s_rem = topk; }
    __syncthreads();

    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        const uint32_t mask = (pass == 0) ? 0u : (0xFFFFFFFFu << (shift + 8));
        const uint32_t pref = s_prefix;
        if (tid < 256) s_hist[tid] = 0u;
        __syncthreads();

        for (int base = 0; base < n_keys; base += blockDim.x) {
            const int i = base + tid;
            const bool active = (i < n_keys);
            uint32_t u = active ? f32_to_ordered_u32(sc_b[i]) : 0u;
            const bool match = active && ((u & mask) == pref);
            const uint32_t m_mask = __ballot_sync(0xFFFFFFFFu, match);
            if (match) {
                const uint32_t digit = (u >> shift) & 0xFFu;
                const uint32_t peers = __match_any_sync(m_mask, digit);
                if (lane == __ffs(peers) - 1) {
                    atomicAdd(&s_hist[digit], (uint32_t)__popc(peers));
                }
            }
        }
        __syncthreads();

        if (tid == 0) {
            int rem = s_rem;
            uint32_t chosen = 0u;
            for (int d = 255; d >= 0; --d) {
                int c = (int)s_hist[d];
                if (c >= rem) {
                    chosen = (uint32_t)d;
                    break;
                }
                rem -= c;
            }
            s_prefix = pref | (chosen << shift);
            s_rem    = rem;
        }
        __syncthreads();
    }

    const uint32_t thresh = s_prefix;
    if (tid == 0) s_out_idx = 0u;
    __syncthreads();

    for (int i = tid; i < n_keys; i += blockDim.x) {
        if (f32_to_ordered_u32(sc_b[i]) > thresh) {
            uint32_t dst = atomicAdd(&s_out_idx, 1u);
            if ((int)dst < topk) sp_b[dst] = i;
        }
    }
    __syncthreads();
    if (tid == 0) {
        int cur = (int)s_out_idx;
        for (int i = 0; i < n_keys && cur < topk; ++i) {
            if (f32_to_ordered_u32(sc_b[i]) == thresh) sp_b[cur++] = i;
        }
    }
}

void launch_dsa_topk_batch(const float* scores, int32_t* sel_pos,
                           const int32_t* d_pos_batch, int max_n_keys,
                           int topk, int B, cudaStream_t s)
{
    dim3 g(1, B);
    dsa_topk_batch_kernel<<<g, 512, 0, s>>>(scores, sel_pos, d_pos_batch, max_n_keys, topk);
}

__global__ void sdsa_attn_splitk_batch_kernel(const float* __restrict__ q,
                                              const __half* __restrict__ k_cache_base,
                                              const __half* __restrict__ v_cache_base,
                                              size_t slot_kv_stride,
                                              const int32_t* __restrict__ sel_pos,
                                              const int32_t* __restrict__ d_slots,
                                              const int32_t* __restrict__ d_pos_batch,
                                              int dsa_topk,
                                              float* __restrict__ split_buf,
                                              int n_heads, int head_dim)
{
    const int b = blockIdx.z;
    const int s = blockIdx.y;
    const int h = blockIdx.x;
    const int d = threadIdx.x;

    const int sl     = d_slots[b];
    const int n_keys = d_pos_batch[b] + 1;
    const bool use_sparse = (n_keys > dsa_topk);
    const int n_sel = use_sparse ? dsa_topk : n_keys;

    const int chunk = (n_sel + kSdsaSplits - 1) / kSdsaSplits;
    const int i_beg = s * chunk;
    const int i_end = min(n_sel, i_beg + chunk);

    const size_t out_stride = (size_t)(head_dim + 2);
    float* sb = split_buf + (((size_t)b * n_heads + h) * kSdsaSplits + s) * out_stride;

    if (i_beg >= i_end) {
        if (d == 0) { sb[head_dim] = -FLT_MAX; sb[head_dim + 1] = 0.0f; }
        sb[d] = 0.0f;
        return;
    }

    const __half* kc = k_cache_base + (size_t)sl * slot_kv_stride;
    const __half* vc = v_cache_base + (size_t)sl * slot_kv_stride;
    const int32_t* sp_b = sel_pos + (size_t)b * dsa_topk;
    const float qd = q[((size_t)b * n_heads + h) * head_dim + d];
    const float inv_sqrt_hd = rsqrtf((float)head_dim);

    __shared__ float s_red[2][8];
    const int wid = d >> 5;
    const int lane = d & 31;
    const int n_warps = head_dim >> 5;

    float m = -FLT_MAX;
    float l = 0.0f;
    float acc = 0.0f;

    for (int idx = i_beg; idx < i_end; ++idx) {
        const int rbuf = idx & 1;
        int j = use_sparse ? sp_b[idx] : idx;
        float prod = qd * __half2float(kc[(size_t)j * head_dim + d]);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) prod += __shfl_down_sync(0xFFFFFFFFu, prod, off);
        if (lane == 0) s_red[rbuf][wid] = prod;
        __syncthreads();
        float dot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < n_warps) dot += s_red[rbuf][w];
        }
        float sc = dot * inv_sqrt_hd;
        float m_new = fmaxf(m, sc);
        float alpha = (m == -FLT_MAX) ? 0.0f : expf(m - m_new);
        float beta  = expf(sc - m_new);
        acc = acc * alpha + beta * __half2float(vc[(size_t)j * head_dim + d]);
        l   = l * alpha + beta;
        m   = m_new;
    }
    sb[d] = acc;
    if (d == 0) {
        sb[head_dim + 0] = m;
        sb[head_dim + 1] = l;
    }
}

void launch_sdsa_attn_decode_batch(const float* q,
                                   const __half* k_cache_base, const __half* v_cache_base,
                                   size_t slot_kv_stride,
                                   const int32_t* sel_pos,
                                   const int32_t* d_slots, const int32_t* d_pos_batch,
                                   int dsa_topk,
                                   float* attn_out, float* split_buf,
                                   int n_heads, int head_dim, int B, cudaStream_t s)
{
    dim3 g1(n_heads, kSdsaSplits, B);
    sdsa_attn_splitk_batch_kernel<<<g1, head_dim, 0, s>>>(
        q, k_cache_base, v_cache_base, slot_kv_stride, sel_pos, d_slots, d_pos_batch,
        dsa_topk, split_buf, n_heads, head_dim);
    dim3 g2(n_heads, B);
    sdsa_attn_reduce_kernel<<<g2, head_dim, 0, s>>>(split_buf, attn_out, n_heads, head_dim);
}

__global__ void sdsa_attn_splitk_q8_batch_kernel(const float* __restrict__ q,
                                                 const int8_t* __restrict__ k_q8_base, const __half* __restrict__ k_sc_base,
                                                 const int8_t* __restrict__ v_q8_base, const __half* __restrict__ v_sc_base,
                                                 size_t slot_kv_stride, size_t slot_sc_stride,
                                                 const int32_t* __restrict__ sel_pos,
                                                 const int32_t* __restrict__ d_slots,
                                                 const int32_t* __restrict__ d_pos_batch,
                                                 int dsa_topk,
                                                 float* __restrict__ split_buf,
                                                 int n_heads, int head_dim)
{
    const int b = blockIdx.z;
    const int s = blockIdx.y;
    const int h = blockIdx.x;
    const int d = threadIdx.x;

    const int sl     = d_slots[b];
    const int n_keys = d_pos_batch[b] + 1;
    const bool use_sparse = (n_keys > dsa_topk);
    const int n_sel = use_sparse ? dsa_topk : n_keys;

    const int chunk = (n_sel + kSdsaSplits - 1) / kSdsaSplits;
    const int i_beg = s * chunk;
    const int i_end = min(n_sel, i_beg + chunk);

    const size_t out_stride = (size_t)(head_dim + 2);
    float* sb = split_buf + (((size_t)b * n_heads + h) * kSdsaSplits + s) * out_stride;

    if (i_beg >= i_end) {
        if (d == 0) { sb[head_dim] = -FLT_MAX; sb[head_dim + 1] = 0.0f; }
        sb[d] = 0.0f;
        return;
    }

    const int8_t* kq = k_q8_base + (size_t)sl * slot_kv_stride;
    const __half* ks_arr = k_sc_base + (size_t)sl * slot_sc_stride;
    const int8_t* vq = v_q8_base + (size_t)sl * slot_kv_stride;
    const __half* vs_arr = v_sc_base + (size_t)sl * slot_sc_stride;
    const int32_t* sp_b = sel_pos + (size_t)b * dsa_topk;
    const float qd = q[((size_t)b * n_heads + h) * head_dim + d];
    const float inv_sqrt_hd = rsqrtf((float)head_dim);

    __shared__ float s_red[2][8];
    const int wid = d >> 5;
    const int lane = d & 31;
    const int n_warps = head_dim >> 5;

    float m = -FLT_MAX;
    float l = 0.0f;
    float acc = 0.0f;

    for (int idx = i_beg; idx < i_end; ++idx) {
        const int rbuf = idx & 1;
        int j = use_sparse ? sp_b[idx] : idx;
        float ks = __half2float(ks_arr[(size_t)j * n_warps + wid]);
        float prod = qd * ((float)kq[(size_t)j * head_dim + d] * ks);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) prod += __shfl_down_sync(0xFFFFFFFFu, prod, off);
        if (lane == 0) s_red[rbuf][wid] = prod;
        __syncthreads();
        float dot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < n_warps) dot += s_red[rbuf][w];
        }
        float sc = dot * inv_sqrt_hd;
        float m_new = fmaxf(m, sc);
        float alpha = (m == -FLT_MAX) ? 0.0f : expf(m - m_new);
        float beta  = expf(sc - m_new);
        float vs = __half2float(vs_arr[(size_t)j * n_warps + wid]);
        acc = acc * alpha + beta * ((float)vq[(size_t)j * head_dim + d] * vs);
        l   = l * alpha + beta;
        m   = m_new;
    }
    sb[d] = acc;
    if (d == 0) {
        sb[head_dim + 0] = m;
        sb[head_dim + 1] = l;
    }
}

void launch_sdsa_attn_decode_q8_batch(const float* q,
                                      const int8_t* k_q8_base, const __half* k_sc_base,
                                      const int8_t* v_q8_base, const __half* v_sc_base,
                                      size_t slot_kv_stride, size_t slot_sc_stride,
                                      const int32_t* sel_pos,
                                      const int32_t* d_slots, const int32_t* d_pos_batch,
                                      int dsa_topk,
                                      float* attn_out, float* split_buf,
                                      int n_heads, int head_dim, int B, cudaStream_t s)
{
    dim3 g1(n_heads, kSdsaSplits, B);
    sdsa_attn_splitk_q8_batch_kernel<<<g1, head_dim, 0, s>>>(
        q, k_q8_base, k_sc_base, v_q8_base, v_sc_base, slot_kv_stride, slot_sc_stride,
        sel_pos, d_slots, d_pos_batch, dsa_topk, split_buf, n_heads, head_dim);
    dim3 g2(n_heads, B);
    sdsa_attn_reduce_kernel<<<g2, head_dim, 0, s>>>(split_buf, attn_out, n_heads, head_dim);
}

// ============================================================================
// 5. 3-Way Parallel Latent Shortcut MoE (T=1..4 in ONE roundtrip per layer!)
// ============================================================================
__device__ __forceinline__ float dev_logsigmoid(float x) {
    return (x >= 0.0f) ? -log1pf(expf(-x)) : (x - log1pf(expf(x)));
}

__global__ void moe_route_and_dispatch_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ biases,
    const float* __restrict__ latent,
    const ExpertLoc* __restrict__ loc_layer,
    uint32_t* __restrict__ hits_layer,
    uint64_t* __restrict__ hit_stats,
    Gpu0RouteBuf* __restrict__ gpu0_route,
    DispatchSlot* __restrict__ slot,
    uint32_t* __restrict__ d_seq,
    int n_experts, int topk, int latent_dim, int expert_hidden,
    float routed_scale, float sqrelu_clamp, bool bias_on_logits, bool exact_mxfp4,
    bool has_gpu1, bool has_cpu, int T)
{
    const int tid = threadIdx.x;
    const int total_x = T * latent_dim;
    if (slot) {
        for (int i = tid; i < total_x; i += blockDim.x) {
            slot->x_in[i] = latent[i];
        }
    }

    if (tid == 0) {
        int n0 = 0, n1 = 0, n2 = 0;

        for (int t = 0; t < T; ++t) {
            const float* log_t = logits + (size_t)t * n_experts;
            int best_id[kMaxTopK];
            float best_sc[kMaxTopK];
            for (int k = 0; k < topk; ++k) { best_id[k] = -1; best_sc[k] = -FLT_MAX; }

            for (int e = 0; e < n_experts; ++e) {
                float l = log_t[e];
                float sc = (bias_on_logits ? l : dev_sigmoid(l)) + biases[e];
                if (sc > best_sc[topk - 1]) {
                    int pos = topk - 1;
                    while (pos > 0 && (sc > best_sc[pos - 1])) {
                        best_sc[pos] = best_sc[pos - 1];
                        best_id[pos] = best_id[pos - 1];
                        --pos;
                    }
                    best_sc[pos] = sc;
                    best_id[pos] = e;
                }
            }

            float ls[kMaxTopK];
            float m_ls = -FLT_MAX;
            for (int k = 0; k < topk; ++k) {
                ls[k] = dev_logsigmoid(log_t[best_id[k]]);
                if (ls[k] > m_ls) m_ls = ls[k];
            }
            float den = 0.0f;
            float wts[kMaxTopK];
            for (int k = 0; k < topk; ++k) {
                wts[k] = expf(ls[k] - m_ls);
                den += wts[k];
            }
            float inv_den = routed_scale / den;
            for (int k = 0; k < topk; ++k) wts[k] *= inv_den;

            for (int k = 0; k < topk; ++k) {
                int e = best_id[k];
                if (hits_layer) hits_layer[e] += 1u;
                ExpertLoc loc = loc_layer[e];
                if (loc.dev == kDevGpu0) {
                    gpu0_route->gpu0_slots[n0] = loc.slot;
                    gpu0_route->gpu0_toks[n0]  = t;
                    gpu0_route->gpu0_wts[n0]   = wts[k];
                    ++n0;
                } else if (loc.dev == kDevGpu1) {
                    slot->gpu1_slots[n1] = loc.slot;
                    slot->gpu1_toks[n1]  = t;
                    slot->gpu1_wts[n1]   = wts[k];
                    ++n1;
                } else {
                    slot->cpu_slots[n2] = loc.slot;
                    slot->cpu_toks[n2]  = t;
                    slot->cpu_wts[n2]   = wts[k];
                    ++n2;
                }
            }
        }
        if (hit_stats) {
            hit_stats[0] += (uint64_t)n0;
            hit_stats[1] += (uint64_t)n1;
            hit_stats[2] += (uint64_t)n2;
        }
        gpu0_route->batch_T = T;
        gpu0_route->n_gpu0  = n0;
        if (slot) {
            slot->batch_T       = T;
            slot->n_gpu1        = n1;
            slot->n_cpu         = n2;
            slot->latent_dim    = latent_dim;
            slot->expert_hidden = expert_hidden;
            slot->sqrelu_clamp  = sqrelu_clamp;
            slot->exact_mxfp4   = exact_mxfp4 ? 1 : 0;
        }
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0 && slot && (has_gpu1 || has_cpu)) {
        uint32_t seq = (*d_seq) + 1u;
        *d_seq = seq;
        slot->req_seq = seq;
        __threadfence_system();
    }
}

void launch_moe_route_and_dispatch(
    const float* d_logits, const float* d_biases, const float* d_latent,
    const ExpertLoc* d_loc_layer,
    uint32_t* d_hits_layer,
    uint64_t* d_hit_stats,
    Gpu0RouteBuf* d_gpu0_route,
    DispatchSlot* h_slot,
    uint32_t* d_seq,
    int n_experts, int topk, int latent_dim, int expert_hidden,
    float routed_scale, float sqrelu_clamp, bool bias_on_logits, bool exact_mxfp4,
    bool has_gpu1, bool has_cpu,
    cudaStream_t s, int T)
{
    moe_route_and_dispatch_kernel<<<1, 256, 0, s>>>(
        d_logits, d_biases, d_latent, d_loc_layer, d_hits_layer, d_hit_stats, d_gpu0_route, h_slot, d_seq,
        n_experts, topk, latent_dim, expert_hidden, routed_scale, sqrelu_clamp,
        bias_on_logits, exact_mxfp4, has_gpu1, has_cpu, T);
}

__global__ void gpu0_quant_act_kernel(const float* x, GpuQActBlock32* xq, int n_blocks32) {
    int b = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (b < n_blocks32) quantize_block32_warp(x + b * 32, &xq[b], threadIdx.x & 31);
}

__global__ void gpu0_quant_mid_kernel(const float* mid, GpuQActBlock32* mq,
                                      const Gpu0RouteBuf* route, int fe)
{
    int na = route->n_gpu0;
    int total_b = na * (fe / 32);
    int b = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (b < total_b) quantize_block32_warp(mid + b * 32, &mq[b], threadIdx.x & 31);
}

__global__ void gpu0_mxfp4_w1_kernel(
    const uint8_t* __restrict__ pool, size_t expert_stride,
    const Gpu0RouteBuf* __restrict__ route,
    const float* __restrict__ x_f32, const GpuQActBlock32* __restrict__ xq,
    float* __restrict__ mid, int ld, int fe, float clamp_val, int exact)
{
    int a = blockIdx.y;
    if (a >= route->n_gpu0) return;
    int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= fe) return;

    const int tok = route->gpu0_toks[a];
    const int nb_ld = ld / 32;
    const size_t w1c = (size_t)fe * (ld / 2);
    const uint8_t* base = pool + (size_t)route->gpu0_slots[a] * expert_stride;
    float dot = exact
        ? mxfp4_dot_f32_warp(base + (size_t)row * (ld / 2), base + w1c + (size_t)row * nb_ld,
                             x_f32 + (size_t)tok * ld, nb_ld, lane)
        : mxfp4_dot_dp4a_warp(base + (size_t)row * (ld / 2), base + w1c + (size_t)row * nb_ld,
                              xq + (size_t)tok * nb_ld, nb_ld, lane);
    if (lane == 0) {
        float v = (clamp_val > 0.0f) ? (clamp_val * tanhf(dot / clamp_val)) : dot;
        mid[(size_t)a * fe + row] = (v > 0.0f) ? (v * v) : 0.0f;
    }
}

__global__ void gpu0_mxfp4_w2_parallel_kernel(
    const uint8_t* __restrict__ pool, size_t expert_stride,
    const Gpu0RouteBuf* __restrict__ route,
    const float* __restrict__ mid_f32, const GpuQActBlock32* __restrict__ mq,
    float* __restrict__ y_out, int ld, int fe, int exact)
{
    int a = blockIdx.y;
    if (a >= route->n_gpu0) return;
    int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= ld) return;

    const int tok = route->gpu0_toks[a];
    const size_t w1c = (size_t)fe * (ld / 2);
    const size_t w1s = (size_t)fe * (ld / 32);
    const size_t w2c = (size_t)ld * (fe / 2);
    const int nb_fe = fe / 32;

    const uint8_t* base = pool + (size_t)route->gpu0_slots[a] * expert_stride;
    const uint8_t* w2p  = base + w1c + w1s;
    const uint8_t* w2sp = w2p + w2c;
    float dot = exact
        ? mxfp4_dot_f32_warp(w2p + (size_t)row * (fe / 2), w2sp + (size_t)row * (fe / 32), mid_f32 + (size_t)a * fe, nb_fe, lane)
        : mxfp4_dot_dp4a_warp(w2p + (size_t)row * (fe / 2), w2sp + (size_t)row * (fe / 32), mq + (size_t)a * nb_fe, nb_fe, lane);
    if (lane == 0) atomicAdd(&y_out[(size_t)tok * ld + row], route->gpu0_wts[a] * dot);
}

void launch_moe_gpu0_mxfp4(
    const uint8_t* d_pool_gpu0, size_t expert_stride,
    const Gpu0RouteBuf* d_route,
    const float* d_latent,
    GpuQActBlock32* d_xq, float* d_mid, GpuQActBlock32* d_mq, float* d_y_gpu0,
    int latent_dim, int expert_hidden, float sqrelu_clamp, bool exact_mxfp4,
    cudaStream_t s, int T)
{
    CUDA_CHECK(cudaMemsetAsync(d_y_gpu0, 0, (size_t)T * latent_dim * sizeof(float), s));
    if (!d_pool_gpu0) return;
    const int max_a = T * kMaxTopK;
    if (!exact_mxfp4) {
        int nb = T * (latent_dim / 32);
        gpu0_quant_act_kernel<<<(nb + 3) / 4, 128, 0, s>>>(d_latent, d_xq, nb);
    }
    dim3 g1((expert_hidden + 3) / 4, max_a);
    gpu0_mxfp4_w1_kernel<<<g1, 128, 0, s>>>(
        d_pool_gpu0, expert_stride, d_route, d_latent, d_xq, d_mid,
        latent_dim, expert_hidden, sqrelu_clamp, exact_mxfp4 ? 1 : 0);
    if (!exact_mxfp4) {
        int max_nb = max_a * (expert_hidden / 32);
        gpu0_quant_mid_kernel<<<(max_nb + 3) / 4, 128, 0, s>>>(d_mid, d_mq, d_route, expert_hidden);
    }
    dim3 g2((latent_dim + 3) / 4, max_a);
    gpu0_mxfp4_w2_parallel_kernel<<<g2, 128, 0, s>>>(
        d_pool_gpu0, expert_stride, d_route, d_mid, d_mq, d_y_gpu0,
        latent_dim, expert_hidden, exact_mxfp4 ? 1 : 0);
}

__global__ void moe_join_and_norm_kernel(
    const float* __restrict__ y_gpu0,
    const DispatchSlot* __restrict__ slot,
    const uint32_t* __restrict__ d_seq,
    bool wait_gpu1, bool wait_cpu,
    const float* __restrict__ norm_w,
    float* __restrict__ out,
    int dim, float eps, int T)
{
    __shared__ int s_add_gpu1, s_add_cpu;
    if (threadIdx.x == 0) {
        if (slot) {
            uint32_t seq = *d_seq;
            if (wait_gpu1) { while (sys_ld_u32(&slot->gpu1_ack) != seq) {} }
            if (wait_cpu)  { while (sys_ld_u32(&slot->cpu_ack)  != seq) {} }
            __threadfence_system();
            s_add_gpu1 = (wait_gpu1 && sys_ld_i32(&slot->n_gpu1) > 0) ? 1 : 0;
            s_add_cpu  = (wait_cpu  && sys_ld_i32(&slot->n_cpu)  > 0) ? 1 : 0;
        } else {
            s_add_gpu1 = 0;
            s_add_cpu  = 0;
        }
    }
    __syncthreads();

    const bool add_gpu1 = s_add_gpu1 != 0;
    const bool add_cpu  = s_add_cpu  != 0;
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    __shared__ float s_sum[32];

    for (int t = 0; t < T; ++t) {
        const size_t off = (size_t)t * dim;
        float sq = 0.0f;
        for (int i = threadIdx.x; i < dim; i += blockDim.x) {
            float v = y_gpu0[off + i];
            if (add_gpu1) v += sys_ld_f32(&slot->y_gpu1[off + i]);
            if (add_cpu)  v += sys_ld_f32(&slot->y_cpu[off + i]);
            out[off + i] = v;
            sq += v * v;
        }
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, d);
        if (lane == 0) s_sum[wid] = sq;
        __syncthreads();
        if (wid == 0) {
            float tot = (lane < (blockDim.x >> 5)) ? s_sum[lane] : 0.0f;
            #pragma unroll
            for (int d = 16; d > 0; d >>= 1) tot += __shfl_down_sync(0xFFFFFFFFu, tot, d);
            if (lane == 0) s_sum[0] = rsqrtf(tot / (float)dim + eps);
        }
        __syncthreads();
        float inv = s_sum[0];
        for (int i = threadIdx.x; i < dim; i += blockDim.x) {
            out[off + i] = out[off + i] * inv * norm_w[i];
        }
        __syncthreads();
    }
}

void launch_moe_join_and_norm(
    const float* d_y_gpu0,
    const DispatchSlot* h_slot,
    const uint32_t* d_seq,
    bool wait_gpu1, bool wait_cpu,
    const float* d_routed_norm,
    float* d_out,
    int latent_dim, float eps,
    cudaStream_t s, int T)
{
    moe_join_and_norm_kernel<<<1, 256, 0, s>>>(
        d_y_gpu0, h_slot, d_seq, wait_gpu1, wait_cpu, d_routed_norm, d_out, latent_dim, eps, T);
}

// ============================================================================
// 6. MTP Shell & Argmax (T=1..4)
// ============================================================================
__global__ void mtp_fuse_eh_kernel(const uint16_t* emb_bf16, const float* h,
                                   const float* norm_e, const float* norm_h,
                                   float* fused, int dim, float eps)
{
    const int t = blockIdx.y;
    const uint16_t* et = emb_bf16 + (size_t)t * dim;
    const float*    ht = h        + (size_t)t * dim;
    float*          ft = fused    + (size_t)t * 2 * dim;

    __shared__ float se[32], sh[32];
    float sq_e = 0.0f, sq_h = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float ev = __uint_as_float((uint32_t)et[i] << 16);
        float hv = ht[i];
        ft[i] = ev;
        ft[dim + i] = hv;
        sq_e += ev * ev;
        sq_h += hv * hv;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sq_e += __shfl_down_sync(0xFFFFFFFFu, sq_e, off);
        sq_h += __shfl_down_sync(0xFFFFFFFFu, sq_h, off);
    }
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) { se[wid] = sq_e; sh[wid] = sq_h; }
    __syncthreads();
    if (wid == 0) {
        float te = (lane < (blockDim.x >> 5)) ? se[lane] : 0.0f;
        float th = (lane < (blockDim.x >> 5)) ? sh[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            te += __shfl_down_sync(0xFFFFFFFFu, te, off);
            th += __shfl_down_sync(0xFFFFFFFFu, th, off);
        }
        if (lane == 0) {
            se[0] = rsqrtf(te / (float)dim + eps);
            sh[0] = rsqrtf(th / (float)dim + eps);
        }
    }
    __syncthreads();
    float inve = se[0], invh = sh[0];
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        ft[i]       = ft[i]       * inve * norm_e[i];
        ft[dim + i] = ft[dim + i] * invh * norm_h[i];
    }
}

void launch_mtp_fuse_eh(const uint16_t* d_emb_bf16, const float* d_h,
                        const float* d_norm_e, const float* d_norm_h,
                        float* d_fused, int dim, float eps, cudaStream_t s, int T)
{
    dim3 g(1, T);
    mtp_fuse_eh_kernel<<<g, 256, 0, s>>>(d_emb_bf16, d_h, d_norm_e, d_norm_h, d_fused, dim, eps);
}

__global__ void argmax_kernel(const float* __restrict__ logits, int32_t* __restrict__ pick, int n) {
    const int t = blockIdx.y;
    const float* lt = logits + (size_t)t * n;

    __shared__ float s_val[32];
    __shared__ int32_t s_idx[32];
    float best_v = -FLT_MAX;
    int32_t best_i = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float v = lt[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
        int32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) { s_val[wid] = best_v; s_idx[wid] = best_i; }
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (blockDim.x >> 5)) ? s_val[lane] : -FLT_MAX;
        int32_t idx = (lane < (blockDim.x >> 5)) ? s_idx[lane] : 0;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, v, off);
            int32_t oi = __shfl_down_sync(0xFFFFFFFFu, idx, off);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        if (lane == 0) pick[t] = idx;
    }
}

void launch_argmax(const float* d_logits, int32_t* d_pick, int vocab_size, cudaStream_t s, int T) {
    dim3 g(1, T);
    argmax_kernel<<<g, 256, 0, s>>>(d_logits, d_pick, vocab_size);
}

// ============================================================================
// 7. Batched Prefill (T > 4): cuBLAS BF16 Tensor Core GEMM & Grouped MXFP4 MoE
// ============================================================================
__global__ void f32_to_bf16_kernel(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16(src[i]);
}

void launch_f32_to_bf16(const float* src, __nv_bfloat16* dst, int n, cudaStream_t s) {
    f32_to_bf16_kernel<<<(n + 255) / 256, 256, 0, s>>>(src, dst, n);
}

__global__ void q8s_to_bf16_kernel(const int8_t* __restrict__ q8, const __half* __restrict__ scales,
                                   __nv_bfloat16* __restrict__ dst, int rows, int cols)
{
    const size_t total = (size_t)rows * cols;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    float sc = __half2float(scales[idx >> 5]);
    dst[idx] = __float2bfloat16((float)q8[idx] * sc);
}

// Vectorized Q8S -> BF16 dequant: 1 thread processes 16 int8 elements (1 int4 load, 1 scale load!)
__global__ void q8s_to_bf16_vec16_kernel(const int8_t* __restrict__ q8, const __half* __restrict__ scales,
                                         __nv_bfloat16* __restrict__ dst, size_t total_vec16)
{
    const size_t vi = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (vi >= total_vec16) return;
    const float sc = __half2float(scales[vi >> 1]); // 32 elements per scale -> 2 vec16s per scale!
    const int4 v = reinterpret_cast<const int4*>(q8)[vi];
    int words[4] = {v.x, v.y, v.z, v.w};
    __nv_bfloat162* dst2 = reinterpret_cast<__nv_bfloat162*>(dst + vi * 16);
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        int wd = words[w];
        float f0 = (float)(int8_t)(wd & 0xFF) * sc;
        float f1 = (float)(int8_t)((wd >> 8) & 0xFF) * sc;
        float f2 = (float)(int8_t)((wd >> 16) & 0xFF) * sc;
        float f3 = (float)(int8_t)((wd >> 24) & 0xFF) * sc;
        dst2[w * 2 + 0] = __floats2bfloat162_rn(f0, f1);
        dst2[w * 2 + 1] = __floats2bfloat162_rn(f2, f3);
    }
}

void launch_q8s_to_bf16(const int8_t* q8, const __half* scales, __nv_bfloat16* dst, int rows, int cols, cudaStream_t s) {
    size_t total = (size_t)rows * cols;
    if ((total & 15) == 0) {
        size_t nv = total >> 4;
        int grid = (int)((nv + 255) / 256);
        q8s_to_bf16_vec16_kernel<<<grid, 256, 0, s>>>(q8, scales, dst, nv);
        return;
    }
    int grid = (int)((total + 255) / 256);
    q8s_to_bf16_kernel<<<grid, 256, 0, s>>>(q8, scales, dst, rows, cols);
}

void launch_dense_gemm(cublasHandle_t cublas, const DenseMat& W, const float* x, float* y, int T,
                       __nv_bfloat16* d_x_bf16, __nv_bfloat16* d_w_bf16, cudaStream_t s,
                       DenseQ8Act32* d_xq_scratch)
{
    if (T <= 4 || !cublas) {
        launch_bf16_matvec_T(W, x, y, T, s, d_xq_scratch, false);
        return;
    }
    const __nv_bfloat16* w_ptr = W.bf16;
    if (W.is_q8()) {
        launch_q8s_to_bf16(W.q8, W.scales, d_w_bf16, W.rows, W.cols, s);
        w_ptr = d_w_bf16;
    }
    launch_f32_to_bf16(x, d_x_bf16, T * W.cols, s);
    float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasSetStream(cublas, s));
    CUBLAS_CHECK(cublasGemmEx(
        cublas,
        CUBLAS_OP_T, CUBLAS_OP_N,
        W.rows, T, W.cols,
        &alpha,
        w_ptr,    CUDA_R_16BF, W.cols,
        d_x_bf16, CUDA_R_16BF, W.cols,
        &beta,
        y,        CUDA_R_32F,  W.rows,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

// Grouped GPU0 MXFP4 Prefill W1: blockIdx.y = unique expert job u, processes job.count tokens in chunks of 4!
__global__ void gpu0_mxfp4_prefill_w1_kernel(
    const uint8_t* __restrict__ pool, size_t expert_stride,
    const PrefillExpertJob* __restrict__ jobs, int n_jobs,
    const int32_t* __restrict__ pair_toks,
    const float* __restrict__ x_f32, const GpuQActBlock32* __restrict__ xq,
    float* __restrict__ mid, int ld, int fe, float clamp_val, int exact)
{
    int u = blockIdx.y;
    if (u >= n_jobs) return;
    int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= fe) return;

    const PrefillExpertJob job = jobs[u];
    const int nb_ld = ld / 32;
    const size_t w1c = (size_t)fe * (ld / 2);
    const uint8_t* base = pool + (size_t)job.slot * expert_stride;
    const uint8_t* crow = base + (size_t)row * (ld / 2);
    const uint8_t* srow = base + w1c + (size_t)row * nb_ld;
    const float inv_clamp = (clamp_val > 0.0f) ? (1.0f / clamp_val) : 0.0f;

    int c = 0;
    while (c < job.count) {
        int rem = job.count - c;
        int chunk = (rem >= 4) ? 4 : rem;
        float dots[4];
        if (!exact) {
            if (chunk == 1) {
                int tok = pair_toks[job.offset + c];
                dots[0] = mxfp4_dot_dp4a_warp(crow, srow, xq + (size_t)tok * nb_ld, nb_ld, lane);
            } else {
                const GpuQActBlock32* ptrs[4];
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    int tok = pair_toks[job.offset + c + (k < chunk ? k : 0)];
                    ptrs[k] = xq + (size_t)tok * nb_ld;
                }
                if      (chunk == 2) mxfp4_dot_dp4a_multi_warp<2>(crow, srow, ptrs, nb_ld, lane, dots);
                else if (chunk == 3) mxfp4_dot_dp4a_multi_warp<3>(crow, srow, ptrs, nb_ld, lane, dots);
                else                 mxfp4_dot_dp4a_multi_warp<4>(crow, srow, ptrs, nb_ld, lane, dots);
            }
        } else {
            if (chunk == 1) {
                int tok = pair_toks[job.offset + c];
                dots[0] = mxfp4_dot_f32_warp(crow, srow, x_f32 + (size_t)tok * ld, nb_ld, lane);
            } else {
                const float* ptrs[4];
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    int tok = pair_toks[job.offset + c + (k < chunk ? k : 0)];
                    ptrs[k] = x_f32 + (size_t)tok * ld;
                }
                if      (chunk == 2) mxfp4_dot_f32_multi_warp<2>(crow, srow, ptrs, nb_ld, lane, dots);
                else if (chunk == 3) mxfp4_dot_f32_multi_warp<3>(crow, srow, ptrs, nb_ld, lane, dots);
                else                 mxfp4_dot_f32_multi_warp<4>(crow, srow, ptrs, nb_ld, lane, dots);
            }
        }
        if (lane == 0) {
            for (int k = 0; k < chunk; ++k) {
                float v = (clamp_val > 0.0f) ? (clamp_val * tanhf(dots[k] * inv_clamp)) : dots[k];
                mid[(size_t)(job.offset + c + k) * fe + row] = (v > 0.0f) ? (v * v) : 0.0f;
            }
        }
        c += chunk;
    }
}

__global__ void gpu0_mxfp4_prefill_w2_kernel(
    const uint8_t* __restrict__ pool, size_t expert_stride,
    const PrefillExpertJob* __restrict__ jobs, int n_jobs,
    const int32_t* __restrict__ pair_toks, const float* __restrict__ pair_wts,
    const float* __restrict__ mid_f32, const GpuQActBlock32* __restrict__ mq,
    float* __restrict__ y_out, int ld, int fe, int exact)
{
    int u = blockIdx.y;
    if (u >= n_jobs) return;
    int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= ld) return;

    const PrefillExpertJob job = jobs[u];
    const size_t w1c = (size_t)fe * (ld / 2);
    const size_t w1s = (size_t)fe * (ld / 32);
    const size_t w2c = (size_t)ld * (fe / 2);
    const int nb_fe = fe / 32;

    const uint8_t* base = pool + (size_t)job.slot * expert_stride;
    const uint8_t* w2p  = base + w1c + w1s;
    const uint8_t* w2sp = w2p + w2c;
    const uint8_t* crow = w2p + (size_t)row * (fe / 2);
    const uint8_t* srow = w2sp + (size_t)row * nb_fe;

    int c = 0;
    while (c < job.count) {
        int rem = job.count - c;
        int chunk = (rem >= 4) ? 4 : rem;
        float dots[4];
        if (!exact) {
            if (chunk == 1) {
                dots[0] = mxfp4_dot_dp4a_warp(crow, srow, mq + (size_t)(job.offset + c) * nb_fe, nb_fe, lane);
            } else {
                const GpuQActBlock32* ptrs[4];
                #pragma unroll
                for (int k = 0; k < 4; ++k) ptrs[k] = mq + (size_t)(job.offset + c + (k < chunk ? k : 0)) * nb_fe;
                if      (chunk == 2) mxfp4_dot_dp4a_multi_warp<2>(crow, srow, ptrs, nb_fe, lane, dots);
                else if (chunk == 3) mxfp4_dot_dp4a_multi_warp<3>(crow, srow, ptrs, nb_fe, lane, dots);
                else                 mxfp4_dot_dp4a_multi_warp<4>(crow, srow, ptrs, nb_fe, lane, dots);
            }
        } else {
            if (chunk == 1) {
                dots[0] = mxfp4_dot_f32_warp(crow, srow, mid_f32 + (size_t)(job.offset + c) * fe, nb_fe, lane);
            } else {
                const float* ptrs[4];
                #pragma unroll
                for (int k = 0; k < 4; ++k) ptrs[k] = mid_f32 + (size_t)(job.offset + c + (k < chunk ? k : 0)) * fe;
                if      (chunk == 2) mxfp4_dot_f32_multi_warp<2>(crow, srow, ptrs, nb_fe, lane, dots);
                else if (chunk == 3) mxfp4_dot_f32_multi_warp<3>(crow, srow, ptrs, nb_fe, lane, dots);
                else                 mxfp4_dot_f32_multi_warp<4>(crow, srow, ptrs, nb_fe, lane, dots);
            }
        }
        if (lane == 0) {
            for (int k = 0; k < chunk; ++k) {
                int p = job.offset + c + k;
                atomicAdd(&y_out[(size_t)pair_toks[p] * ld + row], pair_wts[p] * dots[k]);
            }
        }
        c += chunk;
    }
}

void launch_moe_gpu0_prefill(
    const uint8_t* d_pool_gpu0, size_t expert_stride,
    const PrefillExpertJob* d_jobs, int n_jobs,
    const int32_t* d_pair_toks, const float* d_pair_wts, int n_pairs,
    const float* d_latent, int T,
    GpuQActBlock32* d_xq, float* d_mid, GpuQActBlock32* d_mq, float* d_y_gpu0,
    int latent_dim, int expert_hidden, float sqrelu_clamp, bool exact_mxfp4,
    cudaStream_t s)
{
    CUDA_CHECK(cudaMemsetAsync(d_y_gpu0, 0, (size_t)T * latent_dim * sizeof(float), s));
    if (!d_pool_gpu0 || n_jobs <= 0 || n_pairs <= 0) return;

    if (!exact_mxfp4) {
        int nb = T * (latent_dim / 32);
        gpu0_quant_act_kernel<<<(nb + 3) / 4, 128, 0, s>>>(d_latent, d_xq, nb);
    }
    dim3 g1((expert_hidden + 3) / 4, n_jobs);
    gpu0_mxfp4_prefill_w1_kernel<<<g1, 128, 0, s>>>(
        d_pool_gpu0, expert_stride, d_jobs, n_jobs, d_pair_toks,
        d_latent, d_xq, d_mid, latent_dim, expert_hidden, sqrelu_clamp, exact_mxfp4 ? 1 : 0);
    if (!exact_mxfp4) {
        int nb_m = n_pairs * (expert_hidden / 32);
        gpu0_quant_act_kernel<<<(nb_m + 3) / 4, 128, 0, s>>>(d_mid, d_mq, nb_m);
    }
    dim3 g2((latent_dim + 3) / 4, n_jobs);
    gpu0_mxfp4_prefill_w2_kernel<<<g2, 128, 0, s>>>(
        d_pool_gpu0, expert_stride, d_jobs, n_jobs, d_pair_toks, d_pair_wts,
        d_mid, d_mq, d_y_gpu0, latent_dim, expert_hidden, exact_mxfp4 ? 1 : 0);
}

__global__ void moe_add3_and_rmsnorm_kernel(
    const float* __restrict__ y0, const float* __restrict__ y1, const float* __restrict__ y2,
    int has_y1, int has_y2, const float* __restrict__ norm_w,
    float* __restrict__ out, int dim, float eps)
{
    const int t = blockIdx.y;
    const size_t off = (size_t)t * dim;
    __shared__ float s_sum[32];
    float sq = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = y0[off + i];
        if (has_y1) v += y1[off + i];
        if (has_y2) v += y2[off + i];
        out[off + i] = v;
        sq += v * v;
    }
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, d);
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) s_sum[wid] = sq;
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < (blockDim.x >> 5)) ? s_sum[lane] : 0.0f;
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) tot += __shfl_down_sync(0xFFFFFFFFu, tot, d);
        if (lane == 0) s_sum[0] = rsqrtf(tot / (float)dim + eps);
    }
    __syncthreads();
    float inv = s_sum[0];
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        out[off + i] = out[off + i] * inv * norm_w[i];
    }
}

void launch_moe_add3_and_rmsnorm(
    const float* y0, const float* y1, const float* y2,
    bool has_y1, bool has_y2,
    const float* norm_w, float* out,
    int latent_dim, float eps, int T, cudaStream_t s)
{
    dim3 g(1, T);
    moe_add3_and_rmsnorm_kernel<<<g, 256, 0, s>>>(
        y0, y1, y2, has_y1 ? 1 : 0, has_y2 ? 1 : 0, norm_w, out, latent_dim, eps);
}

// ============================================================================
// 8. High-Throughput Tensor Core MXFP4 Expert & GPU Top-K Prefill Kernels
// ============================================================================
// Coalesced 1-warp-per-token exact top-k router for batched prefill (saturates all 128 SMs, 100% coalesced reads!)
__global__ void router_topk_prefill_kernel(
    const float* __restrict__ logits, const float* __restrict__ biases,
    int32_t* __restrict__ topk_ids, float* __restrict__ topk_wts,
    int T, int n_experts, int topk, float routed_scale, int bias_on_logits)
{
    const int t    = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (t >= T) return;

    const float* lt = logits + (size_t)t * n_experts;
    // Each lane holds up to 16 experts (supports n_experts <= 512)
    float my_sc[16];
    float my_l[16];
    int   my_e[16];
    int   my_n = 0;
    for (int e = lane; e < n_experts; e += 32) {
        float l = lt[e];
        my_l[my_n]  = l;
        my_sc[my_n] = (bias_on_logits ? l : dev_sigmoid(l)) + biases[e];
        my_e[my_n]  = e;
        ++my_n;
    }

    int   best_id[kMaxTopK];
    float best_l[kMaxTopK];
    for (int k = 0; k < topk; ++k) {
        // Find max score across this lane's items
        float lv = -FLT_MAX;
        int   le = n_experts;
        int   li = -1;
        for (int i = 0; i < my_n; ++i) {
            if (my_sc[i] > lv || (my_sc[i] == lv && my_e[i] < le)) {
                lv = my_sc[i];
                le = my_e[i];
                li = i;
            }
        }
        // Warp-wide argmax (tie-break by smaller expert id)
        float wv = lv;
        int   we = le;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
            int   oe = __shfl_xor_sync(0xFFFFFFFFu, we, off);
            if (ov > wv || (ov == wv && oe < we)) { wv = ov; we = oe; }
        }
        // Broadcast winning logit and mask out winning item in owning lane
        float win_l = (le == we && li >= 0) ? my_l[li] : 0.0f;
        if (le == we && li >= 0) my_sc[li] = -FLT_MAX;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) win_l += __shfl_xor_sync(0xFFFFFFFFu, win_l, off);
        best_id[k] = we;
        best_l[k]  = win_l;
    }

    if (lane == 0) {
        float ls[kMaxTopK], m_ls = -FLT_MAX;
        for (int k = 0; k < topk; ++k) {
            ls[k] = dev_logsigmoid(best_l[k]);
            if (ls[k] > m_ls) m_ls = ls[k];
        }
        float den = 0.0f, wts[kMaxTopK];
        for (int k = 0; k < topk; ++k) { wts[k] = expf(ls[k] - m_ls); den += wts[k]; }
        float inv = routed_scale / den;
        for (int k = 0; k < topk; ++k) {
            topk_ids[(size_t)t * topk + k] = best_id[k];
            topk_wts[(size_t)t * topk + k] = wts[k] * inv;
        }
    }
}

void launch_router_topk_prefill(
    const float* d_logits, const float* d_biases,
    int32_t* d_topk_ids, float* d_topk_wts,
    int T, int n_experts, int topk, float routed_scale, bool bias_on_logits,
    cudaStream_t s)
{
    constexpr int warps = 4;
    router_topk_prefill_kernel<<<(T + warps - 1) / warps, warps * 32, 0, s>>>(
        d_logits, d_biases, d_topk_ids, d_topk_wts, T, n_experts, topk, routed_scale, bias_on_logits ? 1 : 0);
}

// Vectorized MXFP4 -> BF16 dequant: 1 thread decodes 16 bytes (32 elements = 1 block!) in a single uint4 load!
__global__ void mxfp4_dequant_bf16_kernel(
    const uint8_t* __restrict__ codes,
    const uint8_t* __restrict__ scales,
    __nv_bfloat16* __restrict__ out,
    size_t total_blocks32)
{
    const size_t blk = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (blk >= total_blocks32) return;
    const uint4 v = reinterpret_cast<const uint4*>(codes)[blk];
    const float sc = ue8m0_to_f32_dev(scales[blk]);
    uint32_t words[4] = {v.x, v.y, v.z, v.w};
    __nv_bfloat162* dst2 = reinterpret_cast<__nv_bfloat162*>(out + blk * 32);

    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        uint32_t wd = words[w];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t b = (wd >> (j * 8)) & 0xFFu;
            float f0 = e2m1_nib_to_f32(b & 0xFu) * sc;
            float f1 = e2m1_nib_to_f32(b >> 4)   * sc;
            dst2[w * 4 + j] = __floats2bfloat162_rn(f0, f1);
        }
    }
}

void launch_mxfp4_dequant_bf16(
    const uint8_t* codes, const uint8_t* scales, __nv_bfloat16* out,
    int rows, int cols, cudaStream_t s)
{
    size_t total_b = ((size_t)rows * cols) >> 5;
    int grid = (int)((total_b + 255) / 256);
    mxfp4_dequant_bf16_kernel<<<grid, 256, 0, s>>>(codes, scales, out, total_b);
}

__global__ void gather_f32_to_bf16_kernel(
    const float* __restrict__ x, const int32_t* __restrict__ toks,
    __nv_bfloat16* __restrict__ dst, int count, int dim)
{
    int c = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= count || i >= dim) return;
    int tok = toks[c];
    dst[(size_t)c * dim + i] = __float2bfloat16(x[(size_t)tok * dim + i]);
}

__global__ void sqrelu_f32_to_bf16_kernel(
    const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, int n, float clamp_val)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = src[i];
    if (clamp_val > 0.0f) v = clamp_val * tanhf(v / clamp_val);
    float o = (v > 0.0f) ? (v * v) : 0.0f;
    dst[i] = __float2bfloat16(o);
}

__global__ void scatter_add_f32_kernel(
    const float* __restrict__ src, const int32_t* __restrict__ toks, const float* __restrict__ wts,
    float* __restrict__ dst, int count, int dim)
{
    int c = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= count || i >= dim) return;
    int tok = toks[c];
    atomicAdd(&dst[(size_t)tok * dim + i], wts[c] * src[(size_t)c * dim + i]);
}

// ============================================================================
// 8b. Fast FP16 Tensor-Core DSA Scoring, Multi-Block 2-Pass FP16 Radix Top-K, & MQA Prefill
// ============================================================================
__global__ void f32_to_f16_kernel(const float* __restrict__ src, __half* __restrict__ dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i]);
}

__device__ __forceinline__ uint16_t f16_to_ordered_u16(__half h) {
    uint16_t u = __half_as_ushort(h);
    return (u & 0x8000u) ? (uint16_t)(~u) : (uint16_t)(u | 0x8000u);
}

// Coalesced FP16 dots [T, dsa_heads, max_n_keys] -> FP16 scores [T, max_n_keys]
// Halves GDDR6X bandwidth vs FP32 dots/scores and unrolls the dsa_heads==4 Nano fast path!
__global__ void dsa_score_reduce_f16_kernel(const __half* __restrict__ dots,
                                            const float* __restrict__ wi_raw,
                                            __half* __restrict__ scores,
                                            int base_pos, int max_n_keys,
                                            int dsa_heads, int dsa_head_dim)
{
    const int t = blockIdx.y;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const int n_keys = base_pos + t + 1;

    __shared__ float s_w[64];
    if (threadIdx.x < dsa_heads) {
        float w_scale = rsqrtf((float)(dsa_heads * dsa_head_dim));
        s_w[threadIdx.x] = wi_raw[(size_t)t * dsa_heads + threadIdx.x] * w_scale;
    }
    __syncthreads();

    if (j >= n_keys) return;
    const __half* base = dots + (size_t)t * dsa_heads * max_n_keys + j;
    float total = 0.0f;
    if (dsa_heads == 4) {
        float d0 = __half2float(base[(size_t)0 * max_n_keys]);
        float d1 = __half2float(base[(size_t)1 * max_n_keys]);
        float d2 = __half2float(base[(size_t)2 * max_n_keys]);
        float d3 = __half2float(base[(size_t)3 * max_n_keys]);
        if (d0 > 0.0f) total = fmaf(s_w[0], d0, total);
        if (d1 > 0.0f) total = fmaf(s_w[1], d1, total);
        if (d2 > 0.0f) total = fmaf(s_w[2], d2, total);
        if (d3 > 0.0f) total = fmaf(s_w[3], d3, total);
    } else {
        for (int h = 0; h < dsa_heads; ++h) {
            float d = __half2float(base[(size_t)h * max_n_keys]);
            if (d > 0.0f) total = fmaf(s_w[h], d, total);
        }
    }
    scores[(size_t)t * max_n_keys + j] = __float2half(total);
}

void launch_dsa_score_prefill(cublasHandle_t cublas,
                              const float* qi, const float* wi_raw, const __half* idx_k_cache,
                              __half* d_qi_f16, __half* d_dots_f16, __half* scores_f16,
                              int base_pos, int max_n_keys,
                              int dsa_heads, int dsa_head_dim, int T, cudaStream_t s)
{
    const int n_qi = T * dsa_heads * dsa_head_dim;
    f32_to_f16_kernel<<<(n_qi + 255) / 256, 256, 0, s>>>(qi, d_qi_f16, n_qi);

    float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasSetStream(cublas, s));
    CUBLAS_CHECK(cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        max_n_keys, T * dsa_heads, dsa_head_dim,
        &alpha,
        idx_k_cache, CUDA_R_16F, dsa_head_dim,
        d_qi_f16,    CUDA_R_16F, dsa_head_dim,
        &beta,
        d_dots_f16,  CUDA_R_16F, max_n_keys,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

    dim3 g((max_n_keys + 255) / 256, T);
    dsa_score_reduce_f16_kernel<<<g, 256, 0, s>>>(
        d_dots_f16, wi_raw, scores_f16, base_pos, max_n_keys, dsa_heads, dsa_head_dim);
}

// Single-block 2-pass (8+8 bit) warp-aggregated FP16 radix top-k (used when T >= 64 or max_n_keys <= 16384)
__global__ void dsa_topk_f16_single_kernel(const __half* __restrict__ scores,
                                           int32_t* __restrict__ sel_pos,
                                           int base_pos, int max_n_keys, int topk)
{
    const int t = blockIdx.y;
    const int n_keys = base_pos + t + 1;
    if (n_keys <= topk) return;

    const __half* sc_t = scores  + (size_t)t * max_n_keys;
    int32_t*      sp_t = sel_pos + (size_t)t * topk;
    const int tid  = threadIdx.x; // 0..511
    const int lane = tid & 31;

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_hi_byte, s_thresh, s_out_idx;
    __shared__ int      s_rem;

    // Pass 1: high byte (bits 15..8)
    if (tid < 256) s_hist[tid] = 0u;
    __syncthreads();

    for (int i = tid; i < n_keys; i += 512) {
        const uint32_t active = __activemask();
        const uint32_t bin = (uint32_t)(f16_to_ordered_u16(sc_t[i]) >> 8);
        const uint32_t match = __match_any_sync(active, bin);
        if (lane == (__ffs(match) - 1)) atomicAdd(&s_hist[bin], __popc(match));
    }
    __syncthreads();

    if (tid == 0) {
        uint32_t acc = 0u;
        for (int b = 255; b >= 0; --b) {
            uint32_t c = s_hist[b];
            if (acc + c >= (uint32_t)topk) {
                s_hi_byte = (uint32_t)b;
                s_rem     = topk - (int)acc;
                break;
            }
            acc += c;
        }
    }
    __syncthreads();

    // Pass 2: low byte (bits 7..0) for elements matching hi_byte
    const uint32_t hi = s_hi_byte;
    if (tid < 256) s_hist[tid] = 0u;
    __syncthreads();

    for (int i = tid; i < n_keys; i += 512) {
        const uint32_t active = __activemask();
        const uint16_t u = f16_to_ordered_u16(sc_t[i]);
        const bool ok = ((uint32_t)(u >> 8) == hi);
        const uint32_t ballot = __ballot_sync(active, ok);
        if (ok) {
            const uint32_t bin = (uint32_t)(u & 0xFFu);
            const uint32_t match = __match_any_sync(ballot, bin);
            if (lane == (__ffs(match) - 1)) atomicAdd(&s_hist[bin], __popc(match));
        }
    }
    __syncthreads();

    if (tid == 0) {
        uint32_t acc = 0u;
        const uint32_t rem = (uint32_t)s_rem;
        uint32_t lo = 0u;
        for (int b = 255; b >= 0; --b) {
            uint32_t c = s_hist[b];
            if (acc + c >= rem) { lo = (uint32_t)b; break; }
            acc += c;
        }
        s_thresh  = (hi << 8) | lo;
        s_out_idx = 0u;
    }
    __syncthreads();

    const uint16_t thresh = (uint16_t)s_thresh;

    // Scatter strictly greater (u > thresh)
    for (int i = tid; i < n_keys; i += 512) {
        const uint32_t active = __activemask();
        const bool gt = (f16_to_ordered_u16(sc_t[i]) > thresh);
        const uint32_t ballot = __ballot_sync(active, gt);
        if (gt) {
            const int cnt  = __popc(ballot);
            const int rank = __popc(ballot & ((1u << lane) - 1u));
            uint32_t base_dst = 0u;
            if (rank == 0) base_dst = atomicAdd(&s_out_idx, (uint32_t)cnt);
            base_dst = __shfl_sync(ballot, base_dst, __ffs(ballot) - 1);
            const uint32_t dst = base_dst + (uint32_t)rank;
            if ((int)dst < topk) sp_t[dst] = i;
        }
    }
    __syncthreads();

    // Scatter equal (u == thresh) with atomic early-exit check (race-free under CUDA memory model)
    for (int i = tid; i < n_keys; i += 512) {
        if (atomicAdd(&s_out_idx, 0u) >= (uint32_t)topk) break;
        const uint32_t active = __activemask();
        const bool eq = (f16_to_ordered_u16(sc_t[i]) == thresh);
        const uint32_t ballot = __ballot_sync(active, eq);
        if (eq) {
            const int cnt  = __popc(ballot);
            const int rank = __popc(ballot & ((1u << lane) - 1u));
            uint32_t base_dst = 0u;
            if (rank == 0) base_dst = atomicAdd(&s_out_idx, (uint32_t)cnt);
            base_dst = __shfl_sync(ballot, base_dst, __ffs(ballot) - 1);
            const uint32_t dst = base_dst + (uint32_t)rank;
            if ((int)dst < topk) sp_t[dst] = i;
        }
    }
}

// Multi-block 2-pass FP16 radix top-k (saturates all 128 SMs even at 300K-1M context where T=19..39!)
// d_tk_meta layout per token t (4 uint32s): [0]=hi_byte, [1]=rem_after_hi, [2]=thresh_u16, [3]=out_idx
__global__ void dsa_topk_f16_hist_hi_mb_kernel(const __half* __restrict__ scores,
                                               uint32_t* __restrict__ g_hist,
                                               int base_pos, int max_n_keys, int topk, int n_splits)
{
    const int t = blockIdx.y;
    const int s = blockIdx.x;
    const int n_keys = base_pos + t + 1;
    if (n_keys <= topk) return;

    const int chunk = (n_keys + n_splits - 1) / n_splits;
    const int beg = s * chunk;
    const int end = min(n_keys, beg + chunk);
    if (beg >= end) return;

    const __half* sc_t = scores + (size_t)t * max_n_keys;
    const int tid  = threadIdx.x; // 0..511
    const int lane = tid & 31;

    __shared__ uint32_t s_hist[256];
    if (tid < 256) s_hist[tid] = 0u;
    __syncthreads();

    for (int i = beg + tid; i < end; i += 512) {
        const uint32_t active = __activemask();
        const uint32_t bin = (uint32_t)(f16_to_ordered_u16(sc_t[i]) >> 8);
        const uint32_t match = __match_any_sync(active, bin);
        if (lane == (__ffs(match) - 1)) atomicAdd(&s_hist[bin], __popc(match));
    }
    __syncthreads();

    if (tid < 256 && s_hist[tid] > 0u) {
        atomicAdd(&g_hist[(size_t)t * 256 + tid], s_hist[tid]);
    }
}

__global__ void dsa_topk_f16_resolve_hi_mb_kernel(uint32_t* __restrict__ g_hist,
                                                  uint32_t* __restrict__ g_meta,
                                                  int base_pos, int topk)
{
    const int t = blockIdx.y;
    const int n_keys = base_pos + t + 1;
    if (n_keys <= topk) return;
    uint32_t* ht = g_hist + (size_t)t * 256;
    if (threadIdx.x == 0) {
        uint32_t acc = 0u;
        uint32_t hi = 0u;
        uint32_t rem = (uint32_t)topk;
        for (int b = 255; b >= 0; --b) {
            uint32_t c = ht[b];
            if (acc + c >= (uint32_t)topk) {
                hi  = (uint32_t)b;
                rem = (uint32_t)topk - acc;
                break;
            }
            acc += c;
        }
        g_meta[(size_t)t * 4 + 0] = hi;
        g_meta[(size_t)t * 4 + 1] = rem;
    }
    __syncthreads();
    ht[threadIdx.x] = 0u; // reset histogram for Pass 2!
}

__global__ void dsa_topk_f16_hist_lo_mb_kernel(const __half* __restrict__ scores,
                                               uint32_t* __restrict__ g_hist,
                                               const uint32_t* __restrict__ g_meta,
                                               int base_pos, int max_n_keys, int topk, int n_splits)
{
    const int t = blockIdx.y;
    const int s = blockIdx.x;
    const int n_keys = base_pos + t + 1;
    if (n_keys <= topk) return;

    const int chunk = (n_keys + n_splits - 1) / n_splits;
    const int beg = s * chunk;
    const int end = min(n_keys, beg + chunk);
    if (beg >= end) return;

    const uint32_t hi = g_meta[(size_t)t * 4 + 0];
    const __half* sc_t = scores + (size_t)t * max_n_keys;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;

    __shared__ uint32_t s_hist[256];
    if (tid < 256) s_hist[tid] = 0u;
    __syncthreads();

    for (int i = beg + tid; i < end; i += 512) {
        const uint32_t active = __activemask();
        const uint16_t u = f16_to_ordered_u16(sc_t[i]);
        const bool ok = ((uint32_t)(u >> 8) == hi);
        const uint32_t ballot = __ballot_sync(active, ok);
        if (ok) {
            const uint32_t bin = (uint32_t)(u & 0xFFu);
            const uint32_t match = __match_any_sync(ballot, bin);
            if (lane == (__ffs(match) - 1)) atomicAdd(&s_hist[bin], __popc(match));
        }
    }
    __syncthreads();

    if (tid < 256 && s_hist[tid] > 0u) {
        atomicAdd(&g_hist[(size_t)t * 256 + tid], s_hist[tid]);
    }
}

__global__ void dsa_topk_f16_resolve_lo_mb_kernel(const uint32_t* __restrict__ g_hist,
                                                  uint32_t* __restrict__ g_meta,
                                                  int base_pos, int topk)
{
    const int t = blockIdx.y;
    const int n_keys = base_pos + t + 1;
    if (n_keys <= topk) return;
    if (threadIdx.x == 0) {
        const uint32_t* ht = g_hist + (size_t)t * 256;
        const uint32_t hi  = g_meta[(size_t)t * 4 + 0];
        const uint32_t rem = g_meta[(size_t)t * 4 + 1];
        uint32_t acc = 0u;
        uint32_t lo = 0u;
        for (int b = 255; b >= 0; --b) {
            uint32_t c = ht[b];
            if (acc + c >= rem) { lo = (uint32_t)b; break; }
            acc += c;
        }
        g_meta[(size_t)t * 4 + 2] = (hi << 8) | lo;
        g_meta[(size_t)t * 4 + 3] = 0u; // out_idx
    }
}

__global__ void dsa_topk_f16_scatter_mb_kernel(const __half* __restrict__ scores,
                                               int32_t* __restrict__ sel_pos,
                                               uint32_t* __restrict__ g_meta,
                                               int base_pos, int max_n_keys, int topk,
                                               int n_splits, int equal_pass)
{
    const int t = blockIdx.y;
    const int s = blockIdx.x;
    const int n_keys = base_pos + t + 1;
    if (n_keys <= topk) return;

    uint32_t* out_idx_ptr = &g_meta[(size_t)t * 4 + 3];
    if (equal_pass && atomicAdd(out_idx_ptr, 0u) >= (uint32_t)topk) return;

    const int chunk = (n_keys + n_splits - 1) / n_splits;
    const int beg = s * chunk;
    const int end = min(n_keys, beg + chunk);
    if (beg >= end) return;

    const uint16_t thresh = (uint16_t)g_meta[(size_t)t * 4 + 2];
    const __half* sc_t = scores  + (size_t)t * max_n_keys;
    int32_t*      sp_t = sel_pos + (size_t)t * topk;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;

    for (int i = beg + tid; i < end; i += 512) {
        if (equal_pass && atomicAdd(out_idx_ptr, 0u) >= (uint32_t)topk) break;
        const uint32_t active = __activemask();
        const uint16_t u = f16_to_ordered_u16(sc_t[i]);
        const bool match = equal_pass ? (u == thresh) : (u > thresh);
        const uint32_t ballot = __ballot_sync(active, match);
        if (match) {
            const int cnt  = __popc(ballot);
            const int rank = __popc(ballot & ((1u << lane) - 1u));
            uint32_t base_dst = 0u;
            if (rank == 0) base_dst = atomicAdd(out_idx_ptr, (uint32_t)cnt);
            base_dst = __shfl_sync(ballot, base_dst, __ffs(ballot) - 1);
            const uint32_t dst = base_dst + (uint32_t)rank;
            if ((int)dst < topk) sp_t[dst] = i;
        }
    }
}

void launch_dsa_topk_prefill(const __half* scores_f16, int32_t* sel_pos,
                             uint32_t* d_tk_hist, uint32_t* d_tk_meta,
                             int base_pos, int max_n_keys, int topk, int T, cudaStream_t s)
{
    if (T >= 64 || max_n_keys <= 16384 || !d_tk_hist || !d_tk_meta) {
        dim3 g(1, T);
        dsa_topk_f16_single_kernel<<<g, 512, 0, s>>>(scores_f16, sel_pos, base_pos, max_n_keys, topk);
        return;
    }
    // Multi-block split so total grid >= 128 blocks (100% SM saturation at 100K-1M context!)
    int n_splits = (128 + T - 1) / T;
    if (n_splits < 2) n_splits = 2;
    if (n_splits > 16) n_splits = 16;

    CUDA_CHECK(cudaMemsetAsync(d_tk_hist, 0, (size_t)T * 256 * sizeof(uint32_t), s));
    dim3 g_mb(n_splits, T);
    dim3 g_1(1, T);
    dsa_topk_f16_hist_hi_mb_kernel<<<g_mb, 512, 0, s>>>(scores_f16, d_tk_hist, base_pos, max_n_keys, topk, n_splits);
    dsa_topk_f16_resolve_hi_mb_kernel<<<g_1, 256, 0, s>>>(d_tk_hist, d_tk_meta, base_pos, topk);
    dsa_topk_f16_hist_lo_mb_kernel<<<g_mb, 512, 0, s>>>(scores_f16, d_tk_hist, d_tk_meta, base_pos, max_n_keys, topk, n_splits);
    dsa_topk_f16_resolve_lo_mb_kernel<<<g_1, 32, 0, s>>>(d_tk_hist, d_tk_meta, base_pos, topk);
    dsa_topk_f16_scatter_mb_kernel<<<g_mb, 512, 0, s>>>(scores_f16, sel_pos, d_tk_meta, base_pos, max_n_keys, topk, n_splits, 0);
    dsa_topk_f16_scatter_mb_kernel<<<g_mb, 512, 0, s>>>(scores_f16, sel_pos, d_tk_meta, base_pos, max_n_keys, topk, n_splits, 1);
}

// 1-Pass Shared-KV MQA Flash-Prefill:
// 1 block per query token t, 1 warp per query head (16 warps = 512 threads on Nano).
// Loads BK=16 K/V rows ONCE into shared memory for ALL 16 query heads -> 16x less KV bandwidth,
// 16x fewer barriers, ZERO split buffer, ZERO reduce pass, ZERO host syncs!
template <int HEAD_DIM>
__global__ void sdsa_attn_mqa_prefill_kernel(const float* __restrict__ q,
                                             const __half* __restrict__ k_cache,
                                             const __half* __restrict__ v_cache,
                                             const int32_t* __restrict__ sel_pos,
                                             int base_pos, int dsa_topk,
                                             float* __restrict__ attn_out,
                                             int n_heads)
{
    constexpr int BK    = 16;
    constexpr int D_PER = HEAD_DIM / 32;

    const int t    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int h    = tid >> 5;
    const int lane = tid & 31;
    if (h >= n_heads) return;

    const int n_keys = base_pos + t + 1;
    const bool use_sparse = (n_keys > dsa_topk);
    const int n_sel = use_sparse ? dsa_topk : n_keys;
    const int32_t* sp_t = sel_pos + (size_t)t * dsa_topk;

    const float* q_ptr = q + ((size_t)t * n_heads + h) * HEAD_DIM;
    const float inv_sqrt_hd = rsqrtf((float)HEAD_DIM);
    float qv[D_PER];
    float ov[D_PER];
    #pragma unroll
    for (int r = 0; r < D_PER; ++r) {
        qv[r] = q_ptr[lane + r * 32] * inv_sqrt_hd;
        ov[r] = 0.0f;
    }

    __shared__ __half  s_k[BK * HEAD_DIM];
    __shared__ __half  s_v[BK * HEAD_DIM];
    __shared__ int32_t s_idx[BK];

    float m = -FLT_MAX;
    float l = 0.0f;

    for (int base = 0; base < n_sel; base += BK) {
        const int cnt = (base + BK <= n_sel) ? BK : (n_sel - base);
        if (tid < cnt) {
            s_idx[tid] = use_sparse ? sp_t[base + tid] : (base + tid);
        }
        __syncthreads();

        const int tot = cnt * HEAD_DIM;
        for (int idx = tid; idx < tot; idx += blockDim.x) {
            int k_i = idx / HEAD_DIM;
            int d_i = idx & (HEAD_DIM - 1);
            int pj  = s_idx[k_i];
            s_k[idx] = k_cache[(size_t)pj * HEAD_DIM + d_i];
            s_v[idx] = v_cache[(size_t)pj * HEAD_DIM + d_i];
        }
        __syncthreads();

        for (int k_i = 0; k_i < cnt; ++k_i) {
            const __half* kk = s_k + k_i * HEAD_DIM;
            float sc = 0.0f;
            #pragma unroll
            for (int r = 0; r < D_PER; ++r) {
                sc = fmaf(qv[r], __half2float(kk[lane + r * 32]), sc);
            }
            sc += __shfl_xor_sync(0xFFFFFFFFu, sc, 16);
            sc += __shfl_xor_sync(0xFFFFFFFFu, sc, 8);
            sc += __shfl_xor_sync(0xFFFFFFFFu, sc, 4);
            sc += __shfl_xor_sync(0xFFFFFFFFu, sc, 2);
            sc += __shfl_xor_sync(0xFFFFFFFFu, sc, 1);

            float m_new = fmaxf(m, sc);
            float alpha = (m == -FLT_MAX) ? 0.0f : expf(m - m_new);
            float beta  = expf(sc - m_new);
            const __half* vv = s_v + k_i * HEAD_DIM;
            #pragma unroll
            for (int r = 0; r < D_PER; ++r) {
                ov[r] = ov[r] * alpha + beta * __half2float(vv[lane + r * 32]);
            }
            l = l * alpha + beta;
            m = m_new;
        }
        __syncthreads();
    }

    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    float* out_ptr = attn_out + ((size_t)t * n_heads + h) * HEAD_DIM;
    #pragma unroll
    for (int r = 0; r < D_PER; ++r) {
        out_ptr[lane + r * 32] = ov[r] * inv_l;
    }
}

void launch_sdsa_attn_prefill(const float* q, const __half* k_cache, const __half* v_cache,
                              const int32_t* sel_pos, int base_pos, int dsa_topk,
                              float* attn_out, int n_heads, int head_dim, int T, cudaStream_t s)
{
    const int threads = n_heads * 32;
    if (head_dim == 32) {
        sdsa_attn_mqa_prefill_kernel<32><<<T, threads, 0, s>>>(
            q, k_cache, v_cache, sel_pos, base_pos, dsa_topk, attn_out, n_heads);
    } else if (head_dim == 64) {
        sdsa_attn_mqa_prefill_kernel<64><<<T, threads, 0, s>>>(
            q, k_cache, v_cache, sel_pos, base_pos, dsa_topk, attn_out, n_heads);
    } else if (head_dim == 128) {
        sdsa_attn_mqa_prefill_kernel<128><<<T, threads, 0, s>>>(
            q, k_cache, v_cache, sel_pos, base_pos, dsa_topk, attn_out, n_heads);
    } else if (head_dim == 256) {
        sdsa_attn_mqa_prefill_kernel<256><<<T, threads, 0, s>>>(
            q, k_cache, v_cache, sel_pos, base_pos, dsa_topk, attn_out, n_heads);
    } else {
        throw std::runtime_error(strfmt("launch_sdsa_attn_prefill: unsupported head_dim=%d", head_dim));
    }
}

// 1-Pass Shared-KV MQA Flash-Prefill for Block-32 Q8_0 KV cache (half smem + half global KV bandwidth!)
template <int HEAD_DIM>
__global__ void sdsa_attn_mqa_prefill_q8_kernel(const float* __restrict__ q,
                                                const int8_t* __restrict__ k_q8, const __half* __restrict__ k_sc,
                                                const int8_t* __restrict__ v_q8, const __half* __restrict__ v_sc,
                                                const int32_t* __restrict__ sel_pos,
                                                int base_pos, int dsa_topk,
                                                float* __restrict__ attn_out,
                                                int n_heads)
{
    constexpr int BK    = 16;
    constexpr int D_PER = HEAD_DIM / 32; // also == number of block-32 scales per row!

    const int t    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int h    = tid >> 5;
    const int lane = tid & 31;
    if (h >= n_heads) return;

    const int n_keys = base_pos + t + 1;
    const bool use_sparse = (n_keys > dsa_topk);
    const int n_sel = use_sparse ? dsa_topk : n_keys;
    const int32_t* sp_t = sel_pos + (size_t)t * dsa_topk;

    const float* q_ptr = q + ((size_t)t * n_heads + h) * HEAD_DIM;
    const float inv_sqrt_hd = rsqrtf((float)HEAD_DIM);
    float qv[D_PER];
    float ov[D_PER];
    #pragma unroll
    for (int r = 0; r < D_PER; ++r) {
        qv[r] = q_ptr[lane + r * 32] * inv_sqrt_hd;
        ov[r] = 0.0f;
    }

    __shared__ int8_t  s_k[BK * HEAD_DIM];
    __shared__ int8_t  s_v[BK * HEAD_DIM];
    __shared__ __half  s_ks[BK * D_PER];
    __shared__ __half  s_vs[BK * D_PER];
    __shared__ int32_t s_idx[BK];

    float m = -FLT_MAX;
    float l = 0.0f;

    for (int base = 0; base < n_sel; base += BK) {
        const int cnt = (base + BK <= n_sel) ? BK : (n_sel - base);
        if (tid < cnt) {
            s_idx[tid] = use_sparse ? sp_t[base + tid] : (base + tid);
        }
        __syncthreads();

        const int tot = cnt * HEAD_DIM;
        for (int idx = tid; idx < tot; idx += blockDim.x) {
            int k_i = idx / HEAD_DIM;
            int d_i = idx & (HEAD_DIM - 1);
            int pj  = s_idx[k_i];
            s_k[idx] = k_q8[(size_t)pj * HEAD_DIM + d_i];
            s_v[idx] = v_q8[(size_t)pj * HEAD_DIM + d_i];
        }
        const int tot_sc = cnt * D_PER;
        for (int idx = tid; idx < tot_sc; idx += blockDim.x) {
            int k_i = idx / D_PER;
            int b_i = idx - k_i * D_PER;
            int pj  = s_idx[k_i];
            s_ks[idx] = k_sc[(size_t)pj * D_PER + b_i];
            s_vs[idx] = v_sc[(size_t)pj * D_PER + b_i];
        }
        __syncthreads();

        for (int k_i = 0; k_i < cnt; ++k_i) {
            const int8_t* kk  = s_k  + k_i * HEAD_DIM;
            const __half* kks = s_ks + k_i * D_PER;
            float sc = 0.0f;
            #pragma unroll
            for (int r = 0; r < D_PER; ++r) {
                sc = fmaf(qv[r], (float)kk[lane + r * 32] * __half2float(kks[r]), sc);
            }
            sc += __shfl_xor_sync(0xFFFFFFFFu, sc, 16);
            sc += __shfl_xor_sync(0xFFFFFFFFu, sc, 8);
            sc += __shfl_xor_sync(0xFFFFFFFFu, sc, 4);
            sc += __shfl_xor_sync(0xFFFFFFFFu, sc, 2);
            sc += __shfl_xor_sync(0xFFFFFFFFu, sc, 1);

            float m_new = fmaxf(m, sc);
            float alpha = (m == -FLT_MAX) ? 0.0f : expf(m - m_new);
            float beta  = expf(sc - m_new);
            const int8_t* vv  = s_v  + k_i * HEAD_DIM;
            const __half* vvs = s_vs + k_i * D_PER;
            #pragma unroll
            for (int r = 0; r < D_PER; ++r) {
                ov[r] = ov[r] * alpha + beta * ((float)vv[lane + r * 32] * __half2float(vvs[r]));
            }
            l = l * alpha + beta;
            m = m_new;
        }
        __syncthreads();
    }

    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    float* out_ptr = attn_out + ((size_t)t * n_heads + h) * HEAD_DIM;
    #pragma unroll
    for (int r = 0; r < D_PER; ++r) {
        out_ptr[lane + r * 32] = ov[r] * inv_l;
    }
}

void launch_sdsa_attn_prefill_q8(const float* q,
                                 const int8_t* k_q8, const __half* k_sc,
                                 const int8_t* v_q8, const __half* v_sc,
                                 const int32_t* sel_pos, int base_pos, int dsa_topk,
                                 float* attn_out, int n_heads, int head_dim, int T, cudaStream_t s)
{
    const int threads = n_heads * 32;
    if (head_dim == 32) {
        sdsa_attn_mqa_prefill_q8_kernel<32><<<T, threads, 0, s>>>(
            q, k_q8, k_sc, v_q8, v_sc, sel_pos, base_pos, dsa_topk, attn_out, n_heads);
    } else if (head_dim == 64) {
        sdsa_attn_mqa_prefill_q8_kernel<64><<<T, threads, 0, s>>>(
            q, k_q8, k_sc, v_q8, v_sc, sel_pos, base_pos, dsa_topk, attn_out, n_heads);
    } else if (head_dim == 128) {
        sdsa_attn_mqa_prefill_q8_kernel<128><<<T, threads, 0, s>>>(
            q, k_q8, k_sc, v_q8, v_sc, sel_pos, base_pos, dsa_topk, attn_out, n_heads);
    } else if (head_dim == 256) {
        sdsa_attn_mqa_prefill_q8_kernel<256><<<T, threads, 0, s>>>(
            q, k_q8, k_sc, v_q8, v_sc, sel_pos, base_pos, dsa_topk, attn_out, n_heads);
    } else {
        throw std::runtime_error(strfmt("launch_sdsa_attn_prefill_q8: unsupported head_dim=%d", head_dim));
    }
}

// Fused W1 + W2 MXFP4 -> BF16 dequant in ONE kernel launch (cuts 35,000+ WDDM launches per 12K prefill!)
__global__ void mxfp4_dequant_both_bf16_kernel(
    const uint8_t* __restrict__ w1_codes, const uint8_t* __restrict__ w1_scales,
    const uint8_t* __restrict__ w2_codes, const uint8_t* __restrict__ w2_scales,
    __nv_bfloat16* __restrict__ out_w1,   __nv_bfloat16* __restrict__ out_w2,
    size_t blocks_per_mat)
{
    const size_t gid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = blocks_per_mat * 2;
    if (gid >= total) return;
    const bool is_w2 = (gid >= blocks_per_mat);
    const size_t blk = is_w2 ? (gid - blocks_per_mat) : gid;
    const uint8_t* codes  = is_w2 ? w2_codes  : w1_codes;
    const uint8_t* scales = is_w2 ? w2_scales : w1_scales;
    __nv_bfloat16* out    = is_w2 ? out_w2    : out_w1;

    const uint4 v = reinterpret_cast<const uint4*>(codes)[blk];
    const float sc = ue8m0_to_f32_dev(scales[blk]);
    uint32_t words[4] = {v.x, v.y, v.z, v.w};
    __nv_bfloat162* dst2 = reinterpret_cast<__nv_bfloat162*>(out + blk * 32);

    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        uint32_t wd = words[w];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t b = (wd >> (j * 8)) & 0xFFu;
            float f0 = e2m1_nib_to_f32(b & 0xFu) * sc;
            float f1 = e2m1_nib_to_f32(b >> 4)   * sc;
            dst2[w * 4 + j] = __floats2bfloat162_rn(f0, f1);
        }
    }
}

void launch_mxfp4_expert_tc(
    cublasHandle_t cublas,
    const uint8_t* d_exp_raw,
    const int32_t* d_toks, const float* d_wts, int count,
    const float* d_latent, float* d_y_out,
    __nv_bfloat16* d_w_bf16, __nv_bfloat16* d_act_bf16,
    float* d_mid_f32, float* d_out_f32,
    int latent_dim, int expert_hidden, float sqrelu_clamp,
    cudaStream_t s)
{
    if (count <= 0) return;
    const size_t mat_elems = (size_t)expert_hidden * latent_dim;
    const size_t w1c = mat_elems / 2;
    const size_t w1s = mat_elems / 32;
    const size_t w2c = mat_elems / 2;
    const uint8_t* w1_codes  = d_exp_raw;
    const uint8_t* w1_scales = d_exp_raw + w1c;
    const uint8_t* w2_codes  = w1_scales + w1s;
    const uint8_t* w2_scales = w2_codes + w2c;
    __nv_bfloat16* d_w1_bf16 = d_w_bf16;
    __nv_bfloat16* d_w2_bf16 = d_w_bf16 + mat_elems;

    // 1. Gather input rows -> BF16 [count, latent_dim]
    dim3 g_g((latent_dim + 255) / 256, count);
    gather_f32_to_bf16_kernel<<<g_g, 256, 0, s>>>(d_latent, d_toks, d_act_bf16, count, latent_dim);

    // 2. Fused dequant W1 + W2 -> BF16 in ONE kernel launch!
    const size_t blk_per_mat = mat_elems >> 5;
    mxfp4_dequant_both_bf16_kernel<<<(int)((blk_per_mat * 2 + 255) / 256), 256, 0, s>>>(
        w1_codes, w1_scales, w2_codes, w2_scales, d_w1_bf16, d_w2_bf16, blk_per_mat);

    // 3. W1 Tensor Core GEMM -> d_mid_f32 [count, expert_hidden]
    float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        expert_hidden, count, latent_dim,
        &alpha,
        d_w1_bf16,  CUDA_R_16BF, latent_dim,
        d_act_bf16, CUDA_R_16BF, latent_dim,
        &beta,
        d_mid_f32,  CUDA_R_32F,  expert_hidden,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

    // 4. Fused clamped sqrelu + F32->BF16 [count, expert_hidden]
    int n_mid = count * expert_hidden;
    sqrelu_f32_to_bf16_kernel<<<(n_mid + 255) / 256, 256, 0, s>>>(d_mid_f32, d_act_bf16, n_mid, sqrelu_clamp);

    // 5. W2 Tensor Core GEMM -> d_out_f32 [count, latent_dim]
    CUBLAS_CHECK(cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        latent_dim, count, expert_hidden,
        &alpha,
        d_w2_bf16,  CUDA_R_16BF, expert_hidden,
        d_act_bf16, CUDA_R_16BF, expert_hidden,
        &beta,
        d_out_f32,  CUDA_R_32F,  latent_dim,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

    // 6. Weighted scatter-add into d_y_out[tok, latent_dim]
    scatter_add_f32_kernel<<<g_g, 256, 0, s>>>(d_out_f32, d_toks, d_wts, d_y_out, count, latent_dim);
}

} // namespace mistral5
