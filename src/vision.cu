#include "vision.h"
#include "common.h"
#include "cuda_util.h"
#include "kernels.h"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cfloat>
#include <cstdio>
#include <cstring>

namespace mistral5 {

namespace {

// Interleaved 2D Pixtral RoPE (exact Mistral consolidated format from vllm_pixtral.py):
// freqs[k] = 1 / theta^(2*k / head_dim) for k = 0..head_dim/2 - 1
// pair m in 0..head_dim/4-1 uses row * freqs[2*m]
// pair m in head_dim/4..head_dim/2-1 uses col * freqs[2*(m - head_dim/4) + 1]
__global__ void pixtral_rope2d_kernel(float* __restrict__ q,
                                      float* __restrict__ k,
                                      int nh, int nw, int n_heads, int head_dim, float theta)
{
    const int tok = blockIdx.y;
    const int h   = blockIdx.x;
    const int m   = threadIdx.x; // 0..head_dim/2 - 1
    const int half = head_dim >> 1;
    const int qtr  = head_dim >> 2;
    if (m >= half) return;

    const int row = tok / nw;
    const int col = tok % nw;

    float angle;
    if (m < qtr) {
        float freq = powf(theta, -static_cast<float>(4 * m) / static_cast<float>(head_dim));
        angle = static_cast<float>(row) * freq;
    } else {
        int j = m - qtr;
        float freq = powf(theta, -static_cast<float>(4 * j + 2) / static_cast<float>(head_dim));
        angle = static_cast<float>(col) * freq;
    }
    float cs, sn;
    sincosf(angle, &sn, &cs);

    const size_t base = ((size_t)tok * n_heads + h) * head_dim + (size_t)m * 2;
    float qr = q[base], qi = q[base + 1];
    q[base]     = qr * cs - qi * sn;
    q[base + 1] = qr * sn + qi * cs;

    float kr = k[base], ki = k[base + 1];
    k[base]     = kr * cs - ki * sn;
    k[base + 1] = kr * sn + ki * cs;
}

// Tiled online-softmax bidirectional ViT FlashAttention (1 block per (query_tok, head), blockDim.x = head_dim = 128)
__global__ void vit_attn_kernel(const float* __restrict__ Q,
                                const float* __restrict__ K,
                                const float* __restrict__ V,
                                float* __restrict__ O,
                                int N, int n_heads, int head_dim)
{
    const int qi = blockIdx.x;
    const int h  = blockIdx.y;
    const int d  = threadIdx.x; // 0..head_dim-1 (128)
    const int wid = d >> 5;
    const int lane = d & 31;
    const int n_warps = head_dim >> 5;
    const float inv_sqrt_hd = rsqrtf(static_cast<float>(head_dim));

    const float qd = Q[((size_t)qi * n_heads + h) * head_dim + d];
    __shared__ float s_red[2][8]; // double-buffered to avoid WAR race across kj iterations

    float m = -FLT_MAX;
    float l = 0.0f;
    float acc = 0.0f;

    for (int kj = 0; kj < N; ++kj) {
        const int rbuf = kj & 1;
        const size_t koff = ((size_t)kj * n_heads + h) * head_dim + d;
        float prod = qd * K[koff];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) prod += __shfl_down_sync(0xFFFFFFFFu, prod, off);
        if (lane == 0) s_red[rbuf][wid] = prod;
        __syncthreads();
        float dot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (w < n_warps) dot += s_red[rbuf][w];
        }
        float sc = dot * inv_sqrt_hd;
        float m_new = fmaxf(m, sc);
        float alpha = (m == -FLT_MAX) ? 0.0f : expf(m - m_new);
        float beta  = expf(sc - m_new);
        acc = acc * alpha + beta * V[koff];
        l   = l * alpha + beta;
        m   = m_new;
    }
    O[((size_t)qi * n_heads + h) * head_dim + d] = acc / l;
}

__global__ void swiglu_kernel(const float* __restrict__ g, const float* __restrict__ u,
                              float* __restrict__ out, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gv = g[i];
    out[i] = (gv / (1.0f + expf(-gv))) * u[i];
}

__global__ void gelu_tanh_kernel(float* __restrict__ x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = x[i];
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    float inner = kSqrt2OverPi * (v + 0.044715f * v * v * v);
    x[i] = 0.5f * v * (1.0f + tanhf(inner));
}

// Exact Mistral3 PatchMerger 2x2 F.unfold layout:
// dst[(mr * ncols + mc), c * 4 + dy * 2 + dx] = src[((mr * 2 + dy) * nw + (mc * 2 + dx)), c]
__global__ void patch_merge_2x2_kernel(const float* __restrict__ src, float* __restrict__ dst,
                                       int nrows, int ncols, int D)
{
    const int mtok = blockIdx.y;
    const int c    = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= D) return;
    const int mr = mtok / ncols;
    const int mc = mtok % ncols;
    const int nw = ncols * 2;
    const size_t dst_base = (size_t)mtok * (4 * D) + (size_t)c * 4;
    dst[dst_base + 0] = src[((size_t)(mr * 2 + 0) * nw + (mc * 2 + 0)) * D + c];
    dst[dst_base + 1] = src[((size_t)(mr * 2 + 0) * nw + (mc * 2 + 1)) * D + c];
    dst[dst_base + 2] = src[((size_t)(mr * 2 + 1) * nw + (mc * 2 + 0)) * D + c];
    dst[dst_base + 3] = src[((size_t)(mr * 2 + 1) * nw + (mc * 2 + 1)) * D + c];
}

void read_bf16_host(const SafetensorsSet& st, const std::string& name, std::vector<uint16_t>& out) {
    const auto& t = st.require(name);
    if (t.dtype != StDtype::BF16) throw std::runtime_error("vision tensor not BF16: " + name);
    out.resize((size_t)t.numel());
    st.read_raw(t, out.data());
}

void read_f32_host(const SafetensorsSet& st, const std::string& name, std::vector<float>& out) {
    out = st.read_as_f32(name);
}

void bf16_gemm(cublasHandle_t cublas, const __nv_bfloat16* W, const float* x, float* y,
               int rows, int cols, int N, __nv_bfloat16* d_x_bf16, cudaStream_t s)
{
    launch_f32_to_bf16(x, d_x_bf16, N * cols, s);
    float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasSetStream(cublas, s));
    CUBLAS_CHECK(cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        rows, N, cols,
        &alpha,
        W,        CUDA_R_16BF, cols,
        d_x_bf16, CUDA_R_16BF, cols,
        &beta,
        y,        CUDA_R_32F,  rows,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

struct VitArena {
    int dev = 0;
    std::vector<void*> ptrs;
    template <typename T> T* alloc(size_t n) {
        T* p = nullptr;
        CUDA_CHECK(cudaMalloc(&p, std::max<size_t>(1, n) * sizeof(T)));
        ptrs.push_back(p);
        return p;
    }
    ~VitArena() {
        cudaSetDevice(dev);
        for (void* p : ptrs) cudaFree(p);
    }
};

} // namespace

VisionEncoder::VisionEncoder(const SafetensorsSet& st, const Mistral5Config& c, int device)
    : device_(device)
{
    auto t0 = std::chrono::steady_clock::now();
    hidden_dim_   = c.vis_hidden_size;
    ffn_dim_      = c.vis_intermediate;
    n_layers_     = c.vis_n_layers;
    n_heads_      = c.vis_n_heads;
    head_dim_     = hidden_dim_ / n_heads_;
    patch_size_   = c.vis_patch_size;
    merge_size_   = c.vis_merge_size;
    max_img_size_ = c.vis_max_image_size;
    proj_dim_     = c.dim;
    rope_theta_   = c.vis_rope_theta;
    norm_eps_     = c.norm_eps;

    read_bf16_host(st, "vision_encoder.patch_conv.weight", patch_conv_w_);
    read_f32_host (st, "vision_encoder.ln_pre.weight",     ln_pre_w_);

    layers_.resize((size_t)n_layers_);
    for (int l = 0; l < n_layers_; ++l) {
        std::string lp = strfmt("vision_encoder.transformer.layers.%d", l);
        auto& L = layers_[(size_t)l];
        read_f32_host (st, lp + ".attention_norm.weight",  L.attn_norm);
        read_bf16_host(st, lp + ".attention.wq.weight",    L.wq);
        read_bf16_host(st, lp + ".attention.wk.weight",    L.wk);
        read_bf16_host(st, lp + ".attention.wv.weight",    L.wv);
        read_bf16_host(st, lp + ".attention.wo.weight",    L.wo);
        read_f32_host (st, lp + ".ffn_norm.weight",        L.ffn_norm);
        read_bf16_host(st, lp + ".feed_forward.w1.weight", L.w1);
        read_bf16_host(st, lp + ".feed_forward.w2.weight", L.w2);
        read_bf16_host(st, lp + ".feed_forward.w3.weight", L.w3);
    }

    read_f32_host (st, "pre_mm_projector_norm.weight",         pre_proj_norm_);
    read_bf16_host(st, "patch_merger.merging_layer.weight",    patch_merger_w_);
    read_bf16_host(st, "vision_language_adapter.w_in.weight",  adapter_in_w_);
    read_bf16_host(st, "vision_language_adapter.w_out.weight", adapter_out_w_);

    load_seconds_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[vision] loaded Pixtral %d-layer ViT (%d->%d) into host RAM in %.2fs (0 VRAM idle)\n",
                n_layers_, hidden_dim_, proj_dim_, load_seconds_);
}

VisionEncoder::~VisionEncoder() = default;

EncodedImage VisionEncoder::encode_bytes(std::span<const uint8_t> bytes) {
    const uint64_t h = hash_bytes64(bytes);
    if (h != 0) {
        std::lock_guard<std::mutex> lk(cache_mtx_);
        for (auto it = cache_.begin(); it != cache_.end(); ++it) {
            if (it->hash == h && it->size == bytes.size()) {
                EncodedImage out = it->img;
                cache_.splice(cache_.begin(), cache_, it);
                return out;
            }
        }
    }
    RgbImage rgb = decode_image_bytes(bytes);
    return encode_rgb(rgb, h);
}

EncodedImage VisionEncoder::encode_url(std::string_view url, bool allow_file) {
    auto bytes = fetch_image_url(url, allow_file);
    return encode_bytes(bytes);
}

EncodedImage VisionEncoder::encode_rgb(const RgbImage& img, uint64_t hash) {
    const size_t key_size = img.rgb.size();
    if (hash != 0) {
        std::lock_guard<std::mutex> lk(cache_mtx_);
        for (auto it = cache_.begin(); it != cache_.end(); ++it) {
            if (it->hash == hash && it->size == key_size) {
                EncodedImage out = it->img;
                cache_.splice(cache_.begin(), cache_, it);
                return out;
            }
        }
    }
    int ncols = 0, nrows = 0;
    RgbImage resized = resize_for_pixtral(img, ncols, nrows);
    EncodedImage out = run_vit(resized, ncols, nrows, hash);
    if (hash != 0) {
        std::lock_guard<std::mutex> lk(cache_mtx_);
        if (cache_.size() >= 16) cache_.pop_back();
        cache_.push_front({hash, key_size, out});
    }
    return out;
}

EncodedImage VisionEncoder::run_vit(const RgbImage& resized, int ncols, int nrows, uint64_t hash) {
    auto t0 = std::chrono::steady_clock::now();
    const int nh = nrows * merge_size_;
    const int nw = ncols * merge_size_;
    const int N  = nh * nw;
    const int M  = nrows * ncols;
    const int D  = hidden_dim_;
    const int FF = ffn_dim_;
    const int P  = patch_size_;
    const int patch_in = 3 * P * P;

    // 1. Extract normalized RGB patches [N, 3 * P * P] (channel-major: c * P * P + dy * P + dx)
    std::vector<float> h_patches((size_t)N * patch_in);
    for (int pr = 0; pr < nh; ++pr) {
        for (int pc = 0; pc < nw; ++pc) {
            float* dst = h_patches.data() + (size_t)(pr * nw + pc) * patch_in;
            for (int dy = 0; dy < P; ++dy) {
                const int yy = pr * P + dy;
                const uint8_t* row = resized.rgb.data() + (size_t)yy * resized.width * 3;
                for (int dx = 0; dx < P; ++dx) {
                    const uint8_t* px = row + (size_t)(pc * P + dx) * 3;
                    for (int c = 0; c < 3; ++c) {
                        float v = (static_cast<float>(px[c]) / 255.0f - mean_[c]) / std_[c];
                        dst[c * P * P + dy * P + dx] = v;
                    }
                }
            }
        }
    }

    int prev_dev = 0;
    CUDA_CHECK(cudaGetDevice(&prev_dev));
    struct DevGuard {
        int prev;
        ~DevGuard() { cudaSetDevice(prev); }
    } dev_guard{prev_dev};
    CUDA_CHECK(cudaSetDevice(device_));

    struct StreamCublasGuard {
        cudaStream_t   s      = nullptr;
        cublasHandle_t cublas = nullptr;
        ~StreamCublasGuard() {
            if (cublas) cublasDestroy(cublas);
            if (s)      cudaStreamDestroy(s);
        }
    } sc;
    CUDA_CHECK(cudaStreamCreate(&sc.s));
    CUBLAS_CHECK(cublasCreate(&sc.cublas));
    CUBLAS_CHECK(cublasSetStream(sc.cublas, sc.s));
    cudaStream_t   s      = sc.s;
    cublasHandle_t cublas = sc.cublas;

    EncodedImage res;
    res.ncols = ncols;
    res.nrows = nrows;
    res.proj_dim = proj_dim_;
    res.hash = hash;

    {
        VitArena arena{device_};
        const size_t max_w = std::max({
            (size_t)D * patch_in,
            (size_t)D * D,
            (size_t)FF * D,
            (size_t)D * 4 * D,
            (size_t)proj_dim_ * proj_dim_
        });
        const size_t max_x_bf16 = std::max({
            (size_t)N * std::max({patch_in, D, FF}),
            (size_t)M * (4 * D),
            (size_t)M * proj_dim_
        });

        __nv_bfloat16* d_w      = arena.alloc<__nv_bfloat16>(max_w);
        __nv_bfloat16* d_x_bf16 = arena.alloc<__nv_bfloat16>(max_x_bf16);
        float* d_norm           = arena.alloc<float>(D);
        float* d_patches        = arena.alloc<float>((size_t)N * patch_in);
        float* d_x              = arena.alloc<float>((size_t)N * D);
        float* d_h              = arena.alloc<float>((size_t)N * D);
        float* d_q              = arena.alloc<float>((size_t)N * D);
        float* d_k              = arena.alloc<float>((size_t)N * D);
        float* d_v              = arena.alloc<float>((size_t)N * D);
        float* d_o              = arena.alloc<float>((size_t)N * D);
        float* d_ff1            = arena.alloc<float>((size_t)N * FF);
        float* d_ff3            = arena.alloc<float>((size_t)N * FF);
        float* d_merged         = arena.alloc<float>((size_t)M * 4 * D);
        float* d_mproj          = arena.alloc<float>((size_t)M * proj_dim_);
        float* d_mout           = arena.alloc<float>((size_t)M * proj_dim_);

        // 2. Patch Conv + ln_pre
        CUDA_CHECK(cudaMemcpyAsync(d_patches, h_patches.data(), h_patches.size() * sizeof(float), cudaMemcpyHostToDevice, s));
        CUDA_CHECK(cudaMemcpyAsync(d_w, patch_conv_w_.data(), patch_conv_w_.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, s));
        bf16_gemm(cublas, d_w, d_patches, d_h, D, patch_in, N, d_x_bf16, s);
        CUDA_CHECK(cudaMemcpyAsync(d_norm, ln_pre_w_.data(), D * sizeof(float), cudaMemcpyHostToDevice, s));
        launch_rmsnorm(d_h, d_norm, d_x, D, norm_eps_, s, N);

        // 3. Stream 30 Pixtral Transformer Layers through GPU 0
        for (int l = 0; l < n_layers_; ++l) {
            const auto& L = layers_[(size_t)l];
            CUDA_CHECK(cudaMemcpyAsync(d_norm, L.attn_norm.data(), D * sizeof(float), cudaMemcpyHostToDevice, s));
            launch_rmsnorm(d_x, d_norm, d_h, D, norm_eps_, s, N);

            CUDA_CHECK(cudaMemcpyAsync(d_w, L.wq.data(), L.wq.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, s));
            bf16_gemm(cublas, d_w, d_h, d_q, D, D, N, d_x_bf16, s);
            CUDA_CHECK(cudaMemcpyAsync(d_w, L.wk.data(), L.wk.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, s));
            bf16_gemm(cublas, d_w, d_h, d_k, D, D, N, d_x_bf16, s);
            CUDA_CHECK(cudaMemcpyAsync(d_w, L.wv.data(), L.wv.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, s));
            bf16_gemm(cublas, d_w, d_h, d_v, D, D, N, d_x_bf16, s);

            pixtral_rope2d_kernel<<<dim3(n_heads_, N), head_dim_ / 2, 0, s>>>(
                d_q, d_k, nh, nw, n_heads_, head_dim_, rope_theta_);
            vit_attn_kernel<<<dim3(N, n_heads_), head_dim_, 0, s>>>(
                d_q, d_k, d_v, d_o, N, n_heads_, head_dim_);

            CUDA_CHECK(cudaMemcpyAsync(d_w, L.wo.data(), L.wo.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, s));
            bf16_gemm(cublas, d_w, d_o, d_h, D, D, N, d_x_bf16, s);
            launch_vec_add(d_x, d_h, d_x, N * D, s);

            CUDA_CHECK(cudaMemcpyAsync(d_norm, L.ffn_norm.data(), D * sizeof(float), cudaMemcpyHostToDevice, s));
            launch_rmsnorm(d_x, d_norm, d_h, D, norm_eps_, s, N);

            CUDA_CHECK(cudaMemcpyAsync(d_w, L.w1.data(), L.w1.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, s));
            bf16_gemm(cublas, d_w, d_h, d_ff1, FF, D, N, d_x_bf16, s);
            CUDA_CHECK(cudaMemcpyAsync(d_w, L.w3.data(), L.w3.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, s));
            bf16_gemm(cublas, d_w, d_h, d_ff3, FF, D, N, d_x_bf16, s);
            swiglu_kernel<<<(N * FF + 255) / 256, 256, 0, s>>>(d_ff1, d_ff3, d_ff1, N * FF);
            CUDA_CHECK(cudaMemcpyAsync(d_w, L.w2.data(), L.w2.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, s));
            bf16_gemm(cublas, d_w, d_ff1, d_h, D, FF, N, d_x_bf16, s);
            launch_vec_add(d_x, d_h, d_x, N * D, s);
        }

        // 4. Projector: pre_mm_projector_norm -> 2x2 PatchMerger -> w_in -> GELU(tanh) -> w_out -> BF16
        CUDA_CHECK(cudaMemcpyAsync(d_norm, pre_proj_norm_.data(), D * sizeof(float), cudaMemcpyHostToDevice, s));
        launch_rmsnorm(d_x, d_norm, d_h, D, norm_eps_, s, N);

        patch_merge_2x2_kernel<<<dim3((D + 255) / 256, M), 256, 0, s>>>(d_h, d_merged, nrows, ncols, D);
        CUDA_CHECK(cudaMemcpyAsync(d_w, patch_merger_w_.data(), patch_merger_w_.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, s));
        bf16_gemm(cublas, d_w, d_merged, d_o, D, 4 * D, M, d_x_bf16, s);

        CUDA_CHECK(cudaMemcpyAsync(d_w, adapter_in_w_.data(), adapter_in_w_.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, s));
        bf16_gemm(cublas, d_w, d_o, d_mproj, proj_dim_, D, M, d_x_bf16, s);
        gelu_tanh_kernel<<<(M * proj_dim_ + 255) / 256, 256, 0, s>>>(d_mproj, M * proj_dim_);

        CUDA_CHECK(cudaMemcpyAsync(d_w, adapter_out_w_.data(), adapter_out_w_.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, s));
        bf16_gemm(cublas, d_w, d_mproj, d_mout, proj_dim_, proj_dim_, M, d_x_bf16, s);

        // Convert final visual embeddings -> BF16 for direct injection into Engine::prefill_embeds
        launch_f32_to_bf16(d_mout, d_x_bf16, M * proj_dim_, s);
        res.embd_bf16.resize((size_t)M * proj_dim_);
        CUDA_CHECK(cudaMemcpyAsync(res.embd_bf16.data(), d_x_bf16, res.embd_bf16.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaStreamSynchronize(s));
    }

    res.encode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return res;
}

} // namespace mistral5
