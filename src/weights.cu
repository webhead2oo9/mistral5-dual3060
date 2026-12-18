#include "weights.h"
#include "common.h"
#include "cuda_util.h"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <cerrno>
#include <fstream>
#include <string>
#include <sys/mman.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <thread>

namespace mistral5 {

// GPU-side BF16 -> Q8S (int8 + block-32 FP16 scale) conversion: 1 warp per 32-element block
__global__ void bf16_to_q8s_kernel(const __nv_bfloat16* __restrict__ src,
                                   int8_t* __restrict__ dst_q,
                                   __half* __restrict__ dst_s,
                                   int64_t n_blocks32)
{
    int64_t b = (int64_t)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (b >= n_blocks32) return;
    float v = __bfloat162float(src[b * 32 + lane]);
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    float scale = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    float inv   = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * inv);
    if (q > 127) q = 127; else if (q < -127) q = -127;
    dst_q[b * 32 + lane] = (int8_t)q;
    if (lane == 0) dst_s[b] = __float2half(scale);
}

DenseMat Weights::load_dense_mat(const SafetensorsSet& st, const std::string& name, bool allow_q8) {
    const auto& info = st.require(name);
    if (info.shape.size() != 2 || info.dtype != StDtype::BF16) {
        throw std::runtime_error(strfmt("expected 2D BF16 tensor for %s", name.c_str()));
    }
    DenseMat m;
    m.rows = (int)info.shape[0];
    m.cols = (int)info.shape[1];
    std::vector<uint8_t> tmp(info.nbytes);
    st.read_raw(info, tmp.data());

    if (allow_q8 && (m.cols % 32 == 0) && m.rows >= 64) {
        __nv_bfloat16* d_tmp = nullptr;
        CUDA_CHECK(cudaMalloc(&d_tmp, info.nbytes));
        CUDA_CHECK(cudaMemcpy(d_tmp, tmp.data(), info.nbytes, cudaMemcpyHostToDevice));
        const int64_t n_elem = (int64_t)m.rows * m.cols;
        const int64_t n_blk  = n_elem / 32;
        CUDA_CHECK(cudaMalloc(&m.q8, (size_t)n_elem));
        CUDA_CHECK(cudaMalloc(&m.scales, (size_t)n_blk * sizeof(__half)));
        int grid = (int)((n_blk + 3) / 4);
        bf16_to_q8s_kernel<<<grid, 128>>>(d_tmp, m.q8, m.scales, n_blk);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaFree(d_tmp));
        gpu0_allocs_.push_back(m.q8);
        gpu0_allocs_.push_back(m.scales);
        return m;
    }

    CUDA_CHECK(cudaMalloc(&m.bf16, info.nbytes));
    CUDA_CHECK(cudaMemcpy(m.bf16, tmp.data(), info.nbytes, cudaMemcpyHostToDevice));
    gpu0_allocs_.push_back(m.bf16);
    return m;
}

float* Weights::load_f32_vec(const SafetensorsSet& st, const std::string& name) {
    std::vector<float> host = st.read_as_f32(name);
    float* dev = nullptr;
    size_t nb = host.size() * sizeof(float);
    CUDA_CHECK(cudaMalloc(&dev, nb));
    CUDA_CHECK(cudaMemcpy(dev, host.data(), nb, cudaMemcpyHostToDevice));
    gpu0_allocs_.push_back(dev);
    return dev;
}

void Weights::load(const SafetensorsSet& st, const Mistral5Config& c, const LoadOptions& opts) {
    free_all();
    auto t0 = std::chrono::steady_clock::now();

    CUDA_CHECK(cudaSetDevice(0));

    // 1. Token embeddings -> host RAM (BF16)
    {
        const auto& emb = st.require("tok_embeddings.weight");
        tok_embd_host_.resize((size_t)emb.numel());
        st.read_raw(emb, tok_embd_host_.data());
    }

    auto load_mat = [&](const std::string& wname, bool is_router_or_small = false) -> DenseMat {
        bool q8 = false;
        if (!is_router_or_small) {
            if (opts.dense_mode == DenseMode::Q8) {
                q8 = true;
            } else if (opts.dense_mode == DenseMode::MXFP8) {
                // Only quantize tensors that Mistral officially trained with MXFP8 qscale_weight
                std::string qs_name = wname.substr(0, wname.size() - 7) + ".qscale_weight";
                q8 = st.has(qs_name);
            }
        }
        return load_dense_mat(st, wname, q8);
    };

    // 2. Top-level GPU0 dense weights
    wr_readout  = load_f32_vec(st, "wide_residual_readout.read_logit");
    norm_w      = load_f32_vec(st, "norm.weight");
    output_head = load_mat("output.weight");

    // 3. Per-block dense weights on GPU0
    blocks.resize(c.blocks.size());
    for (size_t i = 0; i < c.blocks.size(); ++i) {
        const auto& bd = c.blocks[i];
        auto& bw = blocks[i];
        std::string lp = strfmt("layers.%d", bd.layer_id);

        if (bd.mixer != 0) {
            bw.attn_read   = load_f32_vec(st, lp + ".attention_connection.reader.read_logit");
            bw.attn_write  = load_f32_vec(st, lp + ".attention_connection.writer.write_logit");
            bw.attn_retain = load_f32_vec(st, lp + ".attention_connection.writer.discount.retention_logit");
            bw.attn_norm   = load_f32_vec(st, lp + ".attention_norm.weight");
            bw.wq          = load_mat(lp + ".attention.wq.weight");
            bw.wk          = load_mat(lp + ".attention.wk.weight");
            bw.wv          = load_mat(lp + ".attention.wv.weight");
            bw.wo          = load_mat(lp + ".attention.wo.weight");
            if (bd.mixer == '*') {
                bw.idx_q_norm_w = load_f32_vec(st, lp + ".attention.indexer.q_input_norm.weight");
                bw.idx_q_norm_b = load_f32_vec(st, lp + ".attention.indexer.q_input_norm.bias");
                bw.idx_wq_b     = load_mat(lp + ".attention.indexer.wq_b.weight");
                bw.idx_wk       = load_mat(lp + ".attention.indexer.wk.weight", true);
                bw.idx_k_norm_w = load_f32_vec(st, lp + ".attention.indexer.k_norm.weight");
                bw.idx_k_norm_b = load_f32_vec(st, lp + ".attention.indexer.k_norm.bias");
                bw.idx_weights  = load_mat(lp + ".attention.indexer.weights_proj.weight", true);
            } else if (bd.mixer == 'M') {
                bw.w_decay  = load_mat(lp + ".attention.w_decay.weight", true);
                bw.w_beta   = load_mat(lp + ".attention.w_beta.weight", true);
                bw.wo_gate  = load_mat(lp + ".attention.wo_gate.weight");
                bw.q_conv1d = load_f32_vec(st, lp + ".attention.q_conv1d.weight");
                bw.k_conv1d = load_f32_vec(st, lp + ".attention.k_conv1d.weight");
                bw.v_conv1d = load_f32_vec(st, lp + ".attention.v_conv1d.weight");
                bw.a_log    = load_f32_vec(st, lp + ".attention.decay.A_log");
                bw.dt_bias  = load_f32_vec(st, lp + ".attention.decay.dt_bias");
                bw.o_norm   = load_f32_vec(st, lp + ".attention.o_norm.weight");
            }
        }
        if (bd.ffn != 0) {
            bw.ffn_read   = load_f32_vec(st, lp + ".ffn_connection.reader.read_logit");
            bw.ffn_write  = load_f32_vec(st, lp + ".ffn_connection.writer.write_logit");
            bw.ffn_retain = load_f32_vec(st, lp + ".ffn_connection.writer.discount.retention_logit");
            bw.ffn_norm   = load_f32_vec(st, lp + ".ffn_norm.weight");
            if (bd.ffn == '-') {
                bw.ffn_w1 = load_mat(lp + ".ffn.ffn.w1.weight");
                bw.ffn_w2 = load_mat(lp + ".ffn.ffn.w2.weight");
            } else if (bd.ffn == 'E') {
                bw.moe_sc_read   = load_f32_vec(st, lp + ".shortcut_moe_reader.read_logit");
                bw.moe_sc_norm   = load_f32_vec(st, lp + ".shortcut_moe_pre_norm.weight");
                bw.gate          = load_mat(lp + ".gate.weight", true); // keep router BF16!
                bw.router_biases = load_f32_vec(st, lp + ".router_biases");
                bw.latent_down   = load_mat(lp + ".routed_expert_down_proj.weight");
                bw.routed_norm   = load_f32_vec(st, lp + ".routed_expert_norm.weight");
                bw.latent_up     = load_mat(lp + ".routed_expert_up_proj.weight");
                bw.shared_w1     = load_mat(lp + ".shared_experts.w1.weight");
                bw.shared_w2     = load_mat(lp + ".shared_experts.w2.weight");
            }
        }
    }

    // 4. Optional MTP dense weights on GPU0
    if (opts.load_mtp && c.has_mtp && st.has("mtp_linear.weight")) {
        mtp.loaded     = true;
        mtp.norm_e     = load_f32_vec(st, "mtp_norm_e.weight");
        mtp.norm_h     = load_f32_vec(st, "mtp_norm_h.weight");
        mtp.eh_proj    = load_mat("mtp_linear.weight");
        mtp.final_norm = load_f32_vec(st, "mtp_norm.weight");
        mtp.moe_idx    = c.n_moe;
        auto& mb = mtp.blk;
        std::string mp = "mtp_layers.0";
        mb.attn_norm    = load_f32_vec(st, mp + ".attention_norm.weight");
        mb.wq           = load_mat(mp + ".attention.wq.weight");
        mb.wk           = load_mat(mp + ".attention.wk.weight");
        mb.wv           = load_mat(mp + ".attention.wv.weight");
        mb.wo           = load_mat(mp + ".attention.wo.weight");
        mb.idx_q_norm_w = load_f32_vec(st, mp + ".attention.indexer.q_input_norm.weight");
        mb.idx_q_norm_b = load_f32_vec(st, mp + ".attention.indexer.q_input_norm.bias");
        mb.idx_wq_b     = load_mat(mp + ".attention.indexer.wq_b.weight");
        mb.idx_wk       = load_mat(mp + ".attention.indexer.wk.weight", true);
        mb.idx_k_norm_w = load_f32_vec(st, mp + ".attention.indexer.k_norm.weight");
        mb.idx_k_norm_b = load_f32_vec(st, mp + ".attention.indexer.k_norm.bias");
        mb.idx_weights  = load_mat(mp + ".attention.indexer.weights_proj.weight", true);
        mb.ffn_norm     = load_f32_vec(st, mp + ".ffn_norm.weight");
        if (st.has(mp + ".shortcut_moe_pre_norm.weight")) {
            mb.moe_sc_norm = load_f32_vec(st, mp + ".shortcut_moe_pre_norm.weight");
        }
        mb.gate          = load_mat(mp + ".gate.weight", true);
        mb.router_biases = load_f32_vec(st, mp + ".router_biases");
        mb.latent_down   = load_mat(mp + ".routed_expert_down_proj.weight");
        mb.routed_norm   = load_f32_vec(st, mp + ".routed_expert_norm.weight");
        mb.latent_up     = load_mat(mp + ".routed_expert_up_proj.weight");
        mb.shared_w1     = load_mat(mp + ".shared_experts.w1.weight");
        mb.shared_w2     = load_mat(mp + ".shared_experts.w2.weight");
    }

    // 5. Size and allocate 3-tier OCP MXFP4 routed expert pools (GPU0 + GPU1 + DDR5)
    total_moe_layers = c.n_moe + (mtp.loaded ? 1 : 0);
    const int total_experts = total_moe_layers * c.n_experts;
    const size_t exp_bytes = c.expert_total_bytes();

    int dev_count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&dev_count));
    const bool enable_gpu1 = opts.use_gpu1 && (dev_count >= 2);

    cudaDeviceProp p0{};
    CUDA_CHECK(cudaGetDeviceProperties(&p0, 0));
    if (enable_gpu1) {
        cudaDeviceProp p1{};
        CUDA_CHECK(cudaGetDeviceProperties(&p1, 1));
        std::printf("[weights] GPU0: %s (%.1f GiB, %d SMs) | GPU1: %s (%.1f GiB, %d SMs)\n",
                    p0.name, p0.totalGlobalMem / kGiB, p0.multiProcessorCount,
                    p1.name, p1.totalGlobalMem / kGiB, p1.multiProcessorCount);
    } else {
        std::printf("[weights] GPU0: %s (%.1f GiB, %d SMs) | GPU1: disabled\n",
                    p0.name, p0.totalGlobalMem / kGiB, p0.multiProcessorCount);
    }

    size_t free0 = 0, tot0 = 0;
    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaMemGetInfo(&free0, &tot0));
    size_t reserve0 = (size_t)(opts.gpu0_reserve_gib * kGiB) + opts.kv_and_scratch_bytes;
    int cap_gpu0 = (free0 > reserve0) ? (int)((free0 - reserve0) / exp_bytes) : 0;
    if (opts.max_gpu0_experts >= 0) cap_gpu0 = std::min(cap_gpu0, opts.max_gpu0_experts);
    cap_gpu0 = std::min(cap_gpu0, total_experts);

    int cap_gpu1 = 0;
    if (enable_gpu1 && cap_gpu0 < total_experts) {
        size_t free1 = 0, tot1 = 0;
        CUDA_CHECK(cudaSetDevice(1));
        CUDA_CHECK(cudaMemGetInfo(&free1, &tot1));
        size_t reserve1 = (size_t)(opts.gpu1_reserve_gib * kGiB);
        cap_gpu1 = (free1 > reserve1) ? (int)((free1 - reserve1) / exp_bytes) : 0;
        if (opts.max_gpu1_experts >= 0) cap_gpu1 = std::min(cap_gpu1, opts.max_gpu1_experts);
        cap_gpu1 = std::min(cap_gpu1, total_experts - cap_gpu0);
        CUDA_CHECK(cudaSetDevice(0));
    }

    // Distribute uniformly across all MoE layers so EVERY layer gets the same GPU0/GPU1/CPU split!
    mtp_all_gpu0 = false;
    per_layer_gpu0 = (total_moe_layers > 0) ? (cap_gpu0 / total_moe_layers) : 0;
    per_layer_gpu1 = (total_moe_layers > 0) ? (cap_gpu1 / total_moe_layers) : 0;
    per_layer_gpu0 = std::min(per_layer_gpu0, c.n_experts);
    per_layer_gpu1 = std::min(per_layer_gpu1, c.n_experts - per_layer_gpu0);
    int per_layer_cpu = c.n_experts - per_layer_gpu0 - per_layer_gpu1;

    n_experts_gpu0 = per_layer_gpu0 * total_moe_layers;
    n_experts_gpu1 = per_layer_gpu1 * total_moe_layers;
    n_experts_cpu  = per_layer_cpu  * total_moe_layers;

    h_expert_loc.resize((size_t)total_experts);
    int s0 = 0, s1 = 0, s2 = 0;
    for (int ml = 0; ml < total_moe_layers; ++ml) {
        for (int e = 0; e < c.n_experts; ++e) {
            const int gidx = ml * c.n_experts + e;
            auto& loc = h_expert_loc[(size_t)gidx];
            if (e < per_layer_gpu0) {
                loc = {kDevGpu0, s0++};
            } else if (e < per_layer_gpu0 + per_layer_gpu1) {
                loc = {kDevGpu1, s1++};
            } else {
                loc = {kDevCpu, s2++};
            }
        }
    }

    if (n_experts_gpu0 > 0) {
        CUDA_CHECK(cudaSetDevice(0));
        CUDA_CHECK(cudaMalloc(&d_pool_gpu0, (size_t)n_experts_gpu0 * exp_bytes));
    }
    if (n_experts_gpu1 > 0) {
        CUDA_CHECK(cudaSetDevice(1));
        CUDA_CHECK(cudaMalloc(&d_pool_gpu1, (size_t)n_experts_gpu1 * exp_bytes));
        CUDA_CHECK(cudaSetDevice(0));
    }
    cpu_pool_bytes = 0;
    cpu_pool_pinned = false;
    if (n_experts_cpu > 0) {
        cpu_pool_bytes = (size_t)n_experts_cpu * exp_bytes;
#ifdef _WIN32
        h_pool_cpu = (uint8_t*)VirtualAlloc(nullptr, cpu_pool_bytes,
                                            MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        if (!h_pool_cpu) throw std::runtime_error("VirtualAlloc failed for CPU MXFP4 pool");
#else
        void* p = ::mmap(nullptr, cpu_pool_bytes, PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) {
            throw std::runtime_error(strfmt("mmap failed for CPU MXFP4 pool (%s)", std::strerror(errno)));
        }
#ifdef MADV_HUGEPAGE
        ::madvise(p, cpu_pool_bytes, MADV_HUGEPAGE);
#endif
        h_pool_cpu = static_cast<uint8_t*>(p);
#endif
    }

    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaMalloc(&d_expert_loc, h_expert_loc.size() * sizeof(ExpertLoc)));
    CUDA_CHECK(cudaMemcpy(d_expert_loc, h_expert_loc.data(),
                          h_expert_loc.size() * sizeof(ExpertLoc), cudaMemcpyHostToDevice));
    gpu0_allocs_.push_back(d_expert_loc);

    // 6. Parallel streaming load of all MXFP4 experts
    struct ExpertTask {
        std::string prefix;
        int         gidx;
        ExpertLoc   loc;
    };
    std::vector<ExpertTask> tasks;
    tasks.reserve((size_t)total_experts);
    for (const auto& bd : c.blocks) {
        if (bd.ffn != 'E') continue;
        for (int e = 0; e < c.n_experts; ++e) {
            int gidx = bd.moe_idx * c.n_experts + e;
            tasks.push_back({strfmt("layers.%d.experts.%d", bd.layer_id, e), gidx, h_expert_loc[(size_t)gidx]});
        }
    }
    if (mtp.loaded) {
        for (int e = 0; e < c.n_experts; ++e) {
            int gidx = mtp.moe_idx * c.n_experts + e;
            tasks.push_back({strfmt("mtp_layers.0.experts.%d", e), gidx, h_expert_loc[(size_t)gidx]});
        }
    }

    const size_t w1c = c.expert_w1_code_bytes();
    const size_t w1s = c.expert_w1_scale_bytes();
    const size_t w2c = c.expert_w2_code_bytes();
    const size_t w2s = c.expert_w2_scale_bytes();

    const int nt = std::max(1, std::min(opts.io_threads, (int)tasks.size()));
    std::atomic<size_t> next_task{0};
    std::atomic<bool> failed{false};
    std::string fail_msg;

    std::vector<std::thread> io_workers;
    for (int t = 0; t < nt; ++t) {
        io_workers.emplace_back([&]() {
            try {
                std::vector<uint8_t> stage(exp_bytes);
                while (!failed.load(std::memory_order_relaxed)) {
                    size_t idx = next_task.fetch_add(1, std::memory_order_relaxed);
                    if (idx >= tasks.size()) break;
                    const auto& tk = tasks[idx];
                    uint8_t* dst = (tk.loc.dev == kDevCpu)
                        ? (h_pool_cpu + (size_t)tk.loc.slot * exp_bytes)
                        : stage.data();
                    st.read_raw(tk.prefix + ".w1.weight",       dst);
                    st.read_raw(tk.prefix + ".w1.weight_scale", dst + w1c);
                    st.read_raw(tk.prefix + ".w2.weight",       dst + w1c + w1s);
                    st.read_raw(tk.prefix + ".w2.weight_scale", dst + w1c + w1s + w2c);
                    if (tk.loc.dev == kDevGpu0) {
                        CUDA_CHECK(cudaSetDevice(0));
                        CUDA_CHECK(cudaMemcpy(d_pool_gpu0 + (size_t)tk.loc.slot * exp_bytes,
                                              dst, exp_bytes, cudaMemcpyHostToDevice));
                    } else if (tk.loc.dev == kDevGpu1) {
                        CUDA_CHECK(cudaSetDevice(1));
                        CUDA_CHECK(cudaMemcpy(d_pool_gpu1 + (size_t)tk.loc.slot * exp_bytes,
                                              dst, exp_bytes, cudaMemcpyHostToDevice));
                    }
                }
            } catch (const std::exception& ex) {
                if (!failed.exchange(true)) fail_msg = ex.what();
            }
        });
    }
    for (auto& w : io_workers) w.join();
    if (failed.load()) throw std::runtime_error(fail_msg);

    CUDA_CHECK(cudaSetDevice(0));
    if (h_pool_cpu && cpu_pool_bytes > 0) {
        size_t avail_phys = 0;
        bool have_mem = false;
#ifdef _WIN32
        MEMORYSTATUSEX ms{};
        ms.dwLength = sizeof(ms);
        if (GlobalMemoryStatusEx(&ms) != 0) {
            avail_phys = (size_t)ms.ullAvailPhys;
            have_mem = true;
        }
#else
        std::ifstream mi("/proc/meminfo");
        std::string key;
        unsigned long long kb = 0;
        std::string unit;
        while (mi >> key >> kb) {
            std::getline(mi, unit);
            if (key == "MemAvailable:") {
                avail_phys = (size_t)(kb * 1024ULL);
                have_mem = true;
                break;
            }
        }
#endif
        constexpr size_t kMinFreeRamForPin = 10ULL * 1024 * 1024 * 1024; // keep >=10 GiB unpinned for OS/apps
        if (!opts.pin_cpu_pool) {
            cpu_pool_pinned = false;
        } else if (have_mem && avail_phys < kMinFreeRamForPin) {
            cpu_pool_pinned = false;
            std::printf("[weights] skipping CPU pool pinning (avail RAM %.1f GiB < 10.0 GiB); using staged DMA\n",
                        avail_phys / kGiB);
        } else {
            cudaError_t reg_err = cudaHostRegister(h_pool_cpu, cpu_pool_bytes, cudaHostRegisterPortable);
            if (reg_err == cudaSuccess) {
                cpu_pool_pinned = true;
            } else {
                cudaGetLastError(); // clear non-fatal error; fall back to staged DMA
                cpu_pool_pinned = false;
#ifndef _WIN32
                std::printf("[weights] cudaHostRegister skipped (%s); using staged DMA (for zero-copy DMA set 'memlock unlimited' in /etc/security/limits.conf)\n",
                            cudaGetErrorString(reg_err));
#endif
            }
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    load_seconds = std::chrono::duration<double>(t1 - t0).count();

    std::printf("[weights] loaded in %.2fs | experts: GPU0=%d (%.2f GiB), GPU1=%d (%.2f GiB), CPU=%d (%.2f GiB, pinned=%s) | per-layer=%d/%d/%d\n",
                load_seconds,
                n_experts_gpu0, (double)n_experts_gpu0 * exp_bytes / kGiB,
                n_experts_gpu1, (double)n_experts_gpu1 * exp_bytes / kGiB,
                n_experts_cpu,  (double)n_experts_cpu  * exp_bytes / kGiB,
                cpu_pool_pinned ? "yes" : "no",
                per_layer_gpu0, per_layer_gpu1, per_layer_cpu);
}

void Weights::free_all() {
    if (!gpu0_allocs_.empty() || d_pool_gpu0) {
        cudaSetDevice(0);
        for (void* p : gpu0_allocs_) cudaFree(p);
        gpu0_allocs_.clear();
        if (d_pool_gpu0) { cudaFree(d_pool_gpu0); d_pool_gpu0 = nullptr; }
    }
    if (d_pool_gpu1) {
        cudaSetDevice(1);
        cudaFree(d_pool_gpu1);
        d_pool_gpu1 = nullptr;
        cudaSetDevice(0);
    }
    if (h_pool_cpu) {
        if (cpu_pool_pinned) {
            cudaHostUnregister(h_pool_cpu);
            cpu_pool_pinned = false;
        }
#ifdef _WIN32
        VirtualFree(h_pool_cpu, 0, MEM_RELEASE);
#else
        ::munmap(h_pool_cpu, cpu_pool_bytes);
#endif
        h_pool_cpu = nullptr;
        cpu_pool_bytes = 0;
    }
    tok_embd_host_.clear();
    blocks.clear();
    h_expert_loc.clear();
    d_expert_loc = nullptr;
    mtp = MtpWeights{};
    n_experts_gpu0 = n_experts_gpu1 = n_experts_cpu = 0;
}

} // namespace mistral5
