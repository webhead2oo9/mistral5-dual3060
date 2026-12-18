#include "engine.h"
#include "common.h"
#include "cuda_util.h"
#include "kernels.h"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <fstream>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace mistral5 {

Engine::Engine(const SafetensorsSet& st, const Mistral5Config& c, const EngineOptions& opts)
    : c_(c), opts_(opts), draft_vocab_(opts.draft_vocab)
{
    sample_params_.temperature = 0.0f; // default greedy unless caller sets SampleParams
    try {
    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaStreamCreate(&stream_));
    CUBLAS_CHECK(cublasCreate(&cublas_));
    CUBLAS_CHECK(cublasSetStream(cublas_, stream_));
    CUDA_CHECK(cudaEventCreateWithFlags(&moe_ev_start_, cudaEventDisableTiming));
    for (int i = 0; i < kMoeStreams; ++i) {
        CUDA_CHECK(cudaStreamCreate(&moe_streams_[i]));
        CUBLAS_CHECK(cublasCreate(&moe_cublas_[i]));
        CUBLAS_CHECK(cublasSetStream(moe_cublas_[i], moe_streams_[i]));
        CUDA_CHECK(cudaEventCreateWithFlags(&moe_ev_done_[i], cudaEventDisableTiming));
    }
    for (int i = 0; i < 32; ++i) {
        CUDA_CHECK(cudaEventCreateWithFlags(&step_ev_[i], cudaEventDisableTiming));
    }

    // Estimate KV + GDP state + GDP rollback snapshots + scratch bytes on GPU0 BEFORE sizing GPU0 expert pool
    n_slots_ = std::max(1, std::min(kMaxSlots, opts_.n_slots));
    opts_.n_slots = n_slots_;
    const bool has_mtp_file = (opts_.load_mtp && c_.has_mtp && st.has("mtp_linear.weight"));
    mtp_kv_idx_   = n_slots_ * c_.n_attn;
    n_attn_slots_ = mtp_kv_idx_ + (has_mtp_file ? 1 : 0);
    const int nb_hd = c_.head_dim / 32;
    size_t kv_bytes = opts_.kv_q8
        ? (size_t)n_attn_slots_ * opts_.max_ctx *
              (2ULL * c_.head_dim * sizeof(int8_t) + 2ULL * nb_hd * sizeof(__half) + c_.dsa_head_dim * sizeof(__half))
        : (size_t)n_attn_slots_ * opts_.max_ctx *
              (2ULL * c_.head_dim + c_.dsa_head_dim) * sizeof(__half);
    size_t gdp_one_bytes = (size_t)c_.n_gdp *
                           ((size_t)c_.gdp_v_heads * c_.gdp_qk_dim * c_.gdp_v_dim +
                            (size_t)(c_.gdp_conv_kernel - 1) * (c_.gdp_qk_total() * (1 + c_.gdp_num_hh) + c_.gdp_v_total() * c_.gdp_num_hh)) *
                           sizeof(float);
    // Live GDP state [n_slots] + (kMaxVerifyT - 1) rollback snapshots
    size_t gdp_bytes = gdp_one_bytes * (size_t)(n_slots_ + (kMaxVerifyT - 1));
    size_t sample_bytes = sample_scratch_bytes(c_.vocab_size, kMaxBatchT);
    size_t scratch_est = 160ULL * 1024 * 1024 + sample_bytes;

    LoadOptions lopts;
    lopts.use_gpu1            = opts_.use_gpu1;
    lopts.load_mtp            = opts_.load_mtp;
    lopts.pin_cpu_pool        = opts_.pin_cpu_pool;
    lopts.dense_mode          = opts_.dense_mode;
    lopts.io_threads          = std::min(opts_.io_threads, std::max(1, CpuMoEWorker::detect_physical_cores()));
    lopts.gpu0_reserve_gib    = opts_.gpu0_reserve_gib;
    lopts.gpu1_reserve_gib    = opts_.gpu1_reserve_gib;
    lopts.max_gpu0_experts    = opts_.max_gpu0_experts;
    lopts.max_gpu1_experts    = opts_.max_gpu1_experts;
    lopts.kv_and_scratch_bytes = kv_bytes + gdp_bytes + scratch_est;

    weights_.load(st, c_, lopts);

    CUDA_CHECK(cudaSetDevice(0));
    {
        cudaDeviceProp p0{};
        CUDA_CHECK(cudaGetDeviceProperties(&p0, 0));
        gpu0_sm_count_ = p0.multiProcessorCount;
        if (weights_.n_experts_gpu1 > 0) {
            cudaDeviceProp p1{};
            CUDA_CHECK(cudaGetDeviceProperties(&p1, 1));
            gpu1_sm_count_ = p1.multiProcessorCount;
        }
    }
    {
        // Dynamically cap prefix cache to <= 25% of remaining free host RAM (min 512 MiB, max 8 GiB)
        // so 64 GiB systems never page/thrash after loading the CPU MXFP4 expert pool.
        size_t avail_phys = 0;
        bool have_mem = false;
#ifdef _WIN32
        MEMORYSTATUSEX ms{};
        ms.dwLength = sizeof(ms);
        if (GlobalMemoryStatusEx(&ms)) {
            avail_phys = (size_t)ms.ullAvailPhys;
            have_mem = true;
        }
#else
        std::ifstream mi("/proc/meminfo");
        std::string key, unit;
        unsigned long long kb = 0;
        while (mi >> key >> kb) {
            std::getline(mi, unit);
            if (key == "MemAvailable:") {
                avail_phys = (size_t)(kb * 1024ULL);
                have_mem = true;
                break;
            }
        }
#endif
        if (have_mem) {
            size_t quarter = avail_phys / 4ULL;
            constexpr size_t kMinCap = 512ULL * 1024 * 1024;
            constexpr size_t kMaxCap = 8ULL * 1024 * 1024 * 1024;
            max_prefix_bytes_ = std::max(kMinCap, std::min(kMaxCap, quarter));
        }
    }

    // Allocate persistent GDP state [n_slots, n_gdp, ...] + rollback snapshots [kMaxVerifyT - 1, n_gdp, ...]
    if (c_.n_gdp > 0) {
        size_t s_per = (size_t)c_.gdp_v_heads * c_.gdp_qk_dim * c_.gdp_v_dim;
        size_t qh_tot = (size_t)c_.n_gdp * (c_.gdp_conv_kernel - 1) * c_.gdp_qk_total();
        size_t kh_tot = (size_t)c_.n_gdp * (c_.gdp_conv_kernel - 1) * c_.gdp_num_hh * c_.gdp_qk_total();
        size_t vh_tot = (size_t)c_.n_gdp * (c_.gdp_conv_kernel - 1) * c_.gdp_num_hh * c_.gdp_v_total();
        gdp_S_slot_stride_  = (size_t)c_.n_gdp * s_per;
        gdp_qh_slot_stride_ = qh_tot;
        gdp_kh_slot_stride_ = kh_tot;
        gdp_vh_slot_stride_ = vh_tot;

        d_gdp_S_     = alloc_gpu0<float>((size_t)n_slots_ * gdp_S_slot_stride_);
        d_gdp_qhist_ = alloc_gpu0<float>((size_t)n_slots_ * qh_tot);
        d_gdp_khist_ = alloc_gpu0<float>((size_t)n_slots_ * kh_tot);
        d_gdp_vhist_ = alloc_gpu0<float>((size_t)n_slots_ * vh_tot);

        constexpr int n_snap = kMaxVerifyT - 1;
        d_gdp_S_snap_     = alloc_gpu0<float>((size_t)n_snap * gdp_S_slot_stride_);
        d_gdp_qhist_snap_ = alloc_gpu0<float>((size_t)n_snap * qh_tot);
        d_gdp_khist_snap_ = alloc_gpu0<float>((size_t)n_snap * kh_tot);
        d_gdp_vhist_snap_ = alloc_gpu0<float>((size_t)n_snap * vh_tot);
    }
    if (n_attn_slots_ > 0) {
        if (opts_.kv_q8) {
            d_k_cache_q8_ = alloc_gpu0<int8_t>((size_t)n_attn_slots_ * opts_.max_ctx * c_.head_dim);
            d_k_sc_q8_    = alloc_gpu0<__half>((size_t)n_attn_slots_ * opts_.max_ctx * nb_hd);
            d_v_cache_q8_ = alloc_gpu0<int8_t>((size_t)n_attn_slots_ * opts_.max_ctx * c_.head_dim);
            d_v_sc_q8_    = alloc_gpu0<__half>((size_t)n_attn_slots_ * opts_.max_ctx * nb_hd);
        } else {
            d_k_cache_    = alloc_gpu0<__half>((size_t)n_attn_slots_ * opts_.max_ctx * c_.head_dim);
            d_v_cache_    = alloc_gpu0<__half>((size_t)n_attn_slots_ * opts_.max_ctx * c_.head_dim);
        }
        d_idxk_cache_ = alloc_gpu0<__half>((size_t)n_attn_slots_ * opts_.max_ctx * c_.dsa_head_dim);
    }

    // Scratch buffers sized for kMaxBatchT (1..8)
    constexpr size_t MT = (size_t)kMaxBatchT;
    d_emb_bf16_     = alloc_gpu0<uint16_t>(MT * c_.dim);
    d_R_            = alloc_gpu0<float>(MT * 3 * c_.dim);
    d_x_            = alloc_gpu0<float>(MT * c_.dim);
    d_rx_           = alloc_gpu0<float>(MT * c_.dim);
    d_sx_           = alloc_gpu0<float>(MT * c_.dim);
    d_u_            = alloc_gpu0<float>(MT * c_.dim);
    d_fu_           = alloc_gpu0<float>(MT * c_.dim);
    d_slot_h_final_ = alloc_gpu0<float>((size_t)n_slots_ * c_.dim);
    d_h_final_      = d_slot_h_final_; // slot 0 alias
    d_h_final_T_    = alloc_gpu0<float>(MT * c_.dim);
    d_mtp_hin_    = alloc_gpu0<float>(MT * c_.dim);
    d_mtp_h_      = alloc_gpu0<float>(c_.dim);
    d_mtp_fused_  = alloc_gpu0<float>(MT * 2 * c_.dim);
    d_mtp_x_      = alloc_gpu0<float>(MT * c_.dim);
    d_mtp_res_    = alloc_gpu0<float>(c_.dim);

    d_gdp_q_raw_  = alloc_gpu0<float>(MT * c_.gdp_qk_total());
    d_gdp_k_raw_  = alloc_gpu0<float>(MT * c_.gdp_num_hh * c_.gdp_qk_total());
    d_gdp_v_raw_  = alloc_gpu0<float>(MT * c_.gdp_num_hh * c_.gdp_v_total());
    d_gdp_q_      = alloc_gpu0<float>(MT * c_.gdp_qk_total());
    d_gdp_k_      = alloc_gpu0<float>(MT * c_.gdp_num_hh * c_.gdp_qk_total());
    d_gdp_v_      = alloc_gpu0<float>(MT * c_.gdp_num_hh * c_.gdp_v_total());
    d_gdp_dec_    = alloc_gpu0<float>(MT * c_.gdp_v_heads);
    d_gdp_beta_   = alloc_gpu0<float>(MT * c_.gdp_num_hh * c_.gdp_v_heads);
    d_gdp_gate_   = alloc_gpu0<float>(MT * c_.gdp_v_total());
    d_gdp_o_      = alloc_gpu0<float>(MT * c_.gdp_v_total());
    d_gdp_no_     = alloc_gpu0<float>(MT * c_.gdp_v_total());

    d_attn_q_     = alloc_gpu0<float>(MT * c_.n_heads * c_.head_dim);
    d_attn_k_     = alloc_gpu0<float>(MT * c_.head_dim);
    d_attn_v_     = alloc_gpu0<float>(MT * c_.head_dim);
    d_attn_o_     = alloc_gpu0<float>(MT * c_.n_heads * c_.head_dim);
    d_attn_split_ = alloc_gpu0<float>(MT * c_.n_heads * kSdsaSplits * (c_.head_dim + 2));
    d_idx_qin_    = alloc_gpu0<float>(MT * c_.dim);
    d_idx_q_      = alloc_gpu0<float>(MT * c_.dsa_n_heads * c_.dsa_head_dim);
    d_idx_k_raw_  = alloc_gpu0<float>(MT * c_.dsa_head_dim);
    d_idx_k_      = alloc_gpu0<float>(MT * c_.dsa_head_dim);
    d_idx_w_      = alloc_gpu0<float>(MT * c_.dsa_n_heads);
    d_dsa_scores_ = alloc_gpu0<float>(MT * opts_.max_ctx);
    d_dsa_sel_    = alloc_gpu0<int32_t>(MT * c_.dsa_topk);

    int max_ff = std::max(c_.hidden_dim, c_.expert_hidden);
    d_ffn_h_      = alloc_gpu0<float>(MT * max_ff);
    d_shared_out_ = alloc_gpu0<float>(MT * c_.dim);
    d_router_log_ = alloc_gpu0<float>(MT * c_.n_experts);
    d_latent_     = alloc_gpu0<float>(MT * c_.expert_latent);
    d_gpu0_route_ = alloc_gpu0<Gpu0RouteBuf>(1);
    d_gpu0_xq_    = alloc_gpu0<GpuQActBlock32>(MT * (c_.expert_latent / 32));
    d_gpu0_mid_   = alloc_gpu0<float>((size_t)kMaxBatchTopK * c_.expert_hidden);
    d_gpu0_mq_    = alloc_gpu0<GpuQActBlock32>((size_t)kMaxBatchTopK * (c_.expert_hidden / 32));
    d_gpu0_y_     = alloc_gpu0<float>(MT * c_.expert_latent);
    d_routed_n_   = alloc_gpu0<float>(MT * c_.expert_latent);
    d_routed_out_ = alloc_gpu0<float>(MT * c_.dim);

    d_logits_     = alloc_gpu0<float>(MT * c_.vocab_size);
    d_pick_       = alloc_gpu0<int32_t>(MT);
    d_dense_xq_   = alloc_gpu0<DenseQ8Act32>(MT * std::max({c_.dim * 2, c_.hidden_dim, c_.expert_hidden, c_.n_heads * c_.head_dim}) / 32);
    d_pos_         = alloc_gpu0<int32_t>(1);
    d_mtp_pos_     = alloc_gpu0<int32_t>(1);
    d_batch_slots_ = alloc_gpu0<int32_t>(kMaxBatchT);
    d_batch_pos_   = alloc_gpu0<int32_t>(kMaxBatchT);
    d_seq_         = alloc_gpu0<uint32_t>(1);
    d_seq_toks_    = alloc_gpu0<int32_t>((size_t)n_slots_ * opts_.max_ctx);
    d_slot_sample_params_ = alloc_gpu0<SampleParams>(n_slots_);
    d_sample_params_      = d_slot_sample_params_; // slot 0 alias
    d_sample_scratch_ = alloc_gpu0<uint8_t>(sample_bytes);
    CUDA_CHECK(cudaMemset(d_seq_, 0, sizeof(uint32_t)));
    for (int s = 0; s < n_slots_; ++s) {
        slot_sample_params_[s] = sample_params_;
        CUDA_CHECK(cudaMemcpy(d_slot_sample_params_ + s, &sample_params_, sizeof(SampleParams), cudaMemcpyHostToDevice));
    }

    const size_t total_exp = (size_t)weights_.total_moe_layers * c_.n_experts;
    d_exp_hits_   = alloc_gpu0<uint32_t>(std::max<size_t>(1, total_exp));
    d_hit_stats_  = alloc_gpu0<uint64_t>(3);
    CUDA_CHECK(cudaMemset(d_exp_hits_, 0, std::max<size_t>(1, total_exp) * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(d_hit_stats_, 0, 3 * sizeof(uint64_t)));
    h_exp_score_.assign(total_exp, 0.0f);

    // Mapped pinned DispatchSlot shared across GPU0 + GPU1 + CPU + tiny pinned staging for graph I/O
    CUDA_CHECK(cudaHostAlloc(&h_slot_, sizeof(DispatchSlot), cudaHostAllocMapped | cudaHostAllocPortable));
    std::memset((void*)h_slot_, 0, sizeof(DispatchSlot));
    CUDA_CHECK(cudaHostAlloc(&h_emb_stage_, 64ULL * c_.dim * sizeof(uint16_t), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_pos_stage_, 64ULL * sizeof(int32_t), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_pick_stage_, MT * sizeof(int32_t), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_tok_stage_, 64ULL * sizeof(int32_t), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_dma_stage_, c_.expert_total_bytes(), cudaHostAllocPortable));

    has_gpu1_ = (weights_.n_experts_gpu1 > 0);
    has_cpu_  = (weights_.n_experts_cpu  > 0);

    if (has_cpu_) {
        cpu_worker_.start(weights_.h_pool_cpu, c_.expert_total_bytes(),
                          c_.expert_latent, c_.expert_hidden, c_.sqrelu_clamp,
                          h_slot_, opts_.cpu_threads, opts_.force_no_vnni);
    }
    if (has_gpu1_) {
        CUDA_CHECK(cudaSetDevice(1));
        CUDA_CHECK(cudaStreamCreate(&gpu1_copy_stream_));
        CUDA_CHECK(cudaSetDevice(0));
        gpu1_worker_.init(1, weights_.d_pool_gpu1, c_.expert_total_bytes(),
                          c_.expert_latent, c_.expert_hidden, c_.sqrelu_clamp, h_slot_);
        gpu1_worker_.start_persistent();
    }

    reset();
    size_t free0_after = 0, tot0_after = 0;
    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaMemGetInfo(&free0_after, &tot0_after));
    std::printf("[engine] GPU0 VRAM free after init: %.2f / %.2f GiB (slots=%d, ctx=%d, kv=%s, kv_vram=%.2f GiB, prefix_cap=%.1f GiB)\n",
                free0_after / (1024.0 * 1024.0 * 1024.0), tot0_after / (1024.0 * 1024.0 * 1024.0),
                n_slots_, opts_.max_ctx, opts_.kv_q8 ? "q8" : "fp16", kv_bytes / kGiB,
                max_prefix_bytes_ / kGiB);
    } catch (...) {
        cleanup();
        throw;
    }
}

void Engine::capture_graph(cudaGraphExec_t& dst, const std::function<void()>& fn) {
    cudaGraph_t g = nullptr;
    bool capturing = false;
    try {
        CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
        capturing = true;
        fn();
        CUDA_CHECK(cudaStreamEndCapture(stream_, &g));
        capturing = false;
        CUDA_CHECK(cudaGraphInstantiate(&dst, g, 0));
        cudaGraphDestroy(g);
    } catch (...) {
        if (capturing) {
            cudaGraph_t bad = nullptr;
            cudaStreamEndCapture(stream_, &bad);
            if (bad) cudaGraphDestroy(bad);
        }
        if (g) cudaGraphDestroy(g);
        throw;
    }
}

void Engine::destroy_graphs() {
    for (int t = 0; t < kMaxVerifyT; ++t) {
        for (int s = 0; s < 2; ++s) {
            for (int m = 0; m < 3; ++m) {
                if (trunk_graphs_[t][s][m]) {
                    cudaGraphExecDestroy(trunk_graphs_[t][s][m]);
                    trunk_graphs_[t][s][m] = nullptr;
                }
            }
        }
        if (mtp_kv_graphs_[t]) {
            cudaGraphExecDestroy(mtp_kv_graphs_[t]);
            mtp_kv_graphs_[t] = nullptr;
        }
    }
    for (int b = 0; b < kMaxBatchT; ++b) {
        for (int k = 0; k < 5; ++k) {
            if (batch_graphs_[b][k]) {
                cudaGraphExecDestroy(batch_graphs_[b][k]);
                batch_graphs_[b][k] = nullptr;
            }
        }
    }
    for (int s = 0; s < 2; ++s) {
        for (int dv = 0; dv < 2; ++dv) {
            for (int sm = 0; sm < 2; ++sm) {
                if (mtp_graphs_[s][dv][sm]) {
                    cudaGraphExecDestroy(mtp_graphs_[s][dv][sm]);
                    mtp_graphs_[s][dv][sm] = nullptr;
                }
            }
        }
    }
}

Engine::~Engine() {
    cleanup();
}

void Engine::cleanup() noexcept {
    // Drain GPU0 stream FIRST while GPU1 & CPU workers are still running to answer in-flight MoE dispatches!
    if (stream_) {
        cudaSetDevice(0);
        cudaStreamSynchronize(stream_);
    }
    destroy_graphs();
    gpu1_worker_.shutdown();
    if (gpu1_copy_stream_) {
        cudaSetDevice(1);
        cudaStreamDestroy(gpu1_copy_stream_);
        gpu1_copy_stream_ = nullptr;
    }
    cpu_worker_.shutdown();
    cudaSetDevice(0);
    if (stream_) {
        cudaStreamDestroy(stream_);
        stream_ = nullptr;
    }
    for (int i = 0; i < 32; ++i) {
        if (step_ev_[i]) { cudaEventDestroy(step_ev_[i]); step_ev_[i] = nullptr; }
    }
    for (int i = 0; i < kMoeStreams; ++i) {
        if (moe_ev_done_[i]) { cudaEventDestroy(moe_ev_done_[i]); moe_ev_done_[i] = nullptr; }
        if (moe_cublas_[i])  { cublasDestroy(moe_cublas_[i]);     moe_cublas_[i]  = nullptr; }
        if (moe_streams_[i]) { cudaStreamDestroy(moe_streams_[i]); moe_streams_[i] = nullptr; }
    }
    if (moe_ev_start_) { cudaEventDestroy(moe_ev_start_); moe_ev_start_ = nullptr; }
    if (cublas_) {
        cublasDestroy(cublas_);
        cublas_ = nullptr;
    }
    for (void* p : gpu0_bufs_) cudaFree(p);
    gpu0_bufs_.clear();
    if (h_slot_)       { cudaFreeHost((void*)h_slot_);       h_slot_       = nullptr; }
    if (h_emb_stage_)  { cudaFreeHost((void*)h_emb_stage_);  h_emb_stage_  = nullptr; }
    if (h_pos_stage_)  { cudaFreeHost((void*)h_pos_stage_);  h_pos_stage_  = nullptr; }
    if (h_pick_stage_) { cudaFreeHost((void*)h_pick_stage_); h_pick_stage_ = nullptr; }
    if (h_tok_stage_)  { cudaFreeHost((void*)h_tok_stage_);  h_tok_stage_  = nullptr; }
    if (h_dma_stage_)  { cudaFreeHost((void*)h_dma_stage_);  h_dma_stage_  = nullptr; }
    weights_.free_all();
}

void Engine::reset() {
    for (int s = 0; s < n_slots_; ++s) slot_pos_[s] = 0;
    pos_ = 0;
    mtp_pos_ = 0;
    mtp_owner_slot_ = -1;
    CUDA_CHECK(cudaSetDevice(0));
    if (c_.n_gdp > 0) {
        CUDA_CHECK(cudaMemsetAsync(d_gdp_S_,     0, (size_t)n_slots_ * gdp_S_slot_stride_  * sizeof(float), stream_));
        CUDA_CHECK(cudaMemsetAsync(d_gdp_qhist_, 0, (size_t)n_slots_ * gdp_qh_slot_stride_ * sizeof(float), stream_));
        CUDA_CHECK(cudaMemsetAsync(d_gdp_khist_, 0, (size_t)n_slots_ * gdp_kh_slot_stride_ * sizeof(float), stream_));
        CUDA_CHECK(cudaMemsetAsync(d_gdp_vhist_, 0, (size_t)n_slots_ * gdp_vh_slot_stride_ * sizeof(float), stream_));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void Engine::reset_slot(int slot) {
    if (slot < 0 || slot >= n_slots_) throw std::runtime_error("invalid slot index");
    slot_pos_[slot] = 0;
    if (slot == 0) pos_ = 0;
    if (mtp_owner_slot_ == slot) {
        mtp_pos_ = 0;
        mtp_owner_slot_ = -1;
    }
    CUDA_CHECK(cudaSetDevice(0));
    if (c_.n_gdp > 0) {
        CUDA_CHECK(cudaMemsetAsync(d_gdp_S_     + (size_t)slot * gdp_S_slot_stride_,  0, gdp_S_slot_stride_  * sizeof(float), stream_));
        CUDA_CHECK(cudaMemsetAsync(d_gdp_qhist_ + (size_t)slot * gdp_qh_slot_stride_, 0, gdp_qh_slot_stride_ * sizeof(float), stream_));
        CUDA_CHECK(cudaMemsetAsync(d_gdp_khist_ + (size_t)slot * gdp_kh_slot_stride_, 0, gdp_kh_slot_stride_ * sizeof(float), stream_));
        CUDA_CHECK(cudaMemsetAsync(d_gdp_vhist_ + (size_t)slot * gdp_vh_slot_stride_, 0, gdp_vh_slot_stride_ * sizeof(float), stream_));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void Engine::set_sample_params(const SampleParams& sp) {
    set_slot_sample_params(0, sp);
}

void Engine::set_slot_sample_params(int slot, const SampleParams& sp) {
    if (slot < 0 || slot >= n_slots_) throw std::runtime_error("invalid slot index");
    slot_sample_params_[slot] = sp;
    if (slot == 0) sample_params_ = sp;
    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaMemcpyAsync(d_slot_sample_params_ + slot, &slot_sample_params_[slot], sizeof(SampleParams),
                               cudaMemcpyHostToDevice, stream_));
}

void Engine::set_draft_vocab(int v) {
    if (v < 0) v = 0;
    if (v > c_.vocab_size) v = 0;
    if (v != draft_vocab_) {
        draft_vocab_ = v;
        // Re-capture MTP graphs that use draft_vocab
        CUDA_CHECK(cudaSetDevice(0));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        for (int s = 0; s < 2; ++s) {
            for (int sm = 0; sm < 2; ++sm) {
                if (mtp_graphs_[s][1][sm]) {
                    cudaGraphExecDestroy(mtp_graphs_[s][1][sm]);
                    mtp_graphs_[s][1][sm] = nullptr;
                }
            }
        }
    }
}

void Engine::rollback_gdp(int snap_idx) {
    if (c_.n_gdp <= 0) return;
    const size_t s_tot  = (size_t)c_.n_gdp * c_.gdp_v_heads * c_.gdp_qk_dim * c_.gdp_v_dim;
    const size_t qh_tot = (size_t)c_.n_gdp * (c_.gdp_conv_kernel - 1) * c_.gdp_qk_total();
    const size_t kh_tot = (size_t)c_.n_gdp * (c_.gdp_conv_kernel - 1) * c_.gdp_num_hh * c_.gdp_qk_total();
    const size_t vh_tot = (size_t)c_.n_gdp * (c_.gdp_conv_kernel - 1) * c_.gdp_num_hh * c_.gdp_v_total();

    CUDA_CHECK(cudaMemcpyAsync(d_gdp_S_,     d_gdp_S_snap_     + (size_t)snap_idx * s_tot,  s_tot  * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_gdp_qhist_, d_gdp_qhist_snap_ + (size_t)snap_idx * qh_tot, qh_tot * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_gdp_khist_, d_gdp_khist_snap_ + (size_t)snap_idx * kh_tot, kh_tot * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_gdp_vhist_, d_gdp_vhist_snap_ + (size_t)snap_idx * vh_tot, vh_tot * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
}

void Engine::run_gdp_block(const BlockWeights& bw, int gdp_idx, const float* d_x, float* d_out, int T) {
    if (bw.wq.is_q8() || bw.wk.is_q8() || bw.wv.is_q8() ||
        bw.w_decay.is_q8() || bw.w_beta.is_q8() || bw.wo_gate.is_q8()) {
        launch_quant_dense_act(d_x, d_dense_xq_, c_.dim, stream_, T);
    }
    launch_bf16_matvec_T(bw.wq,      d_x, d_gdp_q_raw_, T, stream_, d_dense_xq_, true);
    launch_bf16_matvec_T(bw.wk,      d_x, d_gdp_k_raw_, T, stream_, d_dense_xq_, true);
    launch_bf16_matvec_T(bw.wv,      d_x, d_gdp_v_raw_, T, stream_, d_dense_xq_, true);
    launch_bf16_matvec_T(bw.w_decay, d_x, d_gdp_dec_,   T, stream_, d_dense_xq_, true);
    launch_bf16_matvec_T(bw.w_beta,  d_x, d_gdp_beta_,  T, stream_, d_dense_xq_, true);
    launch_bf16_matvec_T(bw.wo_gate, d_x, d_gdp_gate_,  T, stream_, d_dense_xq_, true);

    const int km1 = c_.gdp_conv_kernel - 1;
    const size_t q_ch = (size_t)c_.gdp_qk_total();
    const size_t k_ch = (size_t)c_.gdp_num_hh * q_ch;
    const size_t v_ch = (size_t)c_.gdp_num_hh * c_.gdp_v_total();

    const size_t qh_layer = (size_t)km1 * q_ch;
    const size_t kh_layer = (size_t)km1 * k_ch;
    const size_t vh_layer = (size_t)km1 * v_ch;

    float* qh_snap = (T > 1) ? (d_gdp_qhist_snap_ + (size_t)gdp_idx * qh_layer) : nullptr;
    float* kh_snap = (T > 1) ? (d_gdp_khist_snap_ + (size_t)gdp_idx * kh_layer) : nullptr;
    float* vh_snap = (T > 1) ? (d_gdp_vhist_snap_ + (size_t)gdp_idx * vh_layer) : nullptr;

    launch_gdp_conv1d_silu(d_gdp_qhist_ + (size_t)gdp_idx * qh_layer,
                           d_gdp_q_raw_, bw.q_conv1d, d_gdp_q_, (int)q_ch, c_.gdp_conv_kernel, stream_,
                           T, qh_snap, (size_t)c_.n_gdp * qh_layer);
    launch_gdp_conv1d_silu(d_gdp_khist_ + (size_t)gdp_idx * kh_layer,
                           d_gdp_k_raw_, bw.k_conv1d, d_gdp_k_, (int)k_ch, c_.gdp_conv_kernel, stream_,
                           T, kh_snap, (size_t)c_.n_gdp * kh_layer);
    launch_gdp_conv1d_silu(d_gdp_vhist_ + (size_t)gdp_idx * vh_layer,
                           d_gdp_v_raw_, bw.v_conv1d, d_gdp_v_, (int)v_ch, c_.gdp_conv_kernel, stream_,
                           T, vh_snap, (size_t)c_.n_gdp * vh_layer);

    launch_gdp_l2norm_qk(d_gdp_q_, d_gdp_k_, c_.gdp_qk_heads, c_.gdp_qk_dim, c_.gdp_num_hh, stream_, T);

    const size_t s_per = (size_t)c_.gdp_v_heads * c_.gdp_qk_dim * c_.gdp_v_dim;
    float* s_snap = (T > 1) ? (d_gdp_S_snap_ + (size_t)gdp_idx * s_per) : nullptr;
    launch_gdp_recur_step(d_gdp_S_ + (size_t)gdp_idx * s_per,
                          d_gdp_q_, d_gdp_k_, d_gdp_v_,
                          d_gdp_dec_, d_gdp_beta_, bw.a_log, bw.dt_bias,
                          d_gdp_o_,
                          c_.gdp_qk_heads, c_.gdp_v_heads, c_.gdp_qk_dim, c_.gdp_v_dim,
                          c_.gdp_num_hh, c_.gdp_decay_lb, stream_,
                          T, s_snap, (size_t)c_.n_gdp * s_per);

    launch_gdp_mamba2_gate_norm(d_gdp_o_, d_gdp_gate_, bw.o_norm, d_gdp_no_,
                                c_.gdp_v_heads, c_.gdp_v_dim, c_.norm_eps, stream_, T);
    launch_bf16_matvec_T(bw.wo, d_gdp_no_, d_out, T, stream_, d_dense_xq_);
}

void Engine::run_sdsa_block(const BlockWeights& bw, int attn_slot, const int32_t* d_pos,
                            bool sparse_mode, const float* d_x, float* d_out, int T)
{
    if (bw.wq.is_q8() || bw.wk.is_q8() || bw.wv.is_q8() || bw.idx_wk.is_q8()) {
        launch_quant_dense_act(d_x, d_dense_xq_, c_.dim, stream_, T);
    }
    launch_bf16_matvec_T(bw.wq, d_x, d_attn_q_, T, stream_, d_dense_xq_, true);
    launch_bf16_matvec_T(bw.wk, d_x, d_attn_k_, T, stream_, d_dense_xq_, true);
    launch_bf16_matvec_T(bw.wv, d_x, d_attn_v_, T, stream_, d_dense_xq_, true);

    launch_bf16_matvec_T(bw.idx_wk, d_x, d_idx_k_raw_, T, stream_, d_dense_xq_, true);
    launch_layernorm(d_idx_k_raw_, bw.idx_k_norm_w, bw.idx_k_norm_b, d_idx_k_,
                     c_.dsa_head_dim, c_.dsa_norm_eps, stream_, T);

    __half* ic = d_idxk_cache_ + (size_t)attn_slot * opts_.max_ctx * c_.dsa_head_dim;
    if (opts_.kv_q8) {
        const size_t nb_hd = (size_t)(c_.head_dim / 32);
        int8_t* kq = d_k_cache_q8_ + (size_t)attn_slot * opts_.max_ctx * c_.head_dim;
        __half* ks = d_k_sc_q8_    + (size_t)attn_slot * opts_.max_ctx * nb_hd;
        int8_t* vq = d_v_cache_q8_ + (size_t)attn_slot * opts_.max_ctx * c_.head_dim;
        __half* vs = d_v_sc_q8_    + (size_t)attn_slot * opts_.max_ctx * nb_hd;
        launch_kv_store_q8(d_attn_k_, d_attn_v_, d_idx_k_, kq, ks, vq, vs, ic,
                           d_pos, c_.head_dim, c_.dsa_head_dim, stream_, T);
    } else {
        __half* kc = d_k_cache_    + (size_t)attn_slot * opts_.max_ctx * c_.head_dim;
        __half* vc = d_v_cache_    + (size_t)attn_slot * opts_.max_ctx * c_.head_dim;
        launch_kv_store_f16(d_attn_k_, d_attn_v_, d_idx_k_, kc, vc, ic,
                            d_pos, c_.head_dim, c_.dsa_head_dim, stream_, T);
    }

    if (sparse_mode) {
        launch_layernorm(d_x, bw.idx_q_norm_w, bw.idx_q_norm_b, d_idx_qin_,
                         c_.dim, c_.dsa_norm_eps, stream_, T);
        launch_bf16_matvec_T(bw.idx_wq_b, d_idx_qin_, d_idx_q_, T, stream_, d_dense_xq_);
        launch_bf16_matvec_T(bw.idx_weights, d_x, d_idx_w_, T, stream_, d_dense_xq_);
        launch_dsa_score(d_idx_q_, d_idx_w_, ic, d_dsa_scores_,
                         d_pos, opts_.max_ctx, c_.dsa_n_heads, c_.dsa_head_dim, stream_, T);
        launch_dsa_topk(d_dsa_scores_, d_dsa_sel_, d_pos, opts_.max_ctx, c_.dsa_topk, stream_, T);
    }

    if (opts_.kv_q8) {
        const size_t nb_hd = (size_t)(c_.head_dim / 32);
        const int8_t* kq = d_k_cache_q8_ + (size_t)attn_slot * opts_.max_ctx * c_.head_dim;
        const __half* ks = d_k_sc_q8_    + (size_t)attn_slot * opts_.max_ctx * nb_hd;
        const int8_t* vq = d_v_cache_q8_ + (size_t)attn_slot * opts_.max_ctx * c_.head_dim;
        const __half* vs = d_v_sc_q8_    + (size_t)attn_slot * opts_.max_ctx * nb_hd;
        launch_sdsa_attn_decode_q8(d_attn_q_, kq, ks, vq, vs, d_dsa_sel_,
                                   d_pos, c_.dsa_topk,
                                   d_attn_o_, d_attn_split_, c_.n_heads, c_.head_dim, stream_, T);
    } else {
        const __half* kc = d_k_cache_ + (size_t)attn_slot * opts_.max_ctx * c_.head_dim;
        const __half* vc = d_v_cache_ + (size_t)attn_slot * opts_.max_ctx * c_.head_dim;
        launch_sdsa_attn_decode(d_attn_q_, kc, vc, d_dsa_sel_,
                                d_pos, c_.dsa_topk,
                                d_attn_o_, d_attn_split_, c_.n_heads, c_.head_dim, stream_, T);
    }
    launch_bf16_matvec_T(bw.wo, d_attn_o_, d_out, T, stream_, d_dense_xq_);
}

void Engine::run_gdp_block_batch(const BlockWeights& bw, int gdp_idx, const float* d_x, float* d_out, int B) {
    if (bw.wq.is_q8() || bw.wk.is_q8() || bw.wv.is_q8() ||
        bw.w_decay.is_q8() || bw.w_beta.is_q8() || bw.wo_gate.is_q8()) {
        launch_quant_dense_act(d_x, d_dense_xq_, c_.dim, stream_, B);
    }
    launch_bf16_matvec_T(bw.wq,      d_x, d_gdp_q_raw_, B, stream_, d_dense_xq_, true);
    launch_bf16_matvec_T(bw.wk,      d_x, d_gdp_k_raw_, B, stream_, d_dense_xq_, true);
    launch_bf16_matvec_T(bw.wv,      d_x, d_gdp_v_raw_, B, stream_, d_dense_xq_, true);
    launch_bf16_matvec_T(bw.w_decay, d_x, d_gdp_dec_,   B, stream_, d_dense_xq_, true);
    launch_bf16_matvec_T(bw.w_beta,  d_x, d_gdp_beta_,  B, stream_, d_dense_xq_, true);
    launch_bf16_matvec_T(bw.wo_gate, d_x, d_gdp_gate_,  B, stream_, d_dense_xq_, true);

    const int km1 = c_.gdp_conv_kernel - 1;
    const size_t q_ch = (size_t)c_.gdp_qk_total();
    const size_t k_ch = (size_t)c_.gdp_num_hh * q_ch;
    const size_t v_ch = (size_t)c_.gdp_num_hh * c_.gdp_v_total();

    const size_t qh_layer = (size_t)km1 * q_ch;
    const size_t kh_layer = (size_t)km1 * k_ch;
    const size_t vh_layer = (size_t)km1 * v_ch;

    launch_gdp_conv1d_silu_batch(d_gdp_qhist_ + (size_t)gdp_idx * qh_layer, gdp_qh_slot_stride_,
                                 d_batch_slots_, d_gdp_q_raw_, bw.q_conv1d, d_gdp_q_,
                                 (int)q_ch, c_.gdp_conv_kernel, B, stream_);
    launch_gdp_conv1d_silu_batch(d_gdp_khist_ + (size_t)gdp_idx * kh_layer, gdp_kh_slot_stride_,
                                 d_batch_slots_, d_gdp_k_raw_, bw.k_conv1d, d_gdp_k_,
                                 (int)k_ch, c_.gdp_conv_kernel, B, stream_);
    launch_gdp_conv1d_silu_batch(d_gdp_vhist_ + (size_t)gdp_idx * vh_layer, gdp_vh_slot_stride_,
                                 d_batch_slots_, d_gdp_v_raw_, bw.v_conv1d, d_gdp_v_,
                                 (int)v_ch, c_.gdp_conv_kernel, B, stream_);

    launch_gdp_l2norm_qk(d_gdp_q_, d_gdp_k_, c_.gdp_qk_heads, c_.gdp_qk_dim, c_.gdp_num_hh, stream_, B);

    const size_t s_per = (size_t)c_.gdp_v_heads * c_.gdp_qk_dim * c_.gdp_v_dim;
    launch_gdp_recur_step_batch(d_gdp_S_ + (size_t)gdp_idx * s_per, gdp_S_slot_stride_,
                                d_batch_slots_, d_gdp_q_, d_gdp_k_, d_gdp_v_,
                                d_gdp_dec_, d_gdp_beta_, bw.a_log, bw.dt_bias,
                                d_gdp_o_,
                                c_.gdp_qk_heads, c_.gdp_v_heads, c_.gdp_qk_dim, c_.gdp_v_dim,
                                c_.gdp_num_hh, c_.gdp_decay_lb, B, stream_);

    launch_gdp_mamba2_gate_norm(d_gdp_o_, d_gdp_gate_, bw.o_norm, d_gdp_no_,
                                c_.gdp_v_heads, c_.gdp_v_dim, c_.norm_eps, stream_, B);
    launch_bf16_matvec_T(bw.wo, d_gdp_no_, d_out, B, stream_, d_dense_xq_);
}

void Engine::run_sdsa_block_batch(const BlockWeights& bw, int attn_idx, bool any_sparse, int max_n_keys,
                                  const float* d_x, float* d_out, int B)
{
    if (bw.wq.is_q8() || bw.wk.is_q8() || bw.wv.is_q8() || bw.idx_wk.is_q8()) {
        launch_quant_dense_act(d_x, d_dense_xq_, c_.dim, stream_, B);
    }
    launch_bf16_matvec_T(bw.wq, d_x, d_attn_q_, B, stream_, d_dense_xq_, true);
    launch_bf16_matvec_T(bw.wk, d_x, d_attn_k_, B, stream_, d_dense_xq_, true);
    launch_bf16_matvec_T(bw.wv, d_x, d_attn_v_, B, stream_, d_dense_xq_, true);

    launch_bf16_matvec_T(bw.idx_wk, d_x, d_idx_k_raw_, B, stream_, d_dense_xq_, true);
    launch_layernorm(d_idx_k_raw_, bw.idx_k_norm_w, bw.idx_k_norm_b, d_idx_k_,
                     c_.dsa_head_dim, c_.dsa_norm_eps, stream_, B);

    const size_t slot_kv_stride  = (size_t)c_.n_attn * opts_.max_ctx * c_.head_dim;
    const size_t slot_idx_stride = (size_t)c_.n_attn * opts_.max_ctx * c_.dsa_head_dim;
    __half* ic_base = d_idxk_cache_ + (size_t)attn_idx * opts_.max_ctx * c_.dsa_head_dim;
    if (opts_.kv_q8) {
        const size_t nb_hd = (size_t)(c_.head_dim / 32);
        const size_t slot_sc_stride = (size_t)c_.n_attn * opts_.max_ctx * nb_hd;
        int8_t* kq = d_k_cache_q8_ + (size_t)attn_idx * opts_.max_ctx * c_.head_dim;
        __half* ks = d_k_sc_q8_    + (size_t)attn_idx * opts_.max_ctx * nb_hd;
        int8_t* vq = d_v_cache_q8_ + (size_t)attn_idx * opts_.max_ctx * c_.head_dim;
        __half* vs = d_v_sc_q8_    + (size_t)attn_idx * opts_.max_ctx * nb_hd;
        launch_kv_store_q8_batch(d_attn_k_, d_attn_v_, d_idx_k_, kq, ks, vq, vs, ic_base,
                                 slot_kv_stride, slot_sc_stride, slot_idx_stride,
                                 d_batch_slots_, d_batch_pos_, c_.head_dim, c_.dsa_head_dim, B, stream_);
    } else {
        __half* kc = d_k_cache_ + (size_t)attn_idx * opts_.max_ctx * c_.head_dim;
        __half* vc = d_v_cache_ + (size_t)attn_idx * opts_.max_ctx * c_.head_dim;
        launch_kv_store_f16_batch(d_attn_k_, d_attn_v_, d_idx_k_, kc, vc, ic_base,
                                  slot_kv_stride, slot_idx_stride,
                                  d_batch_slots_, d_batch_pos_, c_.head_dim, c_.dsa_head_dim, B, stream_);
    }

    if (any_sparse) {
        launch_layernorm(d_x, bw.idx_q_norm_w, bw.idx_q_norm_b, d_idx_qin_,
                         c_.dim, c_.dsa_norm_eps, stream_, B);
        launch_bf16_matvec_T(bw.idx_wq_b, d_idx_qin_, d_idx_q_, B, stream_, d_dense_xq_);
        launch_bf16_matvec_T(bw.idx_weights, d_x, d_idx_w_, B, stream_, d_dense_xq_);
        launch_dsa_score_batch(d_idx_q_, d_idx_w_, ic_base, slot_idx_stride, d_dsa_scores_,
                               d_batch_slots_, d_batch_pos_, max_n_keys, c_.dsa_topk,
                               c_.dsa_n_heads, c_.dsa_head_dim, B, stream_);
        launch_dsa_topk_batch(d_dsa_scores_, d_dsa_sel_, d_batch_pos_, max_n_keys, c_.dsa_topk, B, stream_);
    }

    if (opts_.kv_q8) {
        const size_t nb_hd = (size_t)(c_.head_dim / 32);
        const size_t slot_sc_stride = (size_t)c_.n_attn * opts_.max_ctx * nb_hd;
        const int8_t* kq = d_k_cache_q8_ + (size_t)attn_idx * opts_.max_ctx * c_.head_dim;
        const __half* ks = d_k_sc_q8_    + (size_t)attn_idx * opts_.max_ctx * nb_hd;
        const int8_t* vq = d_v_cache_q8_ + (size_t)attn_idx * opts_.max_ctx * c_.head_dim;
        const __half* vs = d_v_sc_q8_    + (size_t)attn_idx * opts_.max_ctx * nb_hd;
        launch_sdsa_attn_decode_q8_batch(d_attn_q_, kq, ks, vq, vs, slot_kv_stride, slot_sc_stride,
                                         d_dsa_sel_, d_batch_slots_, d_batch_pos_, c_.dsa_topk,
                                         d_attn_o_, d_attn_split_, c_.n_heads, c_.head_dim, B, stream_);
    } else {
        const __half* kc = d_k_cache_ + (size_t)attn_idx * opts_.max_ctx * c_.head_dim;
        const __half* vc = d_v_cache_ + (size_t)attn_idx * opts_.max_ctx * c_.head_dim;
        launch_sdsa_attn_decode_batch(d_attn_q_, kc, vc, slot_kv_stride,
                                      d_dsa_sel_, d_batch_slots_, d_batch_pos_, c_.dsa_topk,
                                      d_attn_o_, d_attn_split_, c_.n_heads, c_.head_dim, B, stream_);
    }
    launch_bf16_matvec_T(bw.wo, d_attn_o_, d_out, B, stream_, d_dense_xq_);
}

void Engine::enqueue_trunk_batch(int B, bool any_sparse, int max_n_keys) {
    launch_wr_init(d_emb_bf16_, d_R_, c_.dim, stream_, B);
    const size_t exp_stride = c_.expert_total_bytes();

    for (size_t bi = 0; bi < c_.blocks.size(); ++bi) {
        const auto& bd = c_.blocks[bi];
        const auto& bw = weights_.blocks[bi];

        if (bd.ffn == 'E') {
            launch_wr_read_rmsnorm(d_R_, bw.moe_sc_read, bw.moe_sc_norm, d_rx_, c_.dim, c_.norm_eps, stream_, B);
            if (bw.gate.is_q8() || bw.latent_down.is_q8()) launch_quant_dense_act(d_rx_, d_dense_xq_, c_.dim, stream_, B);
            launch_bf16_matvec_T(bw.gate,        d_rx_, d_router_log_, B, stream_, d_dense_xq_, true);
            launch_bf16_matvec_T(bw.latent_down, d_rx_, d_latent_,     B, stream_, d_dense_xq_, true);
            launch_moe_route_and_dispatch(
                d_router_log_, bw.router_biases, d_latent_,
                weights_.d_expert_loc + (size_t)bd.moe_idx * c_.n_experts,
                d_exp_hits_ + (size_t)bd.moe_idx * c_.n_experts,
                d_hit_stats_,
                d_gpu0_route_, h_slot_, d_seq_,
                c_.n_experts, c_.top_k, c_.expert_latent, c_.expert_hidden,
                c_.routed_scale, c_.sqrelu_clamp, c_.bias_on_logits, opts_.exact_mxfp4,
                has_gpu1_, has_cpu_, stream_, B);
        }

        if (bd.mixer != 0) {
            launch_wr_read_rmsnorm(d_R_, bw.attn_read, bw.attn_norm, d_x_, c_.dim, c_.norm_eps, stream_, B);
            if (bd.mixer == 'M') {
                run_gdp_block_batch(bw, bd.gdp_idx, d_x_, d_u_, B);
            } else {
                run_sdsa_block_batch(bw, bd.attn_idx, any_sparse, max_n_keys, d_x_, d_u_, B);
            }
            launch_wr_write(d_R_, d_u_, bw.attn_write, bw.attn_retain, c_.dim, c_.wr_max_forget, stream_, B);
        }

        if (bd.ffn == '-') {
            launch_wr_read_rmsnorm(d_R_, bw.ffn_read, bw.ffn_norm, d_sx_, c_.dim, c_.norm_eps, stream_, B);
            launch_bf16_matvec_T(bw.ffn_w1, d_sx_, d_ffn_h_, B, stream_, d_dense_xq_);
            launch_clamped_sqrelu(d_ffn_h_, B * c_.hidden_dim, c_.sqrelu_clamp, stream_);
            launch_bf16_matvec_T(bw.ffn_w2, d_ffn_h_, d_fu_, B, stream_, d_dense_xq_);
            launch_wr_write(d_R_, d_fu_, bw.ffn_write, bw.ffn_retain, c_.dim, c_.wr_max_forget, stream_, B);
        } else if (bd.ffn == 'E') {
            launch_wr_read_rmsnorm(d_R_, bw.ffn_read, bw.ffn_norm, d_sx_, c_.dim, c_.norm_eps, stream_, B);
            launch_bf16_matvec_T(bw.shared_w1, d_sx_, d_ffn_h_, B, stream_, d_dense_xq_);
            launch_clamped_sqrelu(d_ffn_h_, B * c_.expert_hidden, c_.sqrelu_clamp, stream_);
            launch_bf16_matvec_T(bw.shared_w2, d_ffn_h_, d_shared_out_, B, stream_, d_dense_xq_);

            launch_moe_gpu0_mxfp4(
                weights_.d_pool_gpu0, exp_stride, d_gpu0_route_, d_latent_,
                d_gpu0_xq_, d_gpu0_mid_, d_gpu0_mq_, d_gpu0_y_,
                c_.expert_latent, c_.expert_hidden, c_.sqrelu_clamp, opts_.exact_mxfp4, stream_, B);

            launch_moe_join_and_norm(
                d_gpu0_y_, h_slot_, d_seq_, has_gpu1_, has_cpu_,
                bw.routed_norm, d_routed_n_, c_.expert_latent, c_.norm_eps, stream_, B);

            launch_bf16_matvec_T(bw.latent_up, d_routed_n_, d_routed_out_, B, stream_, d_dense_xq_);
            launch_vec_add(d_routed_out_, d_shared_out_, d_fu_, B * c_.dim, stream_);
            launch_wr_write(d_R_, d_fu_, bw.ffn_write, bw.ffn_retain, c_.dim, c_.wr_max_forget, stream_, B);
        }
    }

    launch_wr_read_rmsnorm(d_R_, weights_.wr_readout, weights_.norm_w, d_h_final_T_, c_.dim, c_.norm_eps, stream_, B);
    launch_bf16_matvec_T(weights_.output_head, d_h_final_T_, d_logits_, B, stream_, d_dense_xq_);
}

void Engine::enqueue_trunk_step(int T, bool sparse_mode, bool compute_logits, bool sampled) {
    launch_wr_init(d_emb_bf16_, d_R_, c_.dim, stream_, T);

    const size_t exp_stride = c_.expert_total_bytes();

    for (size_t bi = 0; bi < c_.blocks.size(); ++bi) {
        const auto& bd = c_.blocks[bi];
        const auto& bw = weights_.blocks[bi];

        if (bd.ffn == 'E') {
            launch_wr_read_rmsnorm(d_R_, bw.moe_sc_read, bw.moe_sc_norm, d_rx_, c_.dim, c_.norm_eps, stream_, T);
            if (bw.gate.is_q8() || bw.latent_down.is_q8()) launch_quant_dense_act(d_rx_, d_dense_xq_, c_.dim, stream_, T);
            launch_bf16_matvec_T(bw.gate,        d_rx_, d_router_log_, T, stream_, d_dense_xq_, true);
            launch_bf16_matvec_T(bw.latent_down, d_rx_, d_latent_,     T, stream_, d_dense_xq_, true);
            launch_moe_route_and_dispatch(
                d_router_log_, bw.router_biases, d_latent_,
                weights_.d_expert_loc + (size_t)bd.moe_idx * c_.n_experts,
                d_exp_hits_ + (size_t)bd.moe_idx * c_.n_experts,
                d_hit_stats_,
                d_gpu0_route_, h_slot_, d_seq_,
                c_.n_experts, c_.top_k, c_.expert_latent, c_.expert_hidden,
                c_.routed_scale, c_.sqrelu_clamp, c_.bias_on_logits, opts_.exact_mxfp4,
                has_gpu1_, has_cpu_, stream_, T);
        }

        if (bd.mixer != 0) {
            launch_wr_read_rmsnorm(d_R_, bw.attn_read, bw.attn_norm, d_x_, c_.dim, c_.norm_eps, stream_, T);
            if (bd.mixer == 'M') {
                run_gdp_block(bw, bd.gdp_idx, d_x_, d_u_, T);
            } else {
                run_sdsa_block(bw, bd.attn_idx, d_pos_, sparse_mode, d_x_, d_u_, T);
            }
            launch_wr_write(d_R_, d_u_, bw.attn_write, bw.attn_retain, c_.dim, c_.wr_max_forget, stream_, T);
        }

        if (bd.ffn == '-') {
            launch_wr_read_rmsnorm(d_R_, bw.ffn_read, bw.ffn_norm, d_sx_, c_.dim, c_.norm_eps, stream_, T);
            launch_bf16_matvec_T(bw.ffn_w1, d_sx_, d_ffn_h_, T, stream_, d_dense_xq_);
            launch_clamped_sqrelu(d_ffn_h_, T * c_.hidden_dim, c_.sqrelu_clamp, stream_);
            launch_bf16_matvec_T(bw.ffn_w2, d_ffn_h_, d_fu_, T, stream_, d_dense_xq_);
            launch_wr_write(d_R_, d_fu_, bw.ffn_write, bw.ffn_retain, c_.dim, c_.wr_max_forget, stream_, T);
        } else if (bd.ffn == 'E') {
            launch_wr_read_rmsnorm(d_R_, bw.ffn_read, bw.ffn_norm, d_sx_, c_.dim, c_.norm_eps, stream_, T);
            launch_bf16_matvec_T(bw.shared_w1, d_sx_, d_ffn_h_, T, stream_, d_dense_xq_);
            launch_clamped_sqrelu(d_ffn_h_, T * c_.expert_hidden, c_.sqrelu_clamp, stream_);
            launch_bf16_matvec_T(bw.shared_w2, d_ffn_h_, d_shared_out_, T, stream_, d_dense_xq_);

            launch_moe_gpu0_mxfp4(
                weights_.d_pool_gpu0, exp_stride, d_gpu0_route_, d_latent_,
                d_gpu0_xq_, d_gpu0_mid_, d_gpu0_mq_, d_gpu0_y_,
                c_.expert_latent, c_.expert_hidden, c_.sqrelu_clamp, opts_.exact_mxfp4, stream_, T);

            launch_moe_join_and_norm(
                d_gpu0_y_, h_slot_, d_seq_, has_gpu1_, has_cpu_,
                bw.routed_norm, d_routed_n_, c_.expert_latent, c_.norm_eps, stream_, T);

            launch_bf16_matvec_T(bw.latent_up, d_routed_n_, d_routed_out_, T, stream_, d_dense_xq_);
            launch_vec_add(d_routed_out_, d_shared_out_, d_fu_, T * c_.dim, stream_);
            launch_wr_write(d_R_, d_fu_, bw.ffn_write, bw.ffn_retain, c_.dim, c_.wr_max_forget, stream_, T);
        }

        if (block_hook_ && T == 1) {
            std::vector<float> hR(3 * c_.dim);
            CUDA_CHECK(cudaMemcpyAsync(hR.data(), d_R_, 3 * c_.dim * sizeof(float), cudaMemcpyDeviceToHost, stream_));
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            block_hook_(bd.blk, bd.layer_id, hR);
        }
    }

    float* h_dst = (T == 1) ? d_h_final_ : d_h_final_T_;
    launch_wr_read_rmsnorm(d_R_, weights_.wr_readout, weights_.norm_w, h_dst, c_.dim, c_.norm_eps, stream_, T);
    if (compute_logits) {
        launch_bf16_matvec_T(weights_.output_head, h_dst, d_logits_, T, stream_, d_dense_xq_);
        if (sampled) {
            sample_rows(d_logits_, c_.vocab_size, T, d_sample_params_, d_pos_,
                        d_seq_toks_, d_pick_, d_sample_scratch_, stream_);
        } else {
            launch_argmax(d_logits_, d_pick_, c_.vocab_size, stream_, T);
        }
    }
}

void Engine::enqueue_mtp_step(bool sparse_mode, bool use_draft_vocab, bool sampled) {
    const auto& mtp = weights_.mtp;
    const auto& mb  = mtp.blk;

    launch_mtp_fuse_eh(d_emb_bf16_, d_mtp_hin_, mtp.norm_e, mtp.norm_h, d_mtp_fused_, c_.dim, c_.norm_eps, stream_, 1);
    launch_bf16_matvec(mtp.eh_proj, d_mtp_fused_, d_mtp_x_, stream_, d_dense_xq_);

    if (mb.moe_sc_norm) {
        launch_rmsnorm(d_mtp_x_, mb.moe_sc_norm, d_rx_, c_.dim, c_.norm_eps, stream_, 1);
    } else {
        launch_rmsnorm(d_mtp_x_, mb.ffn_norm, d_rx_, c_.dim, c_.norm_eps, stream_, 1);
    }
    if (mb.gate.is_q8() || mb.latent_down.is_q8()) launch_quant_dense_act(d_rx_, d_dense_xq_, c_.dim, stream_, 1);
    launch_bf16_matvec(mb.gate,        d_rx_, d_router_log_, stream_, d_dense_xq_, true);
    launch_bf16_matvec(mb.latent_down, d_rx_, d_latent_,     stream_, d_dense_xq_, true);
    const bool mtp_ext_gpu1 = has_gpu1_ && !weights_.mtp_all_gpu0;
    const bool mtp_ext_cpu  = has_cpu_  && !weights_.mtp_all_gpu0;
    launch_moe_route_and_dispatch(
        d_router_log_, mb.router_biases, d_latent_,
        weights_.d_expert_loc + (size_t)mtp.moe_idx * c_.n_experts,
        d_exp_hits_ + (size_t)mtp.moe_idx * c_.n_experts,
        d_hit_stats_,
        d_gpu0_route_, (mtp_ext_gpu1 || mtp_ext_cpu) ? h_slot_ : nullptr, d_seq_,
        c_.n_experts, c_.top_k, c_.expert_latent, c_.expert_hidden,
        c_.routed_scale, c_.sqrelu_clamp, c_.bias_on_logits, opts_.exact_mxfp4,
        mtp_ext_gpu1, mtp_ext_cpu, stream_, 1);

    launch_rmsnorm(d_mtp_x_, mb.attn_norm, d_x_, c_.dim, c_.norm_eps, stream_, 1);
    run_sdsa_block(mb, mtp_kv_idx_, d_mtp_pos_, sparse_mode, d_x_, d_u_, 1);
    launch_vec_add(d_mtp_x_, d_u_, d_mtp_res_, c_.dim, stream_);

    launch_rmsnorm(d_mtp_res_, mb.ffn_norm, d_sx_, c_.dim, c_.norm_eps, stream_, 1);
    launch_bf16_matvec(mb.shared_w1, d_sx_, d_ffn_h_, stream_, d_dense_xq_);
    launch_clamped_sqrelu(d_ffn_h_, c_.expert_hidden, c_.sqrelu_clamp, stream_);
    launch_bf16_matvec(mb.shared_w2, d_ffn_h_, d_shared_out_, stream_, d_dense_xq_);

    launch_moe_gpu0_mxfp4(
        weights_.d_pool_gpu0, c_.expert_total_bytes(), d_gpu0_route_, d_latent_,
        d_gpu0_xq_, d_gpu0_mid_, d_gpu0_mq_, d_gpu0_y_,
        c_.expert_latent, c_.expert_hidden, c_.sqrelu_clamp, opts_.exact_mxfp4, stream_, 1);

    launch_moe_join_and_norm(
        d_gpu0_y_, (mtp_ext_gpu1 || mtp_ext_cpu) ? h_slot_ : nullptr, d_seq_, mtp_ext_gpu1, mtp_ext_cpu,
        mb.routed_norm, d_routed_n_, c_.expert_latent, c_.norm_eps, stream_, 1);

    launch_bf16_matvec(mb.latent_up, d_routed_n_, d_routed_out_, stream_, d_dense_xq_);
    launch_vec_add(d_routed_out_, d_shared_out_, d_fu_, c_.dim, stream_);
    launch_vec_add(d_mtp_res_, d_fu_, d_mtp_x_, c_.dim, stream_);
    launch_rmsnorm(d_mtp_x_, mtp.final_norm, d_mtp_h_, c_.dim, c_.norm_eps, stream_, 1);

    int eff_vocab = (use_draft_vocab && draft_vocab_ > 0 && draft_vocab_ < c_.vocab_size)
                        ? draft_vocab_
                        : c_.vocab_size;
    launch_bf16_matvec(weights_.output_head, d_mtp_h_, d_logits_, stream_, d_dense_xq_, false, eff_vocab);
    if (sampled) {
        // d_pos_ holds the target token position (mtp_pos + 1) so coupled sampling uses identical (seed, pos)!
        sample_rows(d_logits_, eff_vocab, 1, d_sample_params_, d_pos_,
                    d_seq_toks_, d_pick_, d_sample_scratch_, stream_);
    } else {
        launch_argmax(d_logits_, d_pick_, eff_vocab, stream_, 1);
    }
}

void Engine::enqueue_mtp_kv_only(int T) {
    const auto& mtp = weights_.mtp;
    const auto& mb  = mtp.blk;

    launch_mtp_fuse_eh(d_emb_bf16_, d_mtp_hin_, mtp.norm_e, mtp.norm_h, d_mtp_fused_, c_.dim, c_.norm_eps, stream_, T);
    launch_bf16_matvec_T(mtp.eh_proj, d_mtp_fused_, d_mtp_x_, T, stream_, d_dense_xq_);
    launch_rmsnorm(d_mtp_x_, mb.attn_norm, d_x_, c_.dim, c_.norm_eps, stream_, T);

    if (mb.wk.is_q8() || mb.wv.is_q8() || mb.idx_wk.is_q8()) {
        launch_quant_dense_act(d_x_, d_dense_xq_, c_.dim, stream_, T);
    }
    launch_bf16_matvec_T(mb.wk,     d_x_, d_attn_k_,    T, stream_, d_dense_xq_, true);
    launch_bf16_matvec_T(mb.wv,     d_x_, d_attn_v_,    T, stream_, d_dense_xq_, true);
    launch_bf16_matvec_T(mb.idx_wk, d_x_, d_idx_k_raw_, T, stream_, d_dense_xq_, true);
    launch_layernorm(d_idx_k_raw_, mb.idx_k_norm_w, mb.idx_k_norm_b, d_idx_k_,
                     c_.dsa_head_dim, c_.dsa_norm_eps, stream_, T);

    const int attn_slot = mtp_kv_idx_;
    __half* ic = d_idxk_cache_ + (size_t)attn_slot * opts_.max_ctx * c_.dsa_head_dim;
    if (opts_.kv_q8) {
        const size_t nb_hd = (size_t)(c_.head_dim / 32);
        int8_t* kq = d_k_cache_q8_ + (size_t)attn_slot * opts_.max_ctx * c_.head_dim;
        __half* ks = d_k_sc_q8_    + (size_t)attn_slot * opts_.max_ctx * nb_hd;
        int8_t* vq = d_v_cache_q8_ + (size_t)attn_slot * opts_.max_ctx * c_.head_dim;
        __half* vs = d_v_sc_q8_    + (size_t)attn_slot * opts_.max_ctx * nb_hd;
        launch_kv_store_q8(d_attn_k_, d_attn_v_, d_idx_k_, kq, ks, vq, vs, ic,
                           d_mtp_pos_, c_.head_dim, c_.dsa_head_dim, stream_, T);
    } else {
        __half* kc = d_k_cache_    + (size_t)attn_slot * opts_.max_ctx * c_.head_dim;
        __half* vc = d_v_cache_    + (size_t)attn_slot * opts_.max_ctx * c_.head_dim;
        launch_kv_store_f16(d_attn_k_, d_attn_v_, d_idx_k_, kc, vc, ic,
                            d_mtp_pos_, c_.head_dim, c_.dsa_head_dim, stream_, T);
    }
}

int32_t Engine::step(int32_t token_id, bool compute_logits) {
    if (pos_ >= opts_.max_ctx) {
        throw std::runtime_error(strfmt("context length exceeded max_ctx=%d", opts_.max_ctx));
    }
    CUDA_CHECK(cudaSetDevice(0));

    // Stage embedding, pos, and token ID into ring-buffered pinned host memory and DMA async to GPU0
    const int ring = pos_ & 31; // slots 0..31 for single-token step
    CUDA_CHECK(cudaEventSynchronize(step_ev_[ring]));
    uint16_t* emb_dst = h_emb_stage_ + (size_t)ring * c_.dim;
    int32_t*  pos_dst = h_pos_stage_ + ring;
    int32_t*  tok_dst = h_tok_stage_ + ring;
    const uint16_t* row_ptr = weights_.tok_embeddings() + (size_t)token_id * c_.dim;
    std::memcpy(emb_dst, row_ptr, c_.dim * sizeof(uint16_t));
    *pos_dst = pos_;
    *tok_dst = token_id;
    CUDA_CHECK(cudaMemcpyAsync(d_emb_bf16_, emb_dst, c_.dim * sizeof(uint16_t),
                               cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_pos_, pos_dst, sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_seq_toks_ + pos_, tok_dst, sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaEventRecord(step_ev_[ring], stream_));

    const bool sparse_mode = (pos_ + 1 > c_.dsa_topk);
    const bool sampled     = compute_logits && use_sampler();
    const bool can_graph   = opts_.use_graph && !block_hook_;

    if (can_graph) {
        int lmode = !compute_logits ? 0 : (sampled ? 2 : 1);
        cudaGraphExec_t& gexec = trunk_graphs_[0][sparse_mode ? 1 : 0][lmode];
        if (!gexec) {
            capture_graph(gexec, [&]() { enqueue_trunk_step(1, sparse_mode, compute_logits, sampled); });
        }
        CUDA_CHECK(cudaGraphLaunch(gexec, stream_));
    } else {
        enqueue_trunk_step(1, sparse_mode, compute_logits, sampled);
    }

    ++pos_;
    slot_pos_[0] = pos_;
    if (!compute_logits) {
        return -1;
    }
    CUDA_CHECK(cudaMemcpyAsync(h_pick_stage_, d_pick_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    return h_pick_stage_[0];
}

void Engine::step_batch(const int* slots, const int32_t* tokens, int B, int32_t* out_picks) {
    if (B <= 0 || B > n_slots_ || B > kMaxBatchT) {
        throw std::runtime_error(strfmt("step_batch invalid B=%d (n_slots=%d)", B, n_slots_));
    }

    // Validate all batch inputs BEFORE mutating any slot or MTP state!
    uint32_t seen_mask = 0u;
    for (int b = 0; b < B; ++b) {
        const int sl = slots[b];
        if (sl < 0 || sl >= n_slots_) throw std::runtime_error("step_batch invalid slot index");
        if (seen_mask & (1u << sl)) throw std::runtime_error(strfmt("step_batch duplicate slot %d", sl));
        seen_mask |= (1u << sl);
        if (slot_pos_[sl] >= opts_.max_ctx) {
            throw std::runtime_error(strfmt("slot %d exceeded max_ctx=%d", sl, opts_.max_ctx));
        }
    }

    // Keep MTP KV caught up for mtp_owner_slot_ BEFORE overwriting d_slot_h_final_[mtp_owner_slot_]
    // (async on stream_, zero host sync barrier!)
    for (int b = 0; b < B; ++b) {
        const int sl = slots[b];
        if (slot_mtp_valid(sl)) {
            CUDA_CHECK(cudaSetDevice(0));
            uint16_t* emb_m = h_emb_stage_ + 52ULL * c_.dim;
            const uint16_t* rptr = weights_.tok_embeddings() + (size_t)tokens[b] * c_.dim;
            std::memcpy(emb_m, rptr, c_.dim * sizeof(uint16_t));
            h_pos_stage_[52] = mtp_pos_;
            CUDA_CHECK(cudaMemcpyAsync(d_emb_bf16_, emb_m, c_.dim * sizeof(uint16_t), cudaMemcpyHostToDevice, stream_));
            CUDA_CHECK(cudaMemcpyAsync(d_mtp_hin_, d_slot_h_final_ + (size_t)sl * c_.dim, c_.dim * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
            CUDA_CHECK(cudaMemcpyAsync(d_mtp_pos_, &h_pos_stage_[52], sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
            if (opts_.use_graph) {
                cudaGraphExec_t& gexec = mtp_kv_graphs_[0];
                if (!gexec) {
                    capture_graph(gexec, [&]() { enqueue_mtp_kv_only(1); });
                }
                CUDA_CHECK(cudaGraphLaunch(gexec, stream_));
            } else {
                enqueue_mtp_kv_only(1);
            }
            ++mtp_pos_;
        }
    }

    // Fast CUDA-Graph path when only slot 0 is decoding
    if (B == 1 && slots[0] == 0) {
        out_picks[0] = step(tokens[0], true);
        return;
    }

    CUDA_CHECK(cudaSetDevice(0));

    // Stage embeddings [32..39], slot IDs [32..39], positions [40..47], token IDs [32..39]
    uint16_t* emb_dst = h_emb_stage_ + 32ULL * c_.dim;
    int32_t*  sl_dst  = h_pos_stage_ + 32;
    int32_t*  pos_dst = h_pos_stage_ + 40;
    int32_t*  tok_dst = h_tok_stage_ + 32;

    bool any_sparse = false;
    int  max_n_keys = 1;
    for (int b = 0; b < B; ++b) {
        const int sl = slots[b];
        const int p  = slot_pos_[sl];
        const uint16_t* row_ptr = weights_.tok_embeddings() + (size_t)tokens[b] * c_.dim;
        std::memcpy(emb_dst + (size_t)b * c_.dim, row_ptr, c_.dim * sizeof(uint16_t));
        sl_dst[b]  = sl;
        pos_dst[b] = p;
        tok_dst[b] = tokens[b];
        if (p + 1 > c_.dsa_topk) any_sparse = true;
        if (p + 1 > max_n_keys)  max_n_keys = p + 1;
    }

    CUDA_CHECK(cudaMemcpyAsync(d_emb_bf16_, emb_dst, (size_t)B * c_.dim * sizeof(uint16_t),
                               cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_batch_slots_, sl_dst, (size_t)B * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_batch_pos_, pos_dst, (size_t)B * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream_));
    for (int b = 0; b < B; ++b) {
        const int sl = slots[b];
        const int p  = slot_pos_[sl];
        CUDA_CHECK(cudaMemcpyAsync(d_seq_toks_ + (size_t)sl * opts_.max_ctx + p,
                                   &tok_dst[b], sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    }

    if (opts_.use_graph) {
        int bucket = 0;
        int cap_keys = max_n_keys;
        if (any_sparse) {
            const int bcaps[4] = {
                std::min(opts_.max_ctx, 8192),
                std::min(opts_.max_ctx, 32768),
                std::min(opts_.max_ctx, 131072),
                opts_.max_ctx
            };
            bucket = 4;
            cap_keys = opts_.max_ctx;
            for (int k = 0; k < 4; ++k) {
                if (max_n_keys <= bcaps[k]) {
                    bucket = k + 1;
                    cap_keys = bcaps[k];
                    break;
                }
            }
        }
        cudaGraphExec_t& gexec = batch_graphs_[B - 1][bucket];
        if (!gexec) {
            capture_graph(gexec, [&]() { enqueue_trunk_batch(B, any_sparse, cap_keys); });
        }
        CUDA_CHECK(cudaGraphLaunch(gexec, stream_));
    } else {
        enqueue_trunk_batch(B, any_sparse, max_n_keys);
    }

    // Commit per-slot last hidden state and sample each slot with its own SampleParams & seq history
    for (int b = 0; b < B; ++b) {
        const int sl = slots[b];
        CUDA_CHECK(cudaMemcpyAsync(d_slot_h_final_ + (size_t)sl * c_.dim,
                                   d_h_final_T_ + (size_t)b * c_.dim,
                                   c_.dim * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
        const float* row_logits = d_logits_ + (size_t)b * c_.vocab_size;
        if (slot_sample_params_[sl].temperature > 0.0f) {
            sample_rows(row_logits, c_.vocab_size, 1,
                        d_slot_sample_params_ + sl,
                        d_batch_pos_ + b,
                        d_seq_toks_ + (size_t)sl * opts_.max_ctx,
                        d_pick_ + b, d_sample_scratch_, stream_);
        } else {
            launch_argmax(row_logits, d_pick_ + b, c_.vocab_size, stream_, 1);
        }
    }

    CUDA_CHECK(cudaMemcpyAsync(h_pick_stage_, d_pick_, (size_t)B * sizeof(int32_t),
                               cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    for (int b = 0; b < B; ++b) {
        const int sl = slots[b];
        ++slot_pos_[sl];
        if (sl == 0) pos_ = slot_pos_[0];
        out_picks[b] = h_pick_stage_[b];
    }
}

int32_t Engine::mtp_step(int32_t token_id, const float* d_h_in, bool use_draft_vocab) {
    if (!weights_.mtp.loaded) throw std::runtime_error("MTP weights not loaded");
    if (mtp_pos_ >= opts_.max_ctx) throw std::runtime_error("MTP context length exceeded");

    CUDA_CHECK(cudaSetDevice(0));
    const float* h_src = d_h_in ? d_h_in : d_h_final_;

    // Copy h_src -> fixed d_mtp_hin_ so MTP CUDA Graph works for any h_src (d_h_final_ or d_mtp_h_)!
    CUDA_CHECK(cudaMemcpyAsync(d_mtp_hin_, h_src, c_.dim * sizeof(float), cudaMemcpyDeviceToDevice, stream_));

    uint16_t* emb_dst = h_emb_stage_ + 48ULL * c_.dim;
    const uint16_t* row_ptr = weights_.tok_embeddings() + (size_t)token_id * c_.dim;
    std::memcpy(emb_dst, row_ptr, c_.dim * sizeof(uint16_t));
    h_pos_stage_[48] = mtp_pos_;
    h_pos_stage_[49] = mtp_pos_ + 1; // target token position for coupled sampler uniform
    h_tok_stage_[48] = token_id;

    CUDA_CHECK(cudaMemcpyAsync(d_emb_bf16_, emb_dst, c_.dim * sizeof(uint16_t),
                               cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_mtp_pos_, &h_pos_stage_[48], sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream_));
    if (use_sampler()) {
        CUDA_CHECK(cudaMemcpyAsync(d_pos_, &h_pos_stage_[49], sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream_));
        if (mtp_pos_ + 1 < opts_.max_ctx) {
            CUDA_CHECK(cudaMemcpyAsync(d_seq_toks_ + (mtp_pos_ + 1), &h_tok_stage_[48], sizeof(int32_t),
                                       cudaMemcpyHostToDevice, stream_));
        }
    }

    const bool sparse_mode = (mtp_pos_ + 1 > c_.dsa_topk);
    const bool dv_flag     = (use_draft_vocab && draft_vocab_ > 0 && draft_vocab_ < c_.vocab_size);
    const bool sampled     = use_sampler();

    if (opts_.use_graph) {
        cudaGraphExec_t& gexec = mtp_graphs_[sparse_mode ? 1 : 0][dv_flag ? 1 : 0][sampled ? 1 : 0];
        if (!gexec) {
            capture_graph(gexec, [&]() { enqueue_mtp_step(sparse_mode, dv_flag, sampled); });
        }
        CUDA_CHECK(cudaGraphLaunch(gexec, stream_));
    } else {
        enqueue_mtp_step(sparse_mode, dv_flag, sampled);
    }

    ++mtp_pos_;
    CUDA_CHECK(cudaMemcpyAsync(h_pick_stage_, d_pick_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    return h_pick_stage_[0];
}

void Engine::mtp_kv_catchup(const int32_t* token_ids, const float* d_h_seq, int count) {
    if (!weights_.mtp.loaded || count <= 0) return;
    if (count > kMaxVerifyT) {
        for (int off = 0; off < count; off += kMaxVerifyT) {
            int n = std::min(kMaxVerifyT, count - off);
            mtp_kv_catchup(token_ids + off, d_h_seq + (size_t)off * c_.dim, n);
        }
        return;
    }
    if (mtp_pos_ + count > opts_.max_ctx) {
        throw std::runtime_error("MTP KV catchup exceeded max_ctx");
    }

    CUDA_CHECK(cudaSetDevice(0));
    uint16_t* emb_dst = h_emb_stage_ + 52ULL * c_.dim;
    for (int i = 0; i < count; ++i) {
        const uint16_t* row_ptr = weights_.tok_embeddings() + (size_t)token_ids[i] * c_.dim;
        std::memcpy(emb_dst + (size_t)i * c_.dim, row_ptr, c_.dim * sizeof(uint16_t));
    }
    h_pos_stage_[52] = mtp_pos_;

    CUDA_CHECK(cudaMemcpyAsync(d_emb_bf16_, emb_dst, (size_t)count * c_.dim * sizeof(uint16_t),
                               cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_mtp_hin_, d_h_seq, (size_t)count * c_.dim * sizeof(float),
                               cudaMemcpyDeviceToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_mtp_pos_, &h_pos_stage_[52], sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream_));

    if (opts_.use_graph) {
        cudaGraphExec_t& gexec = mtp_kv_graphs_[count - 1];
        if (!gexec) {
            capture_graph(gexec, [&]() { enqueue_mtp_kv_only(count); });
        }
        CUDA_CHECK(cudaGraphLaunch(gexec, stream_));
    } else {
        enqueue_mtp_kv_only(count);
    }
    mtp_pos_ += count;
    // Sync staging slot reuse safety if called back-to-back during prefill
    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void Engine::mtp_kv_catchup_one(int32_t token_id, const float* d_h_in) {
    mtp_kv_catchup(&token_id, d_h_in ? d_h_in : d_h_final_, 1);
}

void Engine::spec_round(int32_t last_tok, int n_draft, std::vector<int32_t>& out_tokens, int& out_accepted) {
    out_tokens.clear();
    out_accepted = 0;

    if (!weights_.mtp.loaded || n_draft <= 0 || block_hook_) {
        out_tokens.push_back(step(last_tok, true));
        return;
    }

    int K = std::min(n_draft, kMaxVerifyT - 1);
    int room = opts_.max_ctx - pos_ - 1;
    if (room <= 0) {
        out_tokens.push_back(step(last_tok, true));
        return;
    }
    K = std::min(K, room);
    const int T = K + 1;
    const int P = pos_;

    // Ensure mtp_pos_ is aligned to P - 1 (last trunk token before last_tok)
    if (mtp_pos_ != P - 1) {
        mtp_pos_ = std::max(0, P - 1);
    }

    // 1. Draft K tokens autoregressively using MTP
    int32_t verify_toks[kMaxVerifyT];
    verify_toks[0] = last_tok;
    int32_t draft_in = last_tok;
    for (int k = 0; k < K; ++k) {
        int32_t dk = mtp_step(draft_in, (k == 0) ? d_h_final_ : d_mtp_h_, /*use_draft_vocab=*/true);
        verify_toks[k + 1] = dk;
        draft_in = dk;
    }

    // 2. Verify all T = K + 1 tokens in ONE batched trunk pass!
    CUDA_CHECK(cudaSetDevice(0));
    uint16_t* emb_dst = h_emb_stage_ + 56ULL * c_.dim;
    for (int t = 0; t < T; ++t) {
        const uint16_t* row_ptr = weights_.tok_embeddings() + (size_t)verify_toks[t] * c_.dim;
        std::memcpy(emb_dst + (size_t)t * c_.dim, row_ptr, c_.dim * sizeof(uint16_t));
        h_tok_stage_[56 + t] = verify_toks[t];
    }
    h_pos_stage_[56] = P;

    CUDA_CHECK(cudaMemcpyAsync(d_emb_bf16_, emb_dst, (size_t)T * c_.dim * sizeof(uint16_t),
                               cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_pos_, &h_pos_stage_[56], sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_seq_toks_ + P, &h_tok_stage_[56], (size_t)T * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream_));

    const bool sparse_mode = (P + T > c_.dsa_topk);
    const bool sampled     = use_sampler();

    if (opts_.use_graph) {
        int lmode = sampled ? 2 : 1;
        cudaGraphExec_t& gexec = trunk_graphs_[T - 1][sparse_mode ? 1 : 0][lmode];
        if (!gexec) {
            capture_graph(gexec, [&]() { enqueue_trunk_step(T, sparse_mode, true, sampled); });
        }
        CUDA_CHECK(cudaGraphLaunch(gexec, stream_));
    } else {
        enqueue_trunk_step(T, sparse_mode, true, sampled);
    }

    CUDA_CHECK(cudaMemcpyAsync(h_pick_stage_, d_pick_, (size_t)T * sizeof(int32_t),
                               cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    // 3. Compare verified picks h_pick_stage_[0..K] against drafts verify_toks[1..K]
    int n_acc = 0;
    while (n_acc < K && h_pick_stage_[n_acc] == verify_toks[n_acc + 1]) {
        ++n_acc;
    }
    for (int i = 0; i < n_acc; ++i) out_tokens.push_back(verify_toks[i + 1]);
    out_tokens.push_back(h_pick_stage_[n_acc]);
    out_accepted = n_acc;

    // 4. Commit trunk state at position P + n_acc + 1
    if (n_acc < T - 1) {
        rollback_gdp(n_acc);
    }
    CUDA_CHECK(cudaMemcpyAsync(d_h_final_, d_h_final_T_ + (size_t)n_acc * c_.dim,
                               c_.dim * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
    pos_ = P + n_acc + 1;
    slot_pos_[0] = pos_;

    // 5. Refresh MTP KV for accepted slots P .. P + n_acc - 1 (slot P - 1 was already exact from draft k=0!)
    mtp_pos_ = P;
    if (n_acc > 0) {
        mtp_kv_catchup(&verify_toks[1], d_h_final_T_, n_acc);
    }
}

void Engine::copy_logits(std::vector<float>& out) {
    out.resize((size_t)c_.vocab_size);
    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaMemcpyAsync(out.data(), d_logits_, c_.vocab_size * sizeof(float),
                               cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void Engine::copy_residual_streams(std::vector<float>& out) {
    out.resize((size_t)3 * c_.dim);
    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaMemcpyAsync(out.data(), d_R_, 3 * c_.dim * sizeof(float),
                               cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void Engine::reset_hit_stats() {
    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaMemsetAsync(d_hit_stats_, 0, 3 * sizeof(uint64_t), stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void Engine::get_hit_stats(uint64_t& gpu0_hits, uint64_t& gpu1_hits, uint64_t& cpu_hits) {
    uint64_t tmp[3] = {0, 0, 0};
    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaMemcpyAsync(tmp, d_hit_stats_, 3 * sizeof(uint64_t), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    gpu0_hits = tmp[0];
    gpu1_hits = tmp[1];
    cpu_hits  = tmp[2];
}

int Engine::rebalance_expert_cache(int max_swaps_per_layer, float min_gain) {
    if (!has_cpu_ || !weights_.h_pool_cpu || weights_.total_moe_layers <= 0) return 0;

    const int n_ml = weights_.total_moe_layers;
    const int NE   = c_.n_experts;
    const size_t total_exp = (size_t)n_ml * NE;
    const size_t exp_bytes = c_.expert_total_bytes();

    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaStreamSynchronize(stream_)); // ensure GPU0 + GPU1 + CPU are idle between tokens

    std::vector<uint32_t> delta(total_exp);
    CUDA_CHECK(cudaMemcpy(delta.data(), d_exp_hits_, total_exp * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemset(d_exp_hits_, 0, total_exp * sizeof(uint32_t)));

    for (size_t i = 0; i < total_exp; ++i) {
        h_exp_score_[i] = 0.85f * h_exp_score_[i] + (float)delta[i];
    }

    int total_swaps = 0;
    std::vector<int> vram_ids, cpu_ids;
    vram_ids.reserve(NE);
    cpu_ids.reserve(NE);

    for (int ml = 0; ml < n_ml; ++ml) {
        vram_ids.clear();
        cpu_ids.clear();
        const int base = ml * NE;
        for (int e = 0; e < NE; ++e) {
            if (weights_.h_expert_loc[(size_t)(base + e)].dev == kDevCpu) cpu_ids.push_back(e);
            else                                                          vram_ids.push_back(e);
        }
        if (vram_ids.empty() || cpu_ids.empty()) continue;

        std::sort(cpu_ids.begin(), cpu_ids.end(), [&](int a, int b) {
            return h_exp_score_[base + a] > h_exp_score_[base + b];
        });
        std::sort(vram_ids.begin(), vram_ids.end(), [&](int a, int b) {
            return h_exp_score_[base + a] < h_exp_score_[base + b];
        });

        int swaps = 0;
        const int limit = std::min({max_swaps_per_layer, (int)cpu_ids.size(), (int)vram_ids.size()});
        for (int k = 0; k < limit; ++k) {
            int hot_e  = cpu_ids[k];
            int cold_e = vram_ids[k];
            if (h_exp_score_[base + hot_e] <= h_exp_score_[base + cold_e] + min_gain) break;

            int hot_g  = base + hot_e;
            int cold_g = base + cold_e;
            ExpertLoc vloc = weights_.h_expert_loc[(size_t)cold_g];
            ExpertLoc cloc = weights_.h_expert_loc[(size_t)hot_g];
            uint8_t* cpu_ptr = weights_.h_pool_cpu + (size_t)cloc.slot * exp_bytes;

            // In-place swap between GPU0/GPU1 slot (vloc) and compact CPU slot (cloc):
            // 1. Copy cold GPU expert -> h_dma_stage_ (D2H)
            // 2. Copy hot CPU expert -> GPU slot (H2D, zero-copy when cpu_pool_pinned)
            // 3. Copy h_dma_stage_ -> compact CPU slot
            if (vloc.dev == kDevGpu0) {
                CUDA_CHECK(cudaSetDevice(0));
                CUDA_CHECK(cudaMemcpyAsync(h_dma_stage_, weights_.d_pool_gpu0 + (size_t)vloc.slot * exp_bytes,
                                           exp_bytes, cudaMemcpyDeviceToHost, stream_));
                CUDA_CHECK(cudaMemcpyAsync(weights_.d_pool_gpu0 + (size_t)vloc.slot * exp_bytes,
                                           cpu_ptr, exp_bytes, cudaMemcpyHostToDevice, stream_));
                CUDA_CHECK(cudaStreamSynchronize(stream_));
                std::memcpy(cpu_ptr, h_dma_stage_, exp_bytes);
            } else if (vloc.dev == kDevGpu1) {
                CUDA_CHECK(cudaSetDevice(1));
                CUDA_CHECK(cudaMemcpyAsync(h_dma_stage_, weights_.d_pool_gpu1 + (size_t)vloc.slot * exp_bytes,
                                           exp_bytes, cudaMemcpyDeviceToHost, gpu1_copy_stream_));
                CUDA_CHECK(cudaMemcpyAsync(weights_.d_pool_gpu1 + (size_t)vloc.slot * exp_bytes,
                                           cpu_ptr, exp_bytes, cudaMemcpyHostToDevice, gpu1_copy_stream_));
                CUDA_CHECK(cudaStreamSynchronize(gpu1_copy_stream_));
                std::memcpy(cpu_ptr, h_dma_stage_, exp_bytes);
            }
            weights_.h_expert_loc[(size_t)cold_g] = cloc;
            weights_.h_expert_loc[(size_t)hot_g]  = vloc;
            ++swaps;
            ++total_swaps;
        }
    }

    if (total_swaps > 0) {
        CUDA_CHECK(cudaSetDevice(0));
        CUDA_CHECK(cudaMemcpyAsync(weights_.d_expert_loc, weights_.h_expert_loc.data(),
                                   total_exp * sizeof(ExpertLoc), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
    }
    return total_swaps;
}

void Engine::profile_step(int32_t token_id) {
    if (pos_ >= opts_.max_ctx) {
        throw std::runtime_error(strfmt("profile_step exceeded max_ctx=%d", opts_.max_ctx));
    }
    CUDA_CHECK(cudaSetDevice(0));
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    auto timed = [&](auto&& fn) -> double {
        CUDA_CHECK(cudaEventRecord(e0, stream_));
        fn();
        CUDA_CHECK(cudaEventRecord(e1, stream_));
        CUDA_CHECK(cudaEventSynchronize(e1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        return (double)ms;
    };

    const uint16_t* row_ptr = weights_.tok_embeddings() + (size_t)token_id * c_.dim;
    std::memcpy(h_emb_stage_, row_ptr, c_.dim * sizeof(uint16_t));
    *h_pos_stage_ = pos_;
    CUDA_CHECK(cudaMemcpyAsync(d_emb_bf16_, h_emb_stage_, c_.dim * sizeof(uint16_t), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_pos_, h_pos_stage_, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    launch_wr_init(d_emb_bf16_, d_R_, c_.dim, stream_, 1);

    double t_route = 0, t_gdp = 0, t_sdsa = 0, t_ffn = 0, t_shared = 0, t_gpu0_moe = 0, t_join = 0, t_up = 0, t_head = 0;
    const bool sparse_mode = (pos_ + 1 > c_.dsa_topk);
    const size_t exp_stride = c_.expert_total_bytes();

    for (size_t bi = 0; bi < c_.blocks.size(); ++bi) {
        const auto& bd = c_.blocks[bi];
        const auto& bw = weights_.blocks[bi];
        if (bd.ffn == 'E') {
            t_route += timed([&]() {
                launch_wr_read_rmsnorm(d_R_, bw.moe_sc_read, bw.moe_sc_norm, d_rx_, c_.dim, c_.norm_eps, stream_, 1);
                launch_bf16_matvec(bw.gate, d_rx_, d_router_log_, stream_, d_dense_xq_);
                launch_bf16_matvec(bw.latent_down, d_rx_, d_latent_, stream_, d_dense_xq_);
                launch_moe_route_and_dispatch(
                    d_router_log_, bw.router_biases, d_latent_,
                    weights_.d_expert_loc + (size_t)bd.moe_idx * c_.n_experts,
                    d_exp_hits_ + (size_t)bd.moe_idx * c_.n_experts, d_hit_stats_,
                    d_gpu0_route_, h_slot_, d_seq_,
                    c_.n_experts, c_.top_k, c_.expert_latent, c_.expert_hidden,
                    c_.routed_scale, c_.sqrelu_clamp, c_.bias_on_logits, opts_.exact_mxfp4,
                    has_gpu1_, has_cpu_, stream_, 1);
            });
        }
        if (bd.mixer == 'M') {
            t_gdp += timed([&]() {
                launch_wr_read_rmsnorm(d_R_, bw.attn_read, bw.attn_norm, d_x_, c_.dim, c_.norm_eps, stream_, 1);
                run_gdp_block(bw, bd.gdp_idx, d_x_, d_u_, 1);
                launch_wr_write(d_R_, d_u_, bw.attn_write, bw.attn_retain, c_.dim, c_.wr_max_forget, stream_, 1);
            });
        } else if (bd.mixer == '*') {
            t_sdsa += timed([&]() {
                launch_wr_read_rmsnorm(d_R_, bw.attn_read, bw.attn_norm, d_x_, c_.dim, c_.norm_eps, stream_, 1);
                run_sdsa_block(bw, bd.attn_idx, d_pos_, sparse_mode, d_x_, d_u_, 1);
                launch_wr_write(d_R_, d_u_, bw.attn_write, bw.attn_retain, c_.dim, c_.wr_max_forget, stream_, 1);
            });
        }
        if (bd.ffn == '-') {
            t_ffn += timed([&]() {
                launch_wr_read_rmsnorm(d_R_, bw.ffn_read, bw.ffn_norm, d_sx_, c_.dim, c_.norm_eps, stream_, 1);
                launch_bf16_matvec(bw.ffn_w1, d_sx_, d_ffn_h_, stream_, d_dense_xq_);
                launch_clamped_sqrelu(d_ffn_h_, c_.hidden_dim, c_.sqrelu_clamp, stream_);
                launch_bf16_matvec(bw.ffn_w2, d_ffn_h_, d_fu_, stream_, d_dense_xq_);
                launch_wr_write(d_R_, d_fu_, bw.ffn_write, bw.ffn_retain, c_.dim, c_.wr_max_forget, stream_, 1);
            });
        } else if (bd.ffn == 'E') {
            t_shared += timed([&]() {
                launch_wr_read_rmsnorm(d_R_, bw.ffn_read, bw.ffn_norm, d_sx_, c_.dim, c_.norm_eps, stream_, 1);
                launch_bf16_matvec(bw.shared_w1, d_sx_, d_ffn_h_, stream_, d_dense_xq_);
                launch_clamped_sqrelu(d_ffn_h_, c_.expert_hidden, c_.sqrelu_clamp, stream_);
                launch_bf16_matvec(bw.shared_w2, d_ffn_h_, d_shared_out_, stream_, d_dense_xq_);
            });
            t_gpu0_moe += timed([&]() {
                launch_moe_gpu0_mxfp4(
                    weights_.d_pool_gpu0, exp_stride, d_gpu0_route_, d_latent_,
                    d_gpu0_xq_, d_gpu0_mid_, d_gpu0_mq_, d_gpu0_y_,
                    c_.expert_latent, c_.expert_hidden, c_.sqrelu_clamp, opts_.exact_mxfp4, stream_, 1);
            });
            t_join += timed([&]() {
                launch_moe_join_and_norm(
                    d_gpu0_y_, h_slot_, d_seq_, has_gpu1_, has_cpu_,
                    bw.routed_norm, d_routed_n_, c_.expert_latent, c_.norm_eps, stream_, 1);
            });
            t_up += timed([&]() {
                launch_bf16_matvec(bw.latent_up, d_routed_n_, d_routed_out_, stream_, d_dense_xq_);
                launch_vec_add(d_routed_out_, d_shared_out_, d_fu_, c_.dim, stream_);
                launch_wr_write(d_R_, d_fu_, bw.ffn_write, bw.ffn_retain, c_.dim, c_.wr_max_forget, stream_, 1);
            });
        }
    }
    t_head += timed([&]() {
        launch_wr_read_rmsnorm(d_R_, weights_.wr_readout, weights_.norm_w, d_h_final_, c_.dim, c_.norm_eps, stream_, 1);
        launch_bf16_matvec(weights_.output_head, d_h_final_, d_logits_, stream_, d_dense_xq_);
        launch_argmax(d_logits_, d_pick_, c_.vocab_size, stream_, 1);
    });
    ++pos_;
    slot_pos_[0] = pos_;
    double tot = t_route + t_gdp + t_sdsa + t_ffn + t_shared + t_gpu0_moe + t_join + t_up + t_head;
    std::printf("[profile 1-tok] total=%.2fms | route=%.2f gdp=%.2f sdsa=%.2f ffn=%.2f shared=%.2f gpu0_moe=%.2f join_wait=%.2f up=%.2f head=%.2f\n",
                tot, t_route, t_gdp, t_sdsa, t_ffn, t_shared, t_gpu0_moe, t_join, t_up, t_head);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
}

void Engine::diag_mtp(const std::vector<int32_t>& prompt_ids, int n_gen) {
    if (!has_mtp()) { std::printf("[diag] no MTP loaded\n"); return; }

    // 1. Generate ground-truth greedy sequence with plain step() and save d_h_final_ after each token
    reset();
    SampleParams gsp; gsp.temperature = 0.0f;
    set_sample_params(gsp);
    for (size_t i = 0; i < prompt_ids.size(); ++i) {
        if (i > 0) mtp_kv_catchup_one(prompt_ids[i]);
        (void)step(prompt_ids[i], i + 1 == prompt_ids.size());
    }
    rebalance_expert_cache(32, 0.5f);

    // Measure K=1, K=2, K=3 with draft_vocab=0 and draft_vocab=65536
    auto run_cfg = [&](const char* label, int K, int dv) {
        set_draft_vocab(dv);
        reset();
        int32_t t0 = 0;
        for (size_t i = 0; i < prompt_ids.size(); ++i) {
            if (i > 0) mtp_kv_catchup_one(prompt_ids[i]);
            t0 = step(prompt_ids[i], i + 1 == prompt_ids.size());
        }
        reset_hit_stats();
        auto t_start = std::chrono::steady_clock::now();
        int gen = 1, rounds = 0, tot_acc = 0;
        int hist[4] = {0, 0, 0, 0};
        std::vector<int32_t> em;
        int32_t cur = t0;
        if (K == 0) {
            while (gen < n_gen) {
                cur = step(cur, true);
                ++gen;
                ++rounds;
            }
        } else {
            while (gen < n_gen) {
                int acc = 0;
                spec_round(cur, K, em, acc);
                ++rounds;
                tot_acc += acc;
                if (acc >= 0 && acc < 4) ++hist[acc];
                for (int32_t tk : em) {
                    if (gen < n_gen) { ++gen; cur = tk; }
                }
            }
        }
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        uint64_t h0, h1, h2; get_hit_stats(h0, h1, h2);
        double htot = (double)(h0 + h1 + h2);
        double avg_a = rounds ? (double)tot_acc / rounds : 0.0;
        std::printf("[diag %-18s] %d toks in %.3fs = %6.2f tok/s | rnds=%3d ms/rnd=%5.1f avg_acc=%.2f/%d hist=[%d,%d,%d,%d] | GPU0=%.1f%% GPU1=%.1f%% CPU=%.1f%%\n",
                    label, gen, sec, gen / sec, rounds, 1000.0 * sec / std::max(1, rounds),
                    avg_a, K, hist[0], hist[1], hist[2], hist[3],
                    htot ? 100.0 * h0 / htot : 0.0, htot ? 100.0 * h1 / htot : 0.0, htot ? 100.0 * h2 / htot : 0.0);
    };

    run_cfg("K=0 (plain)",      0, 0);
    run_cfg("K=1 dv=0",         1, 0);
    run_cfg("K=1 dv=98304",     1, 98304);
    run_cfg("K=1 dv=65536",     1, 65536);
    run_cfg("K=2 dv=98304",     2, 98304);
    run_cfg("K=3 dv=98304",     3, 98304);

    // Time a single mtp_step (dv=0 vs dv=65536) and verify_T (T=1,2,3,4) in isolation!
    auto time_mtp = [&](int dv) {
        set_draft_vocab(dv);
        mtp_step(10, d_h_final_, dv > 0); // warmup graph
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 20; ++i) mtp_step(10 + i, d_h_final_, dv > 0);
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 20.0;
        std::printf("[diag mtp_step dv=%5d] %.2f ms/draft\n", dv, ms);
    };
    time_mtp(0);
    time_mtp(65536);
    time_mtp(32768);
}

// ============================================================================
// Batched Prefill (cuBLAS Tensor Cores + 3-Way Parallel Grouped MXFP4 MoE)
// ============================================================================
struct PrefillArena {
    std::vector<void*> dev_ptrs;
    std::vector<void*> host_ptrs;
    template <typename T> T* dalloc(size_t n) {
        T* p = nullptr;
        CUDA_CHECK(cudaMalloc(&p, std::max<size_t>(1, n) * sizeof(T)));
        dev_ptrs.push_back(p);
        return p;
    }
    template <typename T> T* halloc(size_t n) {
        T* p = nullptr;
        CUDA_CHECK(cudaHostAlloc(&p, std::max<size_t>(1, n) * sizeof(T), cudaHostAllocDefault));
        host_ptrs.push_back(p);
        return p;
    }
    void release() {
        if (dev_ptrs.empty() && host_ptrs.empty()) return;
        cudaSetDevice(0);
        for (void* p : dev_ptrs) cudaFree(p);
        for (void* p : host_ptrs) cudaFreeHost(p);
        dev_ptrs.clear();
        host_ptrs.clear();
    }
    ~PrefillArena() {
        release();
    }
};

int32_t Engine::prefill(const int32_t* tokens, int n_tokens, bool keep_mtp_kv, bool compute_logits) {
    return prefill_slot(0, tokens, n_tokens, keep_mtp_kv, compute_logits);
}

int32_t Engine::prefill_slot(int slot, const int32_t* tokens, int n_tokens, bool keep_mtp_kv, bool compute_logits) {
    if (n_tokens <= 0) return -1;
    std::vector<uint16_t> emb((size_t)n_tokens * c_.dim);
    const uint16_t* table = weights_.tok_embeddings();
    for (int i = 0; i < n_tokens; ++i) {
        std::memcpy(emb.data() + (size_t)i * c_.dim, table + (size_t)tokens[i] * c_.dim, c_.dim * sizeof(uint16_t));
    }
    return prefill_embeds_slot(slot, emb.data(), tokens, n_tokens, keep_mtp_kv, compute_logits);
}

int32_t Engine::prefill_embeds(const uint16_t* h_emb_bf16, const int32_t* tokens_or_null, int n_tokens,
                               bool keep_mtp_kv, bool compute_logits)
{
    return prefill_embeds_slot(0, h_emb_bf16, tokens_or_null, n_tokens, keep_mtp_kv, compute_logits);
}

int32_t Engine::prefill_embeds_slot(int slot, const uint16_t* h_emb_bf16, const int32_t* tokens_or_null, int n_tokens,
                                    bool keep_mtp_kv, bool compute_logits)
{
    if (slot < 0 || slot >= n_slots_) throw std::runtime_error("prefill_embeds_slot invalid slot index");
    if (n_tokens <= 0) return -1;
    if (slot_pos_[slot] + n_tokens > opts_.max_ctx) {
        throw std::runtime_error(strfmt("prefill slot %d exceeded max_ctx=%d (pos=%d + n=%d)",
                                        slot, opts_.max_ctx, slot_pos_[slot], n_tokens));
    }
    const int kv_slot_base = slot * c_.n_attn;
    float* slot_h_final    = d_slot_h_final_ + (size_t)slot * c_.dim;
    int32_t* slot_seq_toks = d_seq_toks_ + (size_t)slot * opts_.max_ctx;
    if (keep_mtp_kv && has_mtp()) {
        if (slot_pos_[slot] == 0 && (mtp_owner_slot_ == -1 || mtp_owner_slot_ == slot || slot == 0)) {
            mtp_owner_slot_ = slot;
            mtp_pos_ = 0;
        }
    }
    const bool do_mtp_kv = keep_mtp_kv && has_mtp() && (mtp_owner_slot_ == slot);

    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    // Pause async decode workers during batched prefill, auto-resuming via RAII guard
    struct WorkerGuard {
        Engine* e;
        bool restored = false;
        WorkerGuard(Engine* eng) : e(eng) {
            if (e->has_cpu_)  e->cpu_worker_.set_watching(false);
            if (e->has_gpu1_) e->gpu1_worker_.stop_persistent();
        }
        void restore() {
            if (restored) return;
            restored = true;
            // Always restore CPU watching independently so a GPU1 failure never leaves CPU hung
            if (e->has_cpu_) e->cpu_worker_.set_watching(true);
            if (e->has_gpu1_) e->gpu1_worker_.start_persistent();
        }
        ~WorkerGuard() {
            if (!restored) {
                if (e->has_cpu_) { try { e->cpu_worker_.set_watching(true); } catch (...) {} }
                if (e->has_gpu1_) { try { e->gpu1_worker_.start_persistent(); } catch (...) {} }
                restored = true;
            }
        }
    } guard(this);

    const int kAttnSub = 128;
    const int max_ff = std::max(c_.hidden_dim, c_.expert_hidden);
    const int max_in = std::max({c_.dim * 2, c_.hidden_dim, c_.expert_hidden, c_.n_heads * c_.head_dim});
    const size_t max_w_elems = std::max({
        (size_t)c_.hidden_dim * c_.dim,
        (size_t)c_.expert_hidden * c_.dim,
        (size_t)c_.dim * c_.dim * 2,
        (size_t)c_.n_heads * c_.head_dim * c_.dim,
        (size_t)c_.gdp_num_hh * c_.gdp_qk_total() * c_.dim,
        (size_t)c_.gdp_num_hh * c_.gdp_v_total() * c_.dim,
        (size_t)kMoeStreams * 2 * c_.expert_hidden * c_.expert_latent
    });
    size_t free0_pf = 0, tot0_pf = 0;
    CUDA_CHECK(cudaMemGetInfo(&free0_pf, &tot0_pf));
    const bool tight_vram = (free0_pf < 1200ULL * 1024 * 1024);
    const size_t max_dsa_score_elems = tight_vram ? (10ULL * 1024 * 1024) : (20ULL * 1024 * 1024);
    const size_t max_dsa_dots_elems  = tight_vram ? (40ULL * 1024 * 1024) : (80ULL * 1024 * 1024);
    const size_t exp_stride = c_.expert_total_bytes();
    const bool use_tc_moe = !opts_.exact_mxfp4;

    const size_t q_ch_u = (size_t)c_.gdp_qk_total();
    const size_t k_ch_u = (size_t)c_.gdp_num_hh * q_ch_u;
    const size_t v_ch_u = (size_t)c_.gdp_num_hh * c_.gdp_v_total();

    // Dynamic kChunk up to 3072 sized cleanly from live free GPU0 VRAM (keeps >= 600 MiB free for display!)
    auto calc_union_bytes = [&](int ch) -> size_t {
        auto align256 = [](size_t b) { return (b + 255ULL) & ~255ULL; };
        size_t b_route = align256((size_t)ch * c_.n_experts * sizeof(float));
        size_t b_gdp = align256((size_t)ch * q_ch_u * sizeof(float))
                     + align256((size_t)ch * k_ch_u * sizeof(float))
                     + align256((size_t)ch * v_ch_u * sizeof(float))
                     + align256((size_t)ch * c_.gdp_v_heads * sizeof(float))
                     + align256((size_t)ch * c_.gdp_num_hh * c_.gdp_v_heads * sizeof(float))
                     + align256((size_t)ch * c_.gdp_v_total() * sizeof(float)) * 2;
        size_t b_sdsa = align256((size_t)ch * c_.n_heads * c_.head_dim * sizeof(float)) * 2
                      + align256((size_t)ch * c_.head_dim * sizeof(float)) * 2
                      + align256((size_t)ch * c_.dim * sizeof(float))
                      + align256((size_t)ch * c_.dsa_n_heads * c_.dsa_head_dim * sizeof(float))
                      + align256((size_t)ch * c_.dsa_head_dim * sizeof(float)) * 2
                      + align256((size_t)ch * c_.dsa_n_heads * sizeof(float))
                      + align256((size_t)kAttnSub * c_.dsa_n_heads * c_.dsa_head_dim * sizeof(__half))
                      + align256(max_dsa_dots_elems * sizeof(__half))
                      + align256(max_dsa_score_elems * sizeof(__half))
                      + align256((size_t)kAttnSub * 256 * sizeof(uint32_t))
                      + align256((size_t)kAttnSub * 4 * sizeof(uint32_t))
                      + align256((size_t)ch * c_.dsa_topk * sizeof(int32_t));
        size_t b_ffn = align256((size_t)ch * max_ff * sizeof(float));
        size_t b_mtp = align256((size_t)ch * c_.dim * sizeof(float)) * 3
                     + align256((size_t)ch * c_.head_dim * sizeof(float)) * 2
                     + align256((size_t)ch * c_.dsa_head_dim * sizeof(float)) * 2;
        return std::max({b_route, b_gdp, b_sdsa, b_ffn, b_mtp});
    };
    auto calc_total_vram = [&](int ch) -> size_t {
        size_t fixed = max_w_elems * sizeof(__nv_bfloat16) + 4 * exp_stride + 32ULL * 1024 * 1024;
        size_t per_tok = (size_t)c_.dim * (sizeof(uint16_t) + 6 * sizeof(float))
                       + (size_t)c_.expert_latent * (5 * sizeof(float))
                       + (size_t)max_in * sizeof(__nv_bfloat16)
                       + (size_t)c_.top_k * 16;
        if (!use_tc_moe) {
            per_tok += (size_t)c_.top_k * c_.expert_hidden * sizeof(float); // d_g0_mid (exact F32 path)
        }
        return fixed + (size_t)ch * per_tok + calc_union_bytes(ch);
    };

    int kChunk = std::min(n_tokens, 3072);
    {
        const size_t safety = (tot0_pf <= 13ULL * 1024 * 1024 * 1024)
            ? (450ULL * 1024 * 1024)
            : (600ULL * 1024 * 1024);
        const size_t budget = (free0_pf > safety) ? (free0_pf - safety) : (256ULL * 1024 * 1024);
        while (kChunk > 64 && calc_total_vram(kChunk) > budget) {
            kChunk = (kChunk > 256) ? (kChunk - 256) : std::max(64, kChunk / 2);
        }
        kChunk = std::min(n_tokens, std::max(1, kChunk));
    }
    const int max_pairs = kChunk * c_.top_k;

    // RAII temporary GPU0 + pinned host workspace (0 permanent VRAM overhead during decode!)
    PrefillArena pf;

    __nv_bfloat16* d_w_bf16 = pf.dalloc<__nv_bfloat16>(max_w_elems);
    __nv_bfloat16* d_x_bf16 = pf.dalloc<__nv_bfloat16>((size_t)kChunk * max_in);

    uint16_t* d_emb        = pf.dalloc<uint16_t>((size_t)kChunk * c_.dim);
    float*    d_R          = pf.dalloc<float>((size_t)kChunk * 3 * c_.dim);
    float*    d_x          = pf.dalloc<float>((size_t)kChunk * c_.dim);
    float*    d_rx         = d_x; // non-overlapping sequential scratch
    float*    d_sx         = d_x;
    float*    d_h_out      = d_x;
    float*    d_u          = pf.dalloc<float>((size_t)kChunk * c_.dim);
    float*    d_fu         = d_u;
    float*    d_routed_out = d_u;
    float*    d_shared_out = pf.dalloc<float>((size_t)kChunk * c_.dim);

    float*            d_latent     = pf.dalloc<float>((size_t)kChunk * c_.expert_latent);
    float*            d_y_gpu0     = pf.dalloc<float>((size_t)kChunk * c_.expert_latent);
    float*            d_y_gpu1     = pf.dalloc<float>((size_t)kChunk * c_.expert_latent);
    float*            d_y_cpu      = pf.dalloc<float>((size_t)kChunk * c_.expert_latent);
    float*            d_routed_n   = pf.dalloc<float>((size_t)kChunk * c_.expert_latent);
    int32_t*          d_topk_ids   = pf.dalloc<int32_t>((size_t)max_pairs);
    float*            d_topk_wts   = pf.dalloc<float>((size_t)max_pairs);
    PrefillExpertJob* d_g0_jobs    = pf.dalloc<PrefillExpertJob>((size_t)c_.n_experts);
    int32_t*          d_g0_toks    = pf.dalloc<int32_t>((size_t)max_pairs);
    float*            d_g0_wts     = pf.dalloc<float>((size_t)max_pairs);
    GpuQActBlock32*   d_g0_xq      = nullptr; // unused when use_tc_moe or exact_mxfp4
    float*            d_g0_mid     = use_tc_moe ? nullptr : pf.dalloc<float>((size_t)max_pairs * c_.expert_hidden);
    GpuQActBlock32*   d_g0_mq      = nullptr; // unused when use_tc_moe or exact_mxfp4

    // Aliased union scratch for mutually-exclusive phases: Route / GDP / SDSA / FFN / MTP
    uint8_t* d_union = pf.dalloc<uint8_t>(calc_union_bytes(kChunk));
    auto carve = [](uint8_t*& cur, size_t count_bytes) -> uint8_t* {
        uint8_t* p = cur;
        cur += (count_bytes + 255ULL) & ~255ULL;
        return p;
    };

    // Route view
    float* d_router_log = reinterpret_cast<float*>(d_union);

    // GDP view (conv1d_silu and gate_norm run in-place!)
    uint8_t* u_gdp = d_union;
    float* d_gdp_q    = reinterpret_cast<float*>(carve(u_gdp, (size_t)kChunk * q_ch_u * sizeof(float)));
    float* d_gdp_k    = reinterpret_cast<float*>(carve(u_gdp, (size_t)kChunk * k_ch_u * sizeof(float)));
    float* d_gdp_v    = reinterpret_cast<float*>(carve(u_gdp, (size_t)kChunk * v_ch_u * sizeof(float)));
    float* d_gdp_dec  = reinterpret_cast<float*>(carve(u_gdp, (size_t)kChunk * c_.gdp_v_heads * sizeof(float)));
    float* d_gdp_beta = reinterpret_cast<float*>(carve(u_gdp, (size_t)kChunk * c_.gdp_num_hh * c_.gdp_v_heads * sizeof(float)));
    float* d_gdp_gate = reinterpret_cast<float*>(carve(u_gdp, (size_t)kChunk * c_.gdp_v_total() * sizeof(float)));
    float* d_gdp_o    = reinterpret_cast<float*>(carve(u_gdp, (size_t)kChunk * c_.gdp_v_total() * sizeof(float)));
    float* d_gdp_q_raw = d_gdp_q;
    float* d_gdp_k_raw = d_gdp_k;
    float* d_gdp_v_raw = d_gdp_v;
    float* d_gdp_no    = d_gdp_o;

    // SDSA view
    uint8_t* u_sdsa = d_union;
    float*   d_attn_q     = reinterpret_cast<float*>(carve(u_sdsa, (size_t)kChunk * c_.n_heads * c_.head_dim * sizeof(float)));
    float*   d_attn_k     = reinterpret_cast<float*>(carve(u_sdsa, (size_t)kChunk * c_.head_dim * sizeof(float)));
    float*   d_attn_v     = reinterpret_cast<float*>(carve(u_sdsa, (size_t)kChunk * c_.head_dim * sizeof(float)));
    float*   d_attn_o     = reinterpret_cast<float*>(carve(u_sdsa, (size_t)kChunk * c_.n_heads * c_.head_dim * sizeof(float)));
    float*   d_idx_qin    = reinterpret_cast<float*>(carve(u_sdsa, (size_t)kChunk * c_.dim * sizeof(float)));
    float*   d_idx_q      = reinterpret_cast<float*>(carve(u_sdsa, (size_t)kChunk * c_.dsa_n_heads * c_.dsa_head_dim * sizeof(float)));
    float*   d_idx_k_raw  = reinterpret_cast<float*>(carve(u_sdsa, (size_t)kChunk * c_.dsa_head_dim * sizeof(float)));
    float*   d_idx_k      = reinterpret_cast<float*>(carve(u_sdsa, (size_t)kChunk * c_.dsa_head_dim * sizeof(float)));
    float*   d_idx_w      = reinterpret_cast<float*>(carve(u_sdsa, (size_t)kChunk * c_.dsa_n_heads * sizeof(float)));
    __half*   d_dsa_qi_f16 = reinterpret_cast<__half*>(carve(u_sdsa, (size_t)kAttnSub * c_.dsa_n_heads * c_.dsa_head_dim * sizeof(__half)));
    __half*   d_dsa_dots   = reinterpret_cast<__half*>(carve(u_sdsa, max_dsa_dots_elems * sizeof(__half)));
    __half*   d_dsa_scores = reinterpret_cast<__half*>(carve(u_sdsa, max_dsa_score_elems * sizeof(__half)));
    uint32_t* d_tk_hist    = reinterpret_cast<uint32_t*>(carve(u_sdsa, (size_t)kAttnSub * 256 * sizeof(uint32_t)));
    uint32_t* d_tk_meta    = reinterpret_cast<uint32_t*>(carve(u_sdsa, (size_t)kAttnSub * 4 * sizeof(uint32_t)));
    int32_t*  d_dsa_sel    = reinterpret_cast<int32_t*>(carve(u_sdsa, (size_t)kChunk * c_.dsa_topk * sizeof(int32_t)));

    // FFN view
    float* d_ffn_h = reinterpret_cast<float*>(d_union);

    // MTP KV catchup view (runs after all blocks finish; non-overlapping with d_x = d_h_out)
    uint8_t* u_mtp = d_union;
    float* d_mtp_hin_pf = reinterpret_cast<float*>(carve(u_mtp, (size_t)kChunk * c_.dim * sizeof(float)));
    float* d_mtp_fus_pf = reinterpret_cast<float*>(carve(u_mtp, (size_t)kChunk * 2 * c_.dim * sizeof(float)));
    float* d_mtp_ak     = reinterpret_cast<float*>(carve(u_mtp, (size_t)kChunk * c_.head_dim * sizeof(float)));
    float* d_mtp_av     = reinterpret_cast<float*>(carve(u_mtp, (size_t)kChunk * c_.head_dim * sizeof(float)));
    float* d_mtp_ikr    = reinterpret_cast<float*>(carve(u_mtp, (size_t)kChunk * c_.dsa_head_dim * sizeof(float)));
    float* d_mtp_ik     = reinterpret_cast<float*>(carve(u_mtp, (size_t)kChunk * c_.dsa_head_dim * sizeof(float)));

    // 4-slot PCIe 4.0 x16 DMA ring for streaming heavy-hit cold DDR5 experts -> RTX 4090 Tensor Cores!
    constexpr int kGpu0Ring = 4;
    uint8_t* d_exp_stage[kGpu0Ring] = {nullptr, nullptr, nullptr, nullptr};
    uint8_t* h_exp_stage[2] = {nullptr, nullptr};
    cudaStream_t copy_stream = nullptr;
    cudaEvent_t  ev_dma[kGpu0Ring]  = {nullptr, nullptr, nullptr, nullptr};
    cudaEvent_t  ev_comp[kGpu0Ring] = {nullptr, nullptr, nullptr, nullptr};
    const bool direct_dma0 = (use_tc_moe && has_cpu_ && weights_.cpu_pool_pinned);
    if (use_tc_moe && has_cpu_) {
        for (int i = 0; i < kGpu0Ring; ++i) {
            d_exp_stage[i] = pf.dalloc<uint8_t>(exp_stride);
            CUDA_CHECK(cudaEventCreateWithFlags(&ev_dma[i],  cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&ev_comp[i], cudaEventDisableTiming));
        }
        if (!direct_dma0) {
            h_exp_stage[0] = pf.halloc<uint8_t>(exp_stride);
            h_exp_stage[1] = pf.halloc<uint8_t>(exp_stride);
        }
        CUDA_CHECK(cudaStreamCreate(&copy_stream));
    }
    struct StreamCleanup {
        cudaStream_t& cs;
        cudaEvent_t (&ed)[kGpu0Ring];
        cudaEvent_t (&ec)[kGpu0Ring];
        ~StreamCleanup() {
            if (cs) { cudaStreamSynchronize(cs); cudaStreamDestroy(cs); }
            for (int i = 0; i < kGpu0Ring; ++i) {
                if (ed[i]) cudaEventDestroy(ed[i]);
                if (ec[i]) cudaEventDestroy(ec[i]);
            }
        }
    } stream_guard{copy_stream, ev_dma, ev_comp};

    // Pinned host staging (zero pageable cudaMemcpyAsync host stalls!)
    int32_t* h_topk_ids = pf.halloc<int32_t>((size_t)max_pairs);
    float*   h_topk_wts = pf.halloc<float>((size_t)max_pairs);
    int32_t* h_g0_toks  = pf.halloc<int32_t>((size_t)max_pairs);
    float*   h_g0_wts   = pf.halloc<float>((size_t)max_pairs);
    float*   h_lat      = pf.halloc<float>((size_t)kChunk * c_.expert_latent);
    float*   h_y_gpu1   = pf.halloc<float>((size_t)kChunk * c_.expert_latent);
    float*   h_y_cpu    = pf.halloc<float>((size_t)kChunk * c_.expert_latent);

    // Host routing scratch (reused across all MoE layers)
    std::vector<std::vector<std::pair<int32_t, float>>> exp_buckets((size_t)c_.n_experts);
    std::vector<PrefillExpertJob> g0_jobs, g1_jobs, cpu_jobs, stream_jobs, g1_stream_jobs;
    std::vector<int32_t> g0_toks, g1_toks, cpu_toks, stream_toks, g1_stream_toks;
    std::vector<float>   g0_wts,  g1_wts,  cpu_wts,  stream_wts,  g1_stream_wts;
    std::vector<uint32_t> pf_exp_hits((size_t)weights_.total_moe_layers * c_.n_experts, 0u);
    uint64_t pf_stats[3] = {0, 0, 0};

    const int km1 = c_.gdp_conv_kernel - 1;
    const size_t q_ch = (size_t)c_.gdp_qk_total();
    const size_t k_ch = (size_t)c_.gdp_num_hh * q_ch;
    const size_t v_ch = (size_t)c_.gdp_num_hh * c_.gdp_v_total();
    const size_t s_per = (size_t)c_.gdp_v_heads * c_.gdp_qk_dim * c_.gdp_v_dim;

    auto gemm = [&](const DenseMat& W, const float* x, float* y, int T) {
        launch_dense_gemm(cublas_, W, x, y, T, d_x_bf16, d_w_bf16, stream_, d_dense_xq_);
    };

    double pf_t_route = 0, pf_t_gdp_gemm = 0, pf_t_gdp_conv = 0, pf_t_gdp_recur = 0, pf_t_sdsa_gemm = 0, pf_t_dsa_sc = 0, pf_t_dsa_tk = 0, pf_t_sdsa_av = 0;
    double pf_t_shared = 0, pf_t_g0_res = 0, pf_t_g0_stream = 0, pf_t_gpu1_wait = 0, pf_t_cpu_wait = 0, pf_t_up = 0, pf_t_mtp = 0;
    const bool prof = opts_.profile_prefill;
    if (prof) {
        size_t f_after = 0, t_after = 0;
        CUDA_CHECK(cudaMemGetInfo(&f_after, &t_after));
        std::printf("[prefill-mem] kChunk=%d | GPU0 free after arena: %.1f MiB / %.1f MiB\n",
                    kChunk, f_after / kMiB, t_after / kMiB);
    }
    auto now_ms = []() {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    };
    auto sync_now = [&]() {
        if (prof) CUDA_CHECK(cudaStreamSynchronize(stream_));
        return now_ms();
    };
    double pf_t_total0 = now_ms();

    for (int off = 0; off < n_tokens; off += kChunk) {
        const int T = std::min(kChunk, n_tokens - off);
        const int chunk_pos = slot_pos_[slot];

        CUDA_CHECK(cudaMemcpyAsync(d_emb, h_emb_bf16 + (size_t)off * c_.dim,
                                   (size_t)T * c_.dim * sizeof(uint16_t), cudaMemcpyHostToDevice, stream_));
        if (tokens_or_null) {
            CUDA_CHECK(cudaMemcpyAsync(slot_seq_toks + chunk_pos, tokens_or_null + off,
                                       (size_t)T * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        } else {
            // Fill with -1 sentinel so repetition/presence penalties never read stale history
            CUDA_CHECK(cudaMemsetAsync(slot_seq_toks + chunk_pos, 0xFF,
                                       (size_t)T * sizeof(int32_t), stream_));
        }

        launch_wr_init(d_emb, d_R, c_.dim, stream_, T);

        for (size_t bi = 0; bi < c_.blocks.size(); ++bi) {
            const auto& bd = c_.blocks[bi];
            const auto& bw = weights_.blocks[bi];

            bool launched_gpu1 = false;
            bool launched_cpu  = false;
            // Guarantee any submitted async CPU/GPU1 prefill workers are drained before stack/arena unwind!
            struct DispatchDrainGuard {
                Engine* e;
                bool& g1;
                bool& cpu;
                ~DispatchDrainGuard() {
                    if (g1)  { try { e->gpu1_worker_.wait_prefill(); } catch (...) {} g1 = false; }
                    if (cpu) { try { e->cpu_worker_.wait_prefill(); }  catch (...) {} cpu = false; }
                }
            } drain_guard{this, launched_gpu1, launched_cpu};

            double t_r0 = now_ms();
            if (bd.ffn == 'E') {
                launch_wr_read_rmsnorm(d_R, bw.moe_sc_read, bw.moe_sc_norm, d_rx, c_.dim, c_.norm_eps, stream_, T);
                gemm(bw.gate,        d_rx, d_router_log, T);
                gemm(bw.latent_down, d_rx, d_latent,     T);
                launch_router_topk_prefill(d_router_log, bw.router_biases, d_topk_ids, d_topk_wts,
                                           T, c_.n_experts, c_.top_k, c_.routed_scale, c_.bias_on_logits, stream_);

                const size_t n_tk = (size_t)T * c_.top_k;
                CUDA_CHECK(cudaMemcpyAsync(h_topk_ids, d_topk_ids, n_tk * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
                CUDA_CHECK(cudaMemcpyAsync(h_topk_wts, d_topk_wts, n_tk * sizeof(float),   cudaMemcpyDeviceToHost, stream_));
                CUDA_CHECK(cudaMemcpyAsync(h_lat,      d_latent,   (size_t)T * c_.expert_latent * sizeof(float), cudaMemcpyDeviceToHost, stream_));
                CUDA_CHECK(cudaStreamSynchronize(stream_));

                // Fast host bucket-group into GPU0 / GPU1 / CPU(+PCIe-stream) buckets
                const int NE = c_.n_experts;
                const int TK = c_.top_k;
                for (auto& b : exp_buckets) b.clear();
                for (int t = 0; t < T; ++t) {
                    const int32_t* ids_t = h_topk_ids + (size_t)t * TK;
                    const float*   wts_t = h_topk_wts + (size_t)t * TK;
                    for (int k = 0; k < TK; ++k) {
                        int e = ids_t[k];
                        exp_buckets[(size_t)e].push_back({t, wts_t[k]});
                        pf_exp_hits[(size_t)bd.moe_idx * NE + e] += 1u;
                    }
                }

                g0_jobs.clear(); g0_toks.clear(); g0_wts.clear();
                g1_jobs.clear(); g1_toks.clear(); g1_wts.clear();
                cpu_jobs.clear(); cpu_toks.clear(); cpu_wts.clear();
                stream_jobs.clear(); stream_toks.clear(); stream_wts.clear();
                g1_stream_jobs.clear(); g1_stream_toks.clear(); g1_stream_wts.clear();

                std::vector<int> cold_exps;
                const ExpertLoc* locs = weights_.h_expert_loc.data() + (size_t)bd.moe_idx * NE;
                for (int e = 0; e < NE; ++e) {
                    const auto& bk = exp_buckets[(size_t)e];
                    if (bk.empty()) continue;
                    ExpertLoc loc = locs[e];
                    if (loc.dev == kDevGpu0) {
                        g0_jobs.push_back({loc.slot, (int32_t)g0_toks.size(), (int32_t)bk.size()});
                        for (auto& pr : bk) { g0_toks.push_back(pr.first); g0_wts.push_back(pr.second); }
                    } else if (loc.dev == kDevGpu1) {
                        g1_jobs.push_back({loc.slot, (int32_t)g1_toks.size(), (int32_t)bk.size()});
                        for (auto& pr : bk) { g1_toks.push_back(pr.first); g1_wts.push_back(pr.second); }
                    } else {
                        cold_exps.push_back(e);
                    }
                }

                // 3-way cold RAM expert split (automatically adapts to symmetric 2x RTX 3060 vs asymmetric GPU0/GPU1!):
                // - Symmetric dual GPU (e.g. 2x RTX 3060 on Xeon W-2155 PCIe 3.0 x16+x16):
                //     GPU0 handles dense+mixer+shared + 36% cold stream; GPU1 (MoE-dedicated) handles 42% cold stream;
                //     CPU AVX-512BW handles lightest 22% in parallel -> saturates BOTH PCIe x16 buses + quad-ch DDR4!
                // - Asymmetric (e.g. RTX 4090 + RTX 3060): GPU0 65% / GPU1 9% / CPU 26%.
                if (use_tc_moe && has_cpu_ && T >= 64 && cold_exps.size() >= 4) {
                    std::sort(cold_exps.begin(), cold_exps.end(), [&](int a, int b) {
                        return exp_buckets[(size_t)a].size() > exp_buckets[(size_t)b].size();
                    });
                    const bool symmetric_dual = has_gpu1_ && gpu1_sm_count_ > 0 && (gpu0_sm_count_ * 2 <= gpu1_sm_count_ * 3);
                    const int pct0 = has_gpu1_ ? (symmetric_dual ? 36 : 65) : 72;
                    const int pct1 = has_gpu1_ ? (symmetric_dual ? 42 : 9)  : 0;
                    size_t n_s0 = (cold_exps.size() * (size_t)pct0) / 100;
                    size_t n_s1 = (cold_exps.size() * (size_t)pct1) / 100;
                    for (size_t idx = 0; idx < cold_exps.size(); ++idx) {
                        int e = cold_exps[idx];
                        const auto& bk = exp_buckets[(size_t)e];
                        int32_t slot = locs[e].slot;
                        if (idx < n_s0) {
                            stream_jobs.push_back({slot, (int32_t)stream_toks.size(), (int32_t)bk.size()});
                            for (auto& pr : bk) { stream_toks.push_back(pr.first); stream_wts.push_back(pr.second); }
                        } else if (idx < n_s0 + n_s1) {
                            g1_stream_jobs.push_back({slot, (int32_t)g1_stream_toks.size(), (int32_t)bk.size()});
                            for (auto& pr : bk) { g1_stream_toks.push_back(pr.first); g1_stream_wts.push_back(pr.second); }
                        } else {
                            cpu_jobs.push_back({slot, (int32_t)cpu_toks.size(), (int32_t)bk.size()});
                            for (auto& pr : bk) { cpu_toks.push_back(pr.first); cpu_wts.push_back(pr.second); }
                        }
                    }
                } else {
                    for (int e : cold_exps) {
                        const auto& bk = exp_buckets[(size_t)e];
                        cpu_jobs.push_back({locs[e].slot, (int32_t)cpu_toks.size(), (int32_t)bk.size()});
                        for (auto& pr : bk) { cpu_toks.push_back(pr.first); cpu_wts.push_back(pr.second); }
                    }
                }
                pf_stats[0] += g0_toks.size() + stream_toks.size();
                pf_stats[1] += g1_toks.size() + g1_stream_toks.size();
                pf_stats[2] += cpu_toks.size();

                // Kick off CPU (16-core AVX-512) and GPU1 (RTX 3060 resident + PCIe x16 #2 stream) asynchronously!
                if (has_cpu_ && !cpu_jobs.empty()) {
                    cpu_worker_.run_prefill_async(cpu_jobs.data(), (int)cpu_jobs.size(),
                                                  cpu_toks.data(), cpu_wts.data(),
                                                  h_lat, h_y_cpu, T, opts_.exact_mxfp4);
                    launched_cpu = true;
                }
                if (has_gpu1_ && (!g1_jobs.empty() || !g1_stream_jobs.empty())) {
                    gpu1_worker_.run_prefill_async(
                        g1_jobs.data(), (int)g1_jobs.size(),
                        g1_toks.data(), g1_wts.data(), (int)g1_toks.size(),
                        h_lat, h_y_gpu1, T, opts_.exact_mxfp4,
                        weights_.h_pool_cpu, weights_.cpu_pool_pinned,
                        g1_stream_jobs.data(), (int)g1_stream_jobs.size(),
                        g1_stream_toks.data(), g1_stream_wts.data(), (int)g1_stream_toks.size());
                    launched_gpu1 = true;
                }
                // Pre-start GPU0 PCIe DMA ring RIGHT NOW (overlaps 100% behind Mixer + Shared + Resident GPU0!)
                if (direct_dma0 && !stream_jobs.empty()) {
                    const size_t pre = std::min((size_t)kGpu0Ring, stream_jobs.size());
                    for (size_t i = 0; i < pre; ++i) {
                        CUDA_CHECK(cudaMemcpyAsync(
                            d_exp_stage[i],
                            weights_.h_pool_cpu + (size_t)stream_jobs[i].slot * exp_stride,
                            exp_stride, cudaMemcpyHostToDevice, copy_stream));
                        CUDA_CHECK(cudaEventRecord(ev_dma[i], copy_stream));
                    }
                }
                pf_t_route += now_ms() - t_r0;
            }
            double t_m0 = sync_now();

            // Mixer (GDP or SDSA) on GPU0 — overlaps directly with CPU & GPU1 MoE!
            if (bd.mixer != 0) {
                launch_wr_read_rmsnorm(d_R, bw.attn_read, bw.attn_norm, d_x, c_.dim, c_.norm_eps, stream_, T);
                if (bd.mixer == 'M') {
                    gemm(bw.wq,      d_x, d_gdp_q_raw, T);
                    gemm(bw.wk,      d_x, d_gdp_k_raw, T);
                    gemm(bw.wv,      d_x, d_gdp_v_raw, T);
                    gemm(bw.w_decay, d_x, d_gdp_dec,   T);
                    gemm(bw.w_beta,  d_x, d_gdp_beta,  T);
                    gemm(bw.wo_gate, d_x, d_gdp_gate,  T);
                    double t_gc0 = sync_now();
                    pf_t_gdp_gemm += t_gc0 - t_m0;

                    launch_gdp_conv1d_silu(d_gdp_qhist_ + (size_t)slot * gdp_qh_slot_stride_ + (size_t)bd.gdp_idx * km1 * q_ch,
                                           d_gdp_q_raw, bw.q_conv1d, d_gdp_q, (int)q_ch, c_.gdp_conv_kernel, stream_, T);
                    launch_gdp_conv1d_silu(d_gdp_khist_ + (size_t)slot * gdp_kh_slot_stride_ + (size_t)bd.gdp_idx * km1 * k_ch,
                                           d_gdp_k_raw, bw.k_conv1d, d_gdp_k, (int)k_ch, c_.gdp_conv_kernel, stream_, T);
                    launch_gdp_conv1d_silu(d_gdp_vhist_ + (size_t)slot * gdp_vh_slot_stride_ + (size_t)bd.gdp_idx * km1 * v_ch,
                                           d_gdp_v_raw, bw.v_conv1d, d_gdp_v, (int)v_ch, c_.gdp_conv_kernel, stream_, T);
                    launch_gdp_l2norm_qk(d_gdp_q, d_gdp_k, c_.gdp_qk_heads, c_.gdp_qk_dim, c_.gdp_num_hh, stream_, T);
                    double t_gr0 = sync_now();
                    pf_t_gdp_conv += t_gr0 - t_gc0;
                    launch_gdp_recur_step(d_gdp_S_ + (size_t)slot * gdp_S_slot_stride_ + (size_t)bd.gdp_idx * s_per,
                                          d_gdp_q, d_gdp_k, d_gdp_v,
                                          d_gdp_dec, d_gdp_beta, bw.a_log, bw.dt_bias,
                                          d_gdp_o,
                                          c_.gdp_qk_heads, c_.gdp_v_heads, c_.gdp_qk_dim, c_.gdp_v_dim,
                                          c_.gdp_num_hh, c_.gdp_decay_lb, stream_, T);
                    double t_gr1 = sync_now();
                    pf_t_gdp_recur += t_gr1 - t_gr0;
                    launch_gdp_mamba2_gate_norm(d_gdp_o, d_gdp_gate, bw.o_norm, d_gdp_no,
                                                c_.gdp_v_heads, c_.gdp_v_dim, c_.norm_eps, stream_, T);
                    gemm(bw.wo, d_gdp_no, d_u, T);
                    launch_wr_write(d_R, d_u, bw.attn_write, bw.attn_retain, c_.dim, c_.wr_max_forget, stream_, T);
                    pf_t_gdp_gemm += sync_now() - t_gr1;
                } else {
                    gemm(bw.wq, d_x, d_attn_q, T);
                    gemm(bw.wk, d_x, d_attn_k, T);
                    gemm(bw.wv, d_x, d_attn_v, T);
                    gemm(bw.idx_wk, d_x, d_idx_k_raw, T);
                    launch_layernorm(d_idx_k_raw, bw.idx_k_norm_w, bw.idx_k_norm_b, d_idx_k,
                                     c_.dsa_head_dim, c_.dsa_norm_eps, stream_, T);

                    const size_t kv_layer_idx = (size_t)(kv_slot_base + bd.attn_idx);
                    __half* ic = d_idxk_cache_ + kv_layer_idx * opts_.max_ctx * c_.dsa_head_dim;
                    h_pos_stage_[56] = chunk_pos;
                    CUDA_CHECK(cudaMemcpyAsync(d_pos_, &h_pos_stage_[56], sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
                    if (opts_.kv_q8) {
                        const size_t nb_hd = (size_t)(c_.head_dim / 32);
                        int8_t* kq = d_k_cache_q8_ + kv_layer_idx * opts_.max_ctx * c_.head_dim;
                        __half* ks = d_k_sc_q8_    + kv_layer_idx * opts_.max_ctx * nb_hd;
                        int8_t* vq = d_v_cache_q8_ + kv_layer_idx * opts_.max_ctx * c_.head_dim;
                        __half* vs = d_v_sc_q8_    + kv_layer_idx * opts_.max_ctx * nb_hd;
                        launch_kv_store_q8(d_attn_k, d_attn_v, d_idx_k, kq, ks, vq, vs, ic,
                                           d_pos_, c_.head_dim, c_.dsa_head_dim, stream_, T);
                    } else {
                        __half* kc = d_k_cache_ + kv_layer_idx * opts_.max_ctx * c_.head_dim;
                        __half* vc = d_v_cache_ + kv_layer_idx * opts_.max_ctx * c_.head_dim;
                        launch_kv_store_f16(d_attn_k, d_attn_v, d_idx_k, kc, vc, ic,
                                            d_pos_, c_.head_dim, c_.dsa_head_dim, stream_, T);
                    }

                    const bool need_sparse = (chunk_pos + T > c_.dsa_topk);
                    if (need_sparse) {
                        launch_layernorm(d_x, bw.idx_q_norm_w, bw.idx_q_norm_b, d_idx_qin,
                                         c_.dim, c_.dsa_norm_eps, stream_, T);
                        gemm(bw.idx_wq_b, d_idx_qin, d_idx_q, T);
                        gemm(bw.idx_weights, d_x, d_idx_w, T);
                    }
                    double t_sa0 = sync_now();
                    pf_t_sdsa_gemm += t_sa0 - t_m0;

                    if (need_sparse) {
                        const size_t mnk_cap = (size_t)(chunk_pos + T);
                        int by_sc   = (int)(max_dsa_score_elems / mnk_cap);
                        int by_dots = (int)(max_dsa_dots_elems / ((size_t)c_.dsa_n_heads * mnk_cap));
                        int max_sub = std::max(1, std::min({kAttnSub, by_sc, by_dots}));
                        for (int so = 0; so < T; so += max_sub) {
                            int st_n  = std::min(max_sub, T - so);
                            int cur_p = chunk_pos + so;
                            if (cur_p + st_n > c_.dsa_topk) {
                                int mnk = cur_p + st_n;
                                double ts0 = sync_now();
                                launch_dsa_score_prefill(
                                    cublas_,
                                    d_idx_q + (size_t)so * c_.dsa_n_heads * c_.dsa_head_dim,
                                    d_idx_w + (size_t)so * c_.dsa_n_heads,
                                    ic, d_dsa_qi_f16, d_dsa_dots, d_dsa_scores,
                                    cur_p, mnk, c_.dsa_n_heads, c_.dsa_head_dim, st_n, stream_);
                                double ts1 = sync_now();
                                pf_t_dsa_sc += ts1 - ts0;
                                launch_dsa_topk_prefill(
                                    d_dsa_scores, d_dsa_sel + (size_t)so * c_.dsa_topk,
                                    d_tk_hist, d_tk_meta,
                                    cur_p, mnk, c_.dsa_topk, st_n, stream_);
                                pf_t_dsa_tk += sync_now() - ts1;
                            }
                        }
                    }
                    // Launch 1-pass MQA attention ONCE for all T tokens -> 100% SM saturation even at 500K-1M!
                    double tav0 = sync_now();
                    if (opts_.kv_q8) {
                        const size_t nb_hd = (size_t)(c_.head_dim / 32);
                        const int8_t* kq = d_k_cache_q8_ + kv_layer_idx * opts_.max_ctx * c_.head_dim;
                        const __half* ks = d_k_sc_q8_    + kv_layer_idx * opts_.max_ctx * nb_hd;
                        const int8_t* vq = d_v_cache_q8_ + kv_layer_idx * opts_.max_ctx * c_.head_dim;
                        const __half* vs = d_v_sc_q8_    + kv_layer_idx * opts_.max_ctx * nb_hd;
                        launch_sdsa_attn_prefill_q8(d_attn_q, kq, ks, vq, vs, d_dsa_sel, chunk_pos, c_.dsa_topk,
                                                    d_attn_o, c_.n_heads, c_.head_dim, T, stream_);
                    } else {
                        const __half* kc = d_k_cache_ + kv_layer_idx * opts_.max_ctx * c_.head_dim;
                        const __half* vc = d_v_cache_ + kv_layer_idx * opts_.max_ctx * c_.head_dim;
                        launch_sdsa_attn_prefill(d_attn_q, kc, vc, d_dsa_sel, chunk_pos, c_.dsa_topk,
                                                 d_attn_o, c_.n_heads, c_.head_dim, T, stream_);
                    }
                    pf_t_sdsa_av += sync_now() - tav0;
                    double t_sa1 = sync_now();
                    gemm(bw.wo, d_attn_o, d_u, T);
                    launch_wr_write(d_R, d_u, bw.attn_write, bw.attn_retain, c_.dim, c_.wr_max_forget, stream_, T);
                    pf_t_sdsa_gemm += sync_now() - t_sa1;
                }
            }

            // FFN (Dense '-' or Shortcut MoE 'E')
            double t_sh0 = sync_now();
            if (bd.ffn == '-') {
                launch_wr_read_rmsnorm(d_R, bw.ffn_read, bw.ffn_norm, d_sx, c_.dim, c_.norm_eps, stream_, T);
                gemm(bw.ffn_w1, d_sx, d_ffn_h, T);
                launch_clamped_sqrelu(d_ffn_h, T * c_.hidden_dim, c_.sqrelu_clamp, stream_);
                gemm(bw.ffn_w2, d_ffn_h, d_fu, T);
                launch_wr_write(d_R, d_fu, bw.ffn_write, bw.ffn_retain, c_.dim, c_.wr_max_forget, stream_, T);
                pf_t_shared += sync_now() - t_sh0;
            } else if (bd.ffn == 'E') {
                launch_wr_read_rmsnorm(d_R, bw.ffn_read, bw.ffn_norm, d_sx, c_.dim, c_.norm_eps, stream_, T);
                gemm(bw.shared_w1, d_sx, d_ffn_h, T);
                launch_clamped_sqrelu(d_ffn_h, T * c_.expert_hidden, c_.sqrelu_clamp, stream_);
                gemm(bw.shared_w2, d_ffn_h, d_shared_out, T);
                double t_sh1 = sync_now();
                pf_t_shared += t_sh1 - t_sh0;

                if (use_tc_moe) {
                    CUDA_CHECK(cudaMemsetAsync(d_y_gpu0, 0, (size_t)T * c_.expert_latent * sizeof(float), stream_));
                    // Pack resident + streamed token indices/weights into ONE pinned async H2D copy (zero mid-stream sync!)
                    const size_t n_g0p = g0_toks.size();
                    const size_t n_stp = stream_toks.size();
                    if (n_g0p > 0) {
                        std::memcpy(h_g0_toks, g0_toks.data(), n_g0p * sizeof(int32_t));
                        std::memcpy(h_g0_wts,  g0_wts.data(),  n_g0p * sizeof(float));
                    }
                    if (n_stp > 0) {
                        std::memcpy(h_g0_toks + n_g0p, stream_toks.data(), n_stp * sizeof(int32_t));
                        std::memcpy(h_g0_wts  + n_g0p, stream_wts.data(),  n_stp * sizeof(float));
                    }
                    if (n_g0p + n_stp > 0) {
                        CUDA_CHECK(cudaMemcpyAsync(d_g0_toks, h_g0_toks, (n_g0p + n_stp) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
                        CUDA_CHECK(cudaMemcpyAsync(d_g0_wts,  h_g0_wts,  (n_g0p + n_stp) * sizeof(float),   cudaMemcpyHostToDevice, stream_));
                    }
                    // 1. Pre-start staged PCIe DMA if pageable fallback
                    if (!direct_dma0 && !stream_jobs.empty()) {
                        std::memcpy(h_exp_stage[0], weights_.h_pool_cpu + (size_t)stream_jobs[0].slot * exp_stride, exp_stride);
                        CUDA_CHECK(cudaMemcpyAsync(d_exp_stage[0], h_exp_stage[0], exp_stride, cudaMemcpyHostToDevice, copy_stream));
                        CUDA_CHECK(cudaEventRecord(ev_dma[0], copy_stream));
                    }

                    // 4-stream concurrent expert execution: saturates all 128 SMs of RTX 4090 even when count ~ 40..80!
                    const size_t w_slot_elems   = (size_t)2 * c_.expert_hidden * c_.expert_latent;
                    const size_t x_slot_elems   = ((size_t)kChunk * max_in) / (size_t)kMoeStreams;
                    const size_t mid_slot_elems = ((size_t)kChunk * max_ff) / (size_t)kMoeStreams;
                    const size_t out_slot_elems = ((size_t)kChunk * c_.dim) / (size_t)kMoeStreams;
                    const int slot_tok_cap = (int)std::min({
                        x_slot_elems / (size_t)std::max(c_.expert_latent, c_.expert_hidden),
                        mid_slot_elems / (size_t)c_.expert_hidden,
                        out_slot_elems / (size_t)c_.expert_latent
                    });
                    auto fan_out = [&]() {
                        CUDA_CHECK(cudaEventRecord(moe_ev_start_, stream_));
                        for (int s = 0; s < kMoeStreams; ++s) {
                            CUDA_CHECK(cudaStreamWaitEvent(moe_streams_[s], moe_ev_start_, 0));
                        }
                    };
                    auto fan_in = [&]() {
                        for (int s = 0; s < kMoeStreams; ++s) {
                            CUDA_CHECK(cudaEventRecord(moe_ev_done_[s], moe_streams_[s]));
                            CUDA_CHECK(cudaStreamWaitEvent(stream_, moe_ev_done_[s], 0));
                        }
                    };

                    // 2. Run resident GPU0 experts across 4 concurrent BF16 Tensor Core streams!
                    if (!g0_jobs.empty()) {
                        fan_out();
                        for (size_t j = 0; j < g0_jobs.size(); ++j) {
                            const auto& job = g0_jobs[j];
                            if (job.count <= slot_tok_cap) {
                                const int s = (int)(j & (kMoeStreams - 1));
                                launch_mxfp4_expert_tc(
                                    moe_cublas_[s],
                                    weights_.d_pool_gpu0 + (size_t)job.slot * exp_stride,
                                    d_g0_toks + job.offset, d_g0_wts + job.offset, job.count,
                                    d_latent, d_y_gpu0,
                                    d_w_bf16 + (size_t)s * w_slot_elems,
                                    d_x_bf16 + (size_t)s * x_slot_elems,
                                    d_ffn_h + (size_t)s * mid_slot_elems,
                                    d_routed_out + (size_t)s * out_slot_elems,
                                    c_.expert_latent, c_.expert_hidden, c_.sqrelu_clamp, moe_streams_[s]);
                            } else {
                                fan_in();
                                launch_mxfp4_expert_tc(
                                    cublas_,
                                    weights_.d_pool_gpu0 + (size_t)job.slot * exp_stride,
                                    d_g0_toks + job.offset, d_g0_wts + job.offset, job.count,
                                    d_latent, d_y_gpu0,
                                    d_w_bf16, d_x_bf16, d_ffn_h, d_routed_out,
                                    c_.expert_latent, c_.expert_hidden, c_.sqrelu_clamp, stream_);
                                fan_out();
                            }
                        }
                        fan_in();
                    }
                    double t_res1 = sync_now();
                    pf_t_g0_res += t_res1 - t_sh1;
                    // 3. Zero-copy 4-slot GPU-side PCIe 4.0 x16 stream -> 4 concurrent Tensor Core streams!
                    if (!stream_jobs.empty()) {
                        const int32_t* d_stoks = d_g0_toks + n_g0p;
                        const float*   d_swts  = d_g0_wts  + n_g0p;
                        if (direct_dma0) {
                            fan_out();
                            for (size_t j = 0; j < stream_jobs.size(); ++j) {
                                const int buf = (int)(j & (kGpu0Ring - 1));
                                const auto& job = stream_jobs[j];
                                if (job.count <= slot_tok_cap) {
                                    CUDA_CHECK(cudaStreamWaitEvent(moe_streams_[buf], ev_dma[buf], 0));
                                    launch_mxfp4_expert_tc(
                                        moe_cublas_[buf],
                                        d_exp_stage[buf],
                                        d_stoks + job.offset, d_swts + job.offset, job.count,
                                        d_latent, d_y_gpu0,
                                        d_w_bf16 + (size_t)buf * w_slot_elems,
                                        d_x_bf16 + (size_t)buf * x_slot_elems,
                                        d_ffn_h + (size_t)buf * mid_slot_elems,
                                        d_routed_out + (size_t)buf * out_slot_elems,
                                        c_.expert_latent, c_.expert_hidden, c_.sqrelu_clamp, moe_streams_[buf]);
                                    CUDA_CHECK(cudaEventRecord(ev_comp[buf], moe_streams_[buf]));
                                } else {
                                    fan_in();
                                    CUDA_CHECK(cudaStreamWaitEvent(stream_, ev_dma[buf], 0));
                                    launch_mxfp4_expert_tc(
                                        cublas_,
                                        d_exp_stage[buf],
                                        d_stoks + job.offset, d_swts + job.offset, job.count,
                                        d_latent, d_y_gpu0,
                                        d_w_bf16, d_x_bf16, d_ffn_h, d_routed_out,
                                        c_.expert_latent, c_.expert_hidden, c_.sqrelu_clamp, stream_);
                                    CUDA_CHECK(cudaEventRecord(ev_comp[buf], stream_));
                                    fan_out();
                                }
                                const size_t next_j = j + (size_t)kGpu0Ring;
                                if (next_j < stream_jobs.size()) {
                                    CUDA_CHECK(cudaStreamWaitEvent(copy_stream, ev_comp[buf], 0));
                                    CUDA_CHECK(cudaMemcpyAsync(
                                        d_exp_stage[buf],
                                        weights_.h_pool_cpu + (size_t)stream_jobs[next_j].slot * exp_stride,
                                        exp_stride, cudaMemcpyHostToDevice, copy_stream));
                                    CUDA_CHECK(cudaEventRecord(ev_dma[buf], copy_stream));
                                }
                            }
                            fan_in();
                        } else {
                            for (size_t j = 0; j < stream_jobs.size(); ++j) {
                                int buf = (int)(j & 1);
                                if (j + 1 < stream_jobs.size()) {
                                    int nb = (int)((j + 1) & 1);
                                    if (j + 1 >= 2) CUDA_CHECK(cudaEventSynchronize(ev_comp[nb]));
                                    std::memcpy(h_exp_stage[nb], weights_.h_pool_cpu + (size_t)stream_jobs[j + 1].slot * exp_stride, exp_stride);
                                    CUDA_CHECK(cudaMemcpyAsync(d_exp_stage[nb], h_exp_stage[nb], exp_stride, cudaMemcpyHostToDevice, copy_stream));
                                    CUDA_CHECK(cudaEventRecord(ev_dma[nb], copy_stream));
                                }
                                CUDA_CHECK(cudaStreamWaitEvent(stream_, ev_dma[buf], 0));
                                launch_mxfp4_expert_tc(
                                    cublas_,
                                    d_exp_stage[buf],
                                    d_stoks + stream_jobs[j].offset, d_swts + stream_jobs[j].offset, stream_jobs[j].count,
                                    d_latent, d_y_gpu0,
                                    d_w_bf16, d_x_bf16, d_ffn_h, d_routed_out,
                                    c_.expert_latent, c_.expert_hidden, c_.sqrelu_clamp, stream_);
                                CUDA_CHECK(cudaEventRecord(ev_comp[buf], stream_));
                            }
                        }
                    }
                    pf_t_g0_stream += sync_now() - t_res1;
                } else {
                    if (!g0_jobs.empty()) {
                        CUDA_CHECK(cudaMemcpyAsync(d_g0_jobs, g0_jobs.data(), g0_jobs.size() * sizeof(PrefillExpertJob), cudaMemcpyHostToDevice, stream_));
                        CUDA_CHECK(cudaMemcpyAsync(d_g0_toks, g0_toks.data(), g0_toks.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
                        CUDA_CHECK(cudaMemcpyAsync(d_g0_wts,  g0_wts.data(),  g0_wts.size()  * sizeof(float),   cudaMemcpyHostToDevice, stream_));
                    }
                    launch_moe_gpu0_prefill(
                        weights_.d_pool_gpu0, exp_stride,
                        d_g0_jobs, (int)g0_jobs.size(), d_g0_toks, d_g0_wts, (int)g0_toks.size(),
                        d_latent, T, d_g0_xq, d_g0_mid, d_g0_mq, d_y_gpu0,
                        c_.expert_latent, c_.expert_hidden, c_.sqrelu_clamp, opts_.exact_mxfp4, stream_);
                    pf_t_g0_res += sync_now() - t_sh1;
                }

                double t_w1 = now_ms();
                const bool had_gpu1 = launched_gpu1;
                const bool had_cpu  = launched_cpu;
                if (launched_gpu1) {
                    launched_gpu1 = false;
                    gpu1_worker_.wait_prefill();
                    CUDA_CHECK(cudaMemcpyAsync(d_y_gpu1, h_y_gpu1, (size_t)T * c_.expert_latent * sizeof(float), cudaMemcpyHostToDevice, stream_));
                }
                pf_t_gpu1_wait += now_ms() - t_w1;

                double t_w2 = now_ms();
                if (launched_cpu) {
                    launched_cpu = false;
                    cpu_worker_.wait_prefill();
                    CUDA_CHECK(cudaMemcpyAsync(d_y_cpu, h_y_cpu, (size_t)T * c_.expert_latent * sizeof(float), cudaMemcpyHostToDevice, stream_));
                }
                pf_t_cpu_wait += now_ms() - t_w2;

                double t_u0 = sync_now();
                launch_moe_add3_and_rmsnorm(d_y_gpu0, d_y_gpu1, d_y_cpu, had_gpu1, had_cpu,
                                            bw.routed_norm, d_routed_n, c_.expert_latent, c_.norm_eps, T, stream_);
                gemm(bw.latent_up, d_routed_n, d_routed_out, T);
                launch_vec_add(d_routed_out, d_shared_out, d_fu, T * c_.dim, stream_);
                launch_wr_write(d_R, d_fu, bw.ffn_write, bw.ffn_retain, c_.dim, c_.wr_max_forget, stream_, T);
                pf_t_up += sync_now() - t_u0;
            }
        }

        // Final readout for all T tokens in chunk
        launch_wr_read_rmsnorm(d_R, weights_.wr_readout, weights_.norm_w, d_h_out, c_.dim, c_.norm_eps, stream_, T);

        // Optional batched MTP KV catchup (populates MTP KV cache in <0.5 ms per chunk!)
        // Note: copy d_h_out into d_mtp_hin_pf and save new d_h_final_ BEFORE MTP reuses d_x (== d_h_out)!
        double t_mtp0 = sync_now();
        bool saved_h_final = false;
        if (do_mtp_kv) {
            const int n_mtp = (chunk_pos == 0) ? (T - 1) : T;
            if (n_mtp > 0) {
                const uint16_t* emb_ptr = (chunk_pos == 0) ? (d_emb + c_.dim) : d_emb;
                if (chunk_pos == 0) {
                    CUDA_CHECK(cudaMemcpyAsync(d_mtp_hin_pf, d_h_out, (size_t)n_mtp * c_.dim * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
                } else {
                    CUDA_CHECK(cudaMemcpyAsync(d_mtp_hin_pf, slot_h_final, c_.dim * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
                    if (T > 1) {
                        CUDA_CHECK(cudaMemcpyAsync(d_mtp_hin_pf + c_.dim, d_h_out, (size_t)(T - 1) * c_.dim * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
                    }
                }
                CUDA_CHECK(cudaMemcpyAsync(slot_h_final, d_h_out + (size_t)(T - 1) * c_.dim,
                                           c_.dim * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
                saved_h_final = true;

                const auto& mtp = weights_.mtp;
                const auto& mb  = mtp.blk;
                launch_mtp_fuse_eh(emb_ptr, d_mtp_hin_pf, mtp.norm_e, mtp.norm_h, d_mtp_fus_pf, c_.dim, c_.norm_eps, stream_, n_mtp);
                gemm(mtp.eh_proj, d_mtp_fus_pf, d_u, n_mtp);
                launch_rmsnorm(d_u, mb.attn_norm, d_x, c_.dim, c_.norm_eps, stream_, n_mtp);
                gemm(mb.wk,     d_x, d_mtp_ak,  n_mtp);
                gemm(mb.wv,     d_x, d_mtp_av,  n_mtp);
                gemm(mb.idx_wk, d_x, d_mtp_ikr, n_mtp);
                launch_layernorm(d_mtp_ikr, mb.idx_k_norm_w, mb.idx_k_norm_b, d_mtp_ik,
                                 c_.dsa_head_dim, c_.dsa_norm_eps, stream_, n_mtp);
                h_pos_stage_[58] = mtp_pos_;
                CUDA_CHECK(cudaMemcpyAsync(d_mtp_pos_, &h_pos_stage_[58], sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
                __half* ic = d_idxk_cache_ + (size_t)mtp_kv_idx_ * opts_.max_ctx * c_.dsa_head_dim;
                if (opts_.kv_q8) {
                    const size_t nb_hd = (size_t)(c_.head_dim / 32);
                    int8_t* kq = d_k_cache_q8_ + (size_t)mtp_kv_idx_ * opts_.max_ctx * c_.head_dim;
                    __half* ks = d_k_sc_q8_    + (size_t)mtp_kv_idx_ * opts_.max_ctx * nb_hd;
                    int8_t* vq = d_v_cache_q8_ + (size_t)mtp_kv_idx_ * opts_.max_ctx * c_.head_dim;
                    __half* vs = d_v_sc_q8_    + (size_t)mtp_kv_idx_ * opts_.max_ctx * nb_hd;
                    launch_kv_store_q8(d_mtp_ak, d_mtp_av, d_mtp_ik, kq, ks, vq, vs, ic,
                                       d_mtp_pos_, c_.head_dim, c_.dsa_head_dim, stream_, n_mtp);
                } else {
                    __half* kc = d_k_cache_    + (size_t)mtp_kv_idx_ * opts_.max_ctx * c_.head_dim;
                    __half* vc = d_v_cache_    + (size_t)mtp_kv_idx_ * opts_.max_ctx * c_.head_dim;
                    launch_kv_store_f16(d_mtp_ak, d_mtp_av, d_mtp_ik, kc, vc, ic,
                                        d_mtp_pos_, c_.head_dim, c_.dsa_head_dim, stream_, n_mtp);
                }
                mtp_pos_ += n_mtp;
            }
        }

        // Save last token's hidden state in slot_h_final and advance slot_pos_[slot]
        if (!saved_h_final) {
            CUDA_CHECK(cudaMemcpyAsync(slot_h_final, d_h_out + (size_t)(T - 1) * c_.dim,
                                       c_.dim * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
        }
        slot_pos_[slot] += T;
        if (slot == 0) pos_ = slot_pos_[0];
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        pf_t_mtp += now_ms() - t_mtp0;
    }

    if (prof) {
        double tot_ms = now_ms() - pf_t_total0;
        std::printf("[prefill-prof n=%d kChunk=%d] total=%.1fms (%.1f tok/s) | route=%.1f gdp_gemm=%.1f gdp_conv=%.1f gdp_recur=%.1f sdsa_gemm=%.1f dsa_sc=%.1f dsa_tk=%.1f sdsa_av=%.1f shared=%.1f g0_res=%.1f g0_stream=%.1f g1_wait=%.1f cpu_wait=%.1f up=%.1f mtp=%.1f\n",
                    n_tokens, kChunk, tot_ms, n_tokens * 1000.0 / std::max(0.1, tot_ms),
                    pf_t_route, pf_t_gdp_gemm, pf_t_gdp_conv, pf_t_gdp_recur, pf_t_sdsa_gemm,
                    pf_t_dsa_sc, pf_t_dsa_tk, pf_t_sdsa_av,
                    pf_t_shared, pf_t_g0_res, pf_t_g0_stream, pf_t_gpu1_wait, pf_t_cpu_wait, pf_t_up, pf_t_mtp);
    }

    // Merge prefill hot-expert counts into d_exp_hits_ & d_hit_stats_ so post-prefill rebalance_expert_cache works immediately!
    if (!pf_exp_hits.empty()) {
        std::vector<uint32_t> cur_hits(pf_exp_hits.size());
        CUDA_CHECK(cudaMemcpy(cur_hits.data(), d_exp_hits_, cur_hits.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < cur_hits.size(); ++i) cur_hits[i] += pf_exp_hits[i];
        CUDA_CHECK(cudaMemcpy(d_exp_hits_, cur_hits.data(), cur_hits.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        uint64_t cur_st[3] = {0, 0, 0};
        CUDA_CHECK(cudaMemcpy(cur_st, d_hit_stats_, 3 * sizeof(uint64_t), cudaMemcpyDeviceToHost));
        for (int k = 0; k < 3; ++k) cur_st[k] += pf_stats[k];
        CUDA_CHECK(cudaMemcpy(d_hit_stats_, cur_st, 3 * sizeof(uint64_t), cudaMemcpyHostToDevice));
    }

    if (!compute_logits) {
        // Free pinned/device arena BEFORE restarting GPU1 persistent kernel (cudaFreeHost syncs all devices!)
        pf.release();
        guard.restore();
        return -1;
    }

    // Compute logits & pick ONLY for the final prompt token (slot_pos_[slot] - 1)
    h_pos_stage_[56] = slot_pos_[slot] - 1;
    CUDA_CHECK(cudaMemcpyAsync(d_pos_, &h_pos_stage_[56], sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    launch_bf16_matvec(weights_.output_head, slot_h_final, d_logits_, stream_, d_dense_xq_);
    if (slot_sample_params_[slot].temperature > 0.0f) {
        sample_rows(d_logits_, c_.vocab_size, 1, d_slot_sample_params_ + slot, d_pos_,
                    slot_seq_toks, d_pick_, d_sample_scratch_, stream_);
    } else {
        launch_argmax(d_logits_, d_pick_, c_.vocab_size, stream_, 1);
    }
    CUDA_CHECK(cudaMemcpyAsync(h_pick_stage_, d_pick_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    pf.release();
    guard.restore();
    return h_pick_stage_[0];
}

// ============================================================================
// Hybrid KV + GDP Prefix Cache (Host DDR5 Snapshots)
// ============================================================================
void Engine::clear_prefix_cache() {
    prefix_cache_.clear();
    prefix_cache_bytes_ = 0;
}

void Engine::save_prefix(const std::vector<int32_t>& tokens) {
    save_prefix_slot(0, tokens);
}

void Engine::save_prefix_slot(int slot, const std::vector<int32_t>& tokens) {
    if (slot < 0 || slot >= n_slots_) return;
    const int spos = slot_pos_[slot];
    if (spos <= 0 || (int)tokens.size() != spos) return;
    // Skip if exact same prefix already cached
    for (const auto& s : prefix_cache_) {
        if (s.tokens == tokens) return;
    }

    const bool save_mtp = slot_mtp_valid(slot);
    const int n_save_attn = c_.n_attn + (save_mtp ? 1 : 0);
    const size_t nb_hd = (size_t)(c_.head_dim / 32);
    size_t est_bytes = tokens.size() * sizeof(int32_t) + (size_t)c_.dim * sizeof(float);
    if (c_.n_gdp > 0) {
        est_bytes += (gdp_S_slot_stride_ + gdp_qh_slot_stride_ + gdp_kh_slot_stride_ + gdp_vh_slot_stride_) * sizeof(float);
    }
    if (n_save_attn > 0) {
        est_bytes += (size_t)n_save_attn * spos * c_.dsa_head_dim * sizeof(uint16_t);
        if (opts_.kv_q8) {
            est_bytes += (size_t)n_save_attn * spos * (2ULL * c_.head_dim * sizeof(int8_t) + 2ULL * nb_hd * sizeof(uint16_t));
        } else {
            est_bytes += (size_t)n_save_attn * spos * (2ULL * c_.head_dim * sizeof(uint16_t));
        }
    }
    if (est_bytes > max_prefix_bytes_) return;

    // Evict BEFORE allocating to stay strictly within host RAM budget
    while (!prefix_cache_.empty() &&
           (prefix_cache_.size() >= kMaxPrefixSnapshots || prefix_cache_bytes_ + est_bytes > max_prefix_bytes_)) {
        prefix_cache_bytes_ -= std::min(prefix_cache_bytes_, prefix_cache_.front().est_bytes);
        prefix_cache_.pop_front();
    }

    try {
    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    PrefixSnapshot snap;
    snap.tokens     = tokens;
    snap.pos        = spos;
    snap.has_mtp_kv = save_mtp;
    snap.mtp_pos    = save_mtp ? mtp_pos_ : 0;
    snap.est_bytes  = est_bytes;

    if (c_.n_gdp > 0) {
        snap.gdp_S.resize(gdp_S_slot_stride_);
        snap.gdp_qhist.resize(gdp_qh_slot_stride_);
        snap.gdp_khist.resize(gdp_kh_slot_stride_);
        snap.gdp_vhist.resize(gdp_vh_slot_stride_);
        CUDA_CHECK(cudaMemcpy(snap.gdp_S.data(),     d_gdp_S_     + (size_t)slot * gdp_S_slot_stride_,  gdp_S_slot_stride_  * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(snap.gdp_qhist.data(), d_gdp_qhist_ + (size_t)slot * gdp_qh_slot_stride_, gdp_qh_slot_stride_ * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(snap.gdp_khist.data(), d_gdp_khist_ + (size_t)slot * gdp_kh_slot_stride_, gdp_kh_slot_stride_ * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(snap.gdp_vhist.data(), d_gdp_vhist_ + (size_t)slot * gdp_vh_slot_stride_, gdp_vh_slot_stride_ * sizeof(float), cudaMemcpyDeviceToHost));
    }
    const int n_save_attn = c_.n_attn + (snap.has_mtp_kv ? 1 : 0);
    if (n_save_attn > 0) {
        auto src_idx = [&](int k) -> size_t {
            return (k < c_.n_attn) ? (size_t)(slot * c_.n_attn + k) : (size_t)mtp_kv_idx_;
        };
        snap.idxk_cache.resize((size_t)n_save_attn * spos * c_.dsa_head_dim);
        if (opts_.kv_q8) {
            const size_t nb_hd = (size_t)(c_.head_dim / 32);
            snap.k_cache_q8.resize((size_t)n_save_attn * spos * c_.head_dim);
            snap.k_sc_q8.resize((size_t)n_save_attn * spos * nb_hd);
            snap.v_cache_q8.resize((size_t)n_save_attn * spos * c_.head_dim);
            snap.v_sc_q8.resize((size_t)n_save_attn * spos * nb_hd);
            for (int k = 0; k < n_save_attn; ++k) {
                const size_t sl = src_idx(k);
                CUDA_CHECK(cudaMemcpy(snap.k_cache_q8.data() + (size_t)k * spos * c_.head_dim,
                                      d_k_cache_q8_ + sl * opts_.max_ctx * c_.head_dim,
                                      (size_t)spos * c_.head_dim * sizeof(int8_t), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(snap.k_sc_q8.data() + (size_t)k * spos * nb_hd,
                                      d_k_sc_q8_ + sl * opts_.max_ctx * nb_hd,
                                      (size_t)spos * nb_hd * sizeof(__half), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(snap.v_cache_q8.data() + (size_t)k * spos * c_.head_dim,
                                      d_v_cache_q8_ + sl * opts_.max_ctx * c_.head_dim,
                                      (size_t)spos * c_.head_dim * sizeof(int8_t), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(snap.v_sc_q8.data() + (size_t)k * spos * nb_hd,
                                      d_v_sc_q8_ + sl * opts_.max_ctx * nb_hd,
                                      (size_t)spos * nb_hd * sizeof(__half), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(snap.idxk_cache.data() + (size_t)k * spos * c_.dsa_head_dim,
                                      d_idxk_cache_ + sl * opts_.max_ctx * c_.dsa_head_dim,
                                      (size_t)spos * c_.dsa_head_dim * sizeof(__half), cudaMemcpyDeviceToHost));
            }
        } else {
            snap.k_cache.resize((size_t)n_save_attn * spos * c_.head_dim);
            snap.v_cache.resize((size_t)n_save_attn * spos * c_.head_dim);
            for (int k = 0; k < n_save_attn; ++k) {
                const size_t sl = src_idx(k);
                CUDA_CHECK(cudaMemcpy(snap.k_cache.data() + (size_t)k * spos * c_.head_dim,
                                      d_k_cache_ + sl * opts_.max_ctx * c_.head_dim,
                                      (size_t)spos * c_.head_dim * sizeof(__half), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(snap.v_cache.data() + (size_t)k * spos * c_.head_dim,
                                      d_v_cache_ + sl * opts_.max_ctx * c_.head_dim,
                                      (size_t)spos * c_.head_dim * sizeof(__half), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(snap.idxk_cache.data() + (size_t)k * spos * c_.dsa_head_dim,
                                      d_idxk_cache_ + sl * opts_.max_ctx * c_.dsa_head_dim,
                                      (size_t)spos * c_.dsa_head_dim * sizeof(__half), cudaMemcpyDeviceToHost));
            }
        }
    }
    snap.h_final.resize((size_t)c_.dim);
    CUDA_CHECK(cudaMemcpy(snap.h_final.data(), d_slot_h_final_ + (size_t)slot * c_.dim,
                          (size_t)c_.dim * sizeof(float), cudaMemcpyDeviceToHost));

    prefix_cache_bytes_ += snap.est_bytes;
    prefix_cache_.push_back(std::move(snap));
    } catch (const std::bad_alloc&) {
        // Optional cache snapshot failed under memory pressure; skip without failing inference
    }
}

int Engine::restore_longest_prefix(const std::vector<int32_t>& tokens) {
    return restore_longest_prefix_slot(0, tokens, true);
}

int Engine::restore_longest_prefix_slot(int slot, const std::vector<int32_t>& tokens, bool restore_mtp_kv) {
    if (slot < 0 || slot >= n_slots_) throw std::runtime_error("restore_longest_prefix_slot invalid slot");
    int best_idx = -1;
    size_t best_len = 0;
    for (size_t i = 0; i < prefix_cache_.size(); ++i) {
        const auto& st = prefix_cache_[i].tokens;
        // Strict prefix: leave at least 1 token to run and produce logits!
        if (st.empty() || st.size() >= tokens.size()) continue;
        if (st.size() > best_len && std::equal(st.begin(), st.end(), tokens.begin())) {
            best_len = st.size();
            best_idx = (int)i;
        }
    }
    if (best_idx < 0) {
        reset_slot(slot);
        return 0;
    }

    const auto& snap = prefix_cache_[(size_t)best_idx];
    const bool restore_mtp = restore_mtp_kv && snap.has_mtp_kv && has_mtp() &&
                             (mtp_owner_slot_ == -1 || mtp_owner_slot_ == slot || slot == 0);
    if (!restore_mtp && mtp_owner_slot_ == slot) {
        mtp_owner_slot_ = -1;
        mtp_pos_ = 0;
    }
    CUDA_CHECK(cudaSetDevice(0));
    if (c_.n_gdp > 0) {
        CUDA_CHECK(cudaMemcpyAsync(d_gdp_S_     + (size_t)slot * gdp_S_slot_stride_,  snap.gdp_S.data(),     snap.gdp_S.size()     * sizeof(float), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(d_gdp_qhist_ + (size_t)slot * gdp_qh_slot_stride_, snap.gdp_qhist.data(), snap.gdp_qhist.size() * sizeof(float), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(d_gdp_khist_ + (size_t)slot * gdp_kh_slot_stride_, snap.gdp_khist.data(), snap.gdp_khist.size() * sizeof(float), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(d_gdp_vhist_ + (size_t)slot * gdp_vh_slot_stride_, snap.gdp_vhist.data(), snap.gdp_vhist.size() * sizeof(float), cudaMemcpyHostToDevice, stream_));
    }
    const int n_rest_attn = c_.n_attn + (restore_mtp ? 1 : 0);
    if (n_rest_attn > 0) {
        auto dst_idx = [&](int k) -> size_t {
            return (k < c_.n_attn) ? (size_t)(slot * c_.n_attn + k) : (size_t)mtp_kv_idx_;
        };
        if (opts_.kv_q8) {
            const size_t nb_hd = (size_t)(c_.head_dim / 32);
            for (int k = 0; k < n_rest_attn; ++k) {
                const size_t sl = dst_idx(k);
                CUDA_CHECK(cudaMemcpyAsync(d_k_cache_q8_ + sl * opts_.max_ctx * c_.head_dim,
                                           snap.k_cache_q8.data() + (size_t)k * snap.pos * c_.head_dim,
                                           (size_t)snap.pos * c_.head_dim * sizeof(int8_t), cudaMemcpyHostToDevice, stream_));
                CUDA_CHECK(cudaMemcpyAsync(d_k_sc_q8_ + sl * opts_.max_ctx * nb_hd,
                                           snap.k_sc_q8.data() + (size_t)k * snap.pos * nb_hd,
                                           (size_t)snap.pos * nb_hd * sizeof(__half), cudaMemcpyHostToDevice, stream_));
                CUDA_CHECK(cudaMemcpyAsync(d_v_cache_q8_ + sl * opts_.max_ctx * c_.head_dim,
                                           snap.v_cache_q8.data() + (size_t)k * snap.pos * c_.head_dim,
                                           (size_t)snap.pos * c_.head_dim * sizeof(int8_t), cudaMemcpyHostToDevice, stream_));
                CUDA_CHECK(cudaMemcpyAsync(d_v_sc_q8_ + sl * opts_.max_ctx * nb_hd,
                                           snap.v_sc_q8.data() + (size_t)k * snap.pos * nb_hd,
                                           (size_t)snap.pos * nb_hd * sizeof(__half), cudaMemcpyHostToDevice, stream_));
                CUDA_CHECK(cudaMemcpyAsync(d_idxk_cache_ + sl * opts_.max_ctx * c_.dsa_head_dim,
                                           snap.idxk_cache.data() + (size_t)k * snap.pos * c_.dsa_head_dim,
                                           (size_t)snap.pos * c_.dsa_head_dim * sizeof(__half), cudaMemcpyHostToDevice, stream_));
            }
        } else {
            for (int k = 0; k < n_rest_attn; ++k) {
                const size_t sl = dst_idx(k);
                CUDA_CHECK(cudaMemcpyAsync(d_k_cache_ + sl * opts_.max_ctx * c_.head_dim,
                                           snap.k_cache.data() + (size_t)k * snap.pos * c_.head_dim,
                                           (size_t)snap.pos * c_.head_dim * sizeof(__half), cudaMemcpyHostToDevice, stream_));
                CUDA_CHECK(cudaMemcpyAsync(d_v_cache_ + sl * opts_.max_ctx * c_.head_dim,
                                           snap.v_cache.data() + (size_t)k * snap.pos * c_.head_dim,
                                           (size_t)snap.pos * c_.head_dim * sizeof(__half), cudaMemcpyHostToDevice, stream_));
                CUDA_CHECK(cudaMemcpyAsync(d_idxk_cache_ + sl * opts_.max_ctx * c_.dsa_head_dim,
                                           snap.idxk_cache.data() + (size_t)k * snap.pos * c_.dsa_head_dim,
                                           (size_t)snap.pos * c_.dsa_head_dim * sizeof(__half), cudaMemcpyHostToDevice, stream_));
            }
        }
    }
    CUDA_CHECK(cudaMemcpyAsync(d_slot_h_final_ + (size_t)slot * c_.dim, snap.h_final.data(),
                               (size_t)c_.dim * sizeof(float), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_seq_toks_ + (size_t)slot * opts_.max_ctx, snap.tokens.data(),
                               snap.tokens.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    slot_pos_[slot] = snap.pos;
    if (slot == 0) pos_ = snap.pos;
    if (restore_mtp) {
        mtp_owner_slot_ = slot;
        mtp_pos_        = snap.mtp_pos;
    }
    return snap.pos;
}

} // namespace mistral5
