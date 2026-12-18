#pragma once

#include "config.h"
#include "cpu_moe.h"
#include "cuda_util.h"
#include "gpu1_worker.h"
#include "kernels.h"
#include "moe_dispatch.h"
#include "mxfp4_dev.cuh"
#include "sample.h"
#include "weights.h"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <deque>
#include <functional>
#include <string>
#include <vector>

namespace mistral5 {

struct EngineOptions {
    int       max_ctx      = 8192;
    int       n_slots      = 1;     // concurrent continuous-batching slots (1..kMaxSlots)
    int       cpu_threads  = 0;     // 0 = auto-detect physical cores (10 on Xeon W-2155)
    bool      use_gpu1     = true;
    bool      load_mtp     = true;
    bool      exact_mxfp4  = false; // true = exact F32-act FMA MXFP4 (for parity testing)
    bool      force_no_vnni = false; // true = force Skylake-W AVX-512BW path (for testing)
    bool      pin_cpu_pool = true;  // pin CPU MXFP4 pool when >=10 GiB host RAM remains free
    bool      use_graph    = true;  // capture decode & verify passes in CUDA Graphs
    bool      kv_q8        = false; // true = block-32 Q8_0 K/V cache (1.6x smaller KV, 7-bit mantissa precision)
    bool      profile_prefill = false; // print per-stage prefill breakdown
    DenseMode dense_mode   = DenseMode::Q8; // BF16, MXFP8 (official qscale layers), or Q8 (recommended for 12 GiB GPU0)
    int       draft_vocab  = 0;     // 0 = full 262k vocab for MTP draft head; e.g. 65536 for fast drafting
    int       io_threads   = 8;
    double gpu0_reserve_gib = 1.4;
    double gpu1_reserve_gib = 0.45;
    int  max_gpu0_experts   = -1;
    int  max_gpu1_experts   = -1;
};

class Engine {
public:
    Engine(const SafetensorsSet& st, const Mistral5Config& c, const EngineOptions& opts);
    ~Engine();
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    // Reset KV cache, GDP state, conv histories, sequence history, and positions to 0
    void reset();
    void reset_slot(int slot);

    // Configure sampling parameters (temperature <= 0 uses exact greedy argmax).
    void set_sample_params(const SampleParams& sp);
    void set_slot_sample_params(int slot, const SampleParams& sp);
    const SampleParams& sample_params() const { return sample_params_; }
    const SampleParams& slot_sample_params(int slot) const { return slot_sample_params_[slot]; }

    // Set/get truncated draft vocabulary size for MTP drafting (0 = full vocab).
    // Does not affect target verification, which always uses full vocab_size.
    void set_draft_vocab(int v);
    int  draft_vocab() const { return draft_vocab_; }

    // Run a single token through the trunk at current pos_, advancing pos_ by 1.
    // Populates d_h_final_ [dim] and d_logits_ [vocab_size]; returns picked token ID (or -1 if !compute_logits).
    int32_t step(int32_t token_id, bool compute_logits = true);

    // Continuous-batching multi-slot decode: runs B independent slots (1..n_slots) in ONE 3-way parallel forward pass!
    // Each slot b advances its own slot_pos_[slots[b]] and produces out_picks[b] using its own SampleParams.
    void step_batch(const int* slots, const int32_t* tokens, int B, int32_t* out_picks);

    // Fast batched prefill using cuBLAS Tensor Cores + 3-way parallel grouped MXFP4 MoE.
    // Returns picked next token ID after the last token (or -1 if !compute_logits).
    int32_t prefill(const int32_t* tokens, int n_tokens, bool keep_mtp_kv = false, bool compute_logits = true);
    int32_t prefill_slot(int slot, const int32_t* tokens, int n_tokens, bool keep_mtp_kv = false, bool compute_logits = true);
    // Multimodal prefill accepting custom BF16 embeddings [n_tokens, dim] (for Pixtral vision [IMG] injection).
    // If tokens_or_null is provided, records token IDs in d_seq_toks_ for repetition penalties.
    int32_t prefill_embeds(const uint16_t* h_emb_bf16, const int32_t* tokens_or_null, int n_tokens,
                           bool keep_mtp_kv = false, bool compute_logits = true);
    int32_t prefill_embeds_slot(int slot, const uint16_t* h_emb_bf16, const int32_t* tokens_or_null, int n_tokens,
                                bool keep_mtp_kv = false, bool compute_logits = true);

    // Hybrid KV + GDP Prefix Cache (stored in host DDR5 RAM, ~30 MiB GDP + 6.87-11 KiB/tok KV)
    void save_prefix(const std::vector<int32_t>& tokens);
    void save_prefix_slot(int slot, const std::vector<int32_t>& tokens);
    // Finds longest cached strict prefix of `tokens`, restores GPU0 KV+GDP+h_final state, returns matched length (0 if miss).
    int  restore_longest_prefix(const std::vector<int32_t>& tokens);
    int  restore_longest_prefix_slot(int slot, const std::vector<int32_t>& tokens, bool restore_mtp_kv = true);
    void clear_prefix_cache();
    size_t prefix_cache_size() const { return prefix_cache_.size(); }

    // Run MTP layer at mtp_pos_ given next token_id and previous hidden state d_h_in (defaults to d_h_final_).
    // Populates d_mtp_h_ and d_logits_; advances mtp_pos_ by 1; returns draft token ID.
    // If use_draft_vocab is true and draft_vocab_ > 0, truncates output_head to draft_vocab_ rows.
    int32_t mtp_step(int32_t token_id, const float* d_h_in = nullptr, bool use_draft_vocab = false);

    // Populate MTP KV cache for `count` tokens (1..kMaxVerifyT) without running attention/MoE/head (<40 us!).
    // `d_h_seq` has [count, dim] hidden states corresponding to the previous tokens; advances mtp_pos_ by count.
    void mtp_kv_catchup(const int32_t* token_ids, const float* d_h_seq, int count);
    void mtp_kv_catchup_one(int32_t token_id, const float* d_h_in = nullptr);

    // Native 1..3-token MTP speculative decode round!
    // Given the already-emitted token `last_tok` at current `pos_` (with d_h_final_ holding h_{pos_-1}
    // and mtp_pos_ == pos_ - 1):
    //   1. Drafts `n_draft` (1..3) tokens autoregressively using MTP
    //   2. Verifies T = n_draft + 1 tokens [last_tok, d_0..d_{K-1}] in ONE batched trunk pass
    //   3. Rolls back GDP state if any draft rejected, updates pos_ and catches up MTP KV
    // Outputs 1..n_draft+1 verified tokens into `out_tokens` and sets `out_accepted` in [0..n_draft].
    void spec_round(int32_t last_tok, int n_draft, std::vector<int32_t>& out_tokens, int& out_accepted);

    void copy_logits(std::vector<float>& out);
    void copy_residual_streams(std::vector<float>& out); // [3 * dim]

    // Dynamic hot-expert VRAM cache management (call between tokens / after prefill)
    int rebalance_expert_cache(int max_swaps_per_layer = 8, float min_gain = 0.5f);
    void reset_hit_stats();
    void get_hit_stats(uint64_t& gpu0_hits, uint64_t& gpu1_hits, uint64_t& cpu_hits);
    void profile_step(int32_t token_id);
    // Diagnostic: test MTP acceptance on a token sequence & time verify_T for T=1..4
    void diag_mtp(const std::vector<int32_t>& prompt_ids, int n_gen);

    void set_block_hook(std::function<void(int blk, int layer_id, const std::vector<float>& R)> fn) {
        block_hook_ = std::move(fn);
    }

    int pos() const { return pos_; }
    int mtp_pos() const { return mtp_pos_; }
    int n_slots() const { return n_slots_; }
    int slot_pos(int slot) const { return slot_pos_[slot]; }
    bool slot_mtp_valid(int slot) const {
        return has_mtp() && slot == mtp_owner_slot_ && slot_pos_[slot] > 0 && mtp_pos_ == slot_pos_[slot] - 1;
    }
    const Mistral5Config& config() const { return c_; }
    const EngineOptions&  options() const { return opts_; }
    const Weights& weights() const { return weights_; }
    bool has_mtp() const { return weights_.mtp.loaded; }

private:
    void run_sdsa_block(const BlockWeights& bw, int attn_slot, const int32_t* d_pos,
                        bool sparse_mode, const float* d_x, float* d_out, int T);
    void run_gdp_block(const BlockWeights& bw, int gdp_idx,
                       const float* d_x, float* d_out, int T);
    void run_sdsa_block_batch(const BlockWeights& bw, int attn_idx, bool any_sparse, int max_n_keys,
                              const float* d_x, float* d_out, int B);
    void run_gdp_block_batch(const BlockWeights& bw, int gdp_idx,
                             const float* d_x, float* d_out, int B);
    void enqueue_trunk_step(int T, bool sparse_mode, bool compute_logits, bool sampled);
    void enqueue_trunk_batch(int B, bool any_sparse, int max_n_keys);
    void enqueue_mtp_step(bool sparse_mode, bool use_draft_vocab, bool sampled);
    void enqueue_mtp_kv_only(int T);
    void rollback_gdp(int snap_idx);
    void destroy_graphs();
    void cleanup() noexcept;
    void capture_graph(cudaGraphExec_t& dst, const std::function<void()>& fn);
    bool use_sampler() const { return sample_params_.temperature > 0.0f; }

    Mistral5Config c_;
    EngineOptions  opts_;
    Weights        weights_;
    SampleParams   sample_params_{};
    int            draft_vocab_ = 0;

    static constexpr int kMoeStreams = 4;
    cublasHandle_t cublas_ = nullptr;
    cudaStream_t   stream_ = nullptr;
    cudaStream_t   moe_streams_[kMoeStreams] = {};
    cublasHandle_t moe_cublas_[kMoeStreams]  = {};
    cudaEvent_t    moe_ev_start_             = nullptr;
    cudaEvent_t    moe_ev_done_[kMoeStreams] = {};
    cudaEvent_t    step_ev_[32]              = {}; // protects 32-entry staging ring for async step(false)

    struct PrefixSnapshot {
        std::vector<int32_t> tokens;
        int                  pos = 0;
        int                  mtp_pos = 0;
        bool                 has_mtp_kv = false;
        size_t               est_bytes  = 0;
        std::vector<float>   gdp_S;
        std::vector<float>   gdp_qhist;
        std::vector<float>   gdp_khist;
        std::vector<float>   gdp_vhist;
        std::vector<uint16_t> k_cache;    // [(c_.n_attn + has_mtp) * pos * head_dim] (FP16 mode)
        std::vector<uint16_t> v_cache;    // [(c_.n_attn + has_mtp) * pos * head_dim] (FP16 mode)
        std::vector<int8_t>   k_cache_q8; // [(c_.n_attn + has_mtp) * pos * head_dim] (Q8 mode)
        std::vector<uint16_t> k_sc_q8;    // [(c_.n_attn + has_mtp) * pos * (head_dim/32)]
        std::vector<int8_t>   v_cache_q8; // [(c_.n_attn + has_mtp) * pos * head_dim] (Q8 mode)
        std::vector<uint16_t> v_sc_q8;    // [(c_.n_attn + has_mtp) * pos * (head_dim/32)]
        std::vector<uint16_t> idxk_cache; // [(c_.n_attn + has_mtp) * pos * dsa_head_dim]
        std::vector<float>   h_final;     // [dim]
    };
    std::deque<PrefixSnapshot> prefix_cache_;
    size_t                     prefix_cache_bytes_ = 0;
    size_t                     max_prefix_bytes_   = 4ULL * 1024 * 1024 * 1024; // dynamically sized from free host RAM
    static constexpr size_t    kMaxPrefixSnapshots = 16;
    int                        gpu0_sm_count_      = 0;
    int                        gpu1_sm_count_      = 0;
    DispatchSlot*  h_slot_ = nullptr; // mapped pinned memory
    uint16_t*      h_emb_stage_  = nullptr; // pinned staging for up to 64 token embedding rows
    int32_t*       h_pos_stage_  = nullptr; // pinned staging for pos
    int32_t*       h_pick_stage_ = nullptr; // pinned staging for up to kMaxVerifyT picks
    int32_t*       h_tok_stage_  = nullptr; // pinned staging for up to kMaxVerifyT token IDs

    // Device-side graph-compatible counters, sampling & hot-expert hit tracking
    int32_t*       d_pos_        = nullptr;
    int32_t*       d_mtp_pos_    = nullptr;
    int32_t*       d_batch_slots_= nullptr; // [kMaxBatchT]
    int32_t*       d_batch_pos_  = nullptr; // [kMaxBatchT]
    uint32_t*      d_seq_        = nullptr;
    int32_t*       d_seq_toks_   = nullptr; // [n_slots * max_ctx] token history for repetition penalties
    SampleParams*  d_sample_params_ = nullptr; // aliases d_slot_sample_params_[0]
    SampleParams*  d_slot_sample_params_ = nullptr; // [n_slots]
    SampleParams   slot_sample_params_[kMaxSlots] = {};
    void*          d_sample_scratch_ = nullptr;
    uint32_t*      d_exp_hits_   = nullptr; // [total_moe_layers * n_experts]
    uint64_t*      d_hit_stats_  = nullptr; // [3]: {gpu0, gpu1, cpu}
    cudaStream_t   gpu1_copy_stream_ = nullptr;
    uint8_t*       h_dma_stage_  = nullptr; // 1-expert pinned DMA staging buffer
    std::vector<float> h_exp_score_;        // EMA hotness score per expert

    // Captured CUDA Graphs:
    // trunk_graphs_[T-1][sparse][logits_mode] where logits_mode: 0=nolog, 1=argmax, 2=sampled
    cudaGraphExec_t trunk_graphs_[kMaxVerifyT][2][3] = {};
    // batch_graphs_[B-1][bucket]: 0=dense, 1..4=sparse max_n_keys buckets {8K, 32K, 128K, max_ctx}
    cudaGraphExec_t batch_graphs_[kMaxBatchT][5] = {};
    // mtp_graphs_[sparse][draft_vocab_flag][sampled]
    cudaGraphExec_t mtp_graphs_[2][2][2] = {};
    // mtp_kv_graphs_[T-1]
    cudaGraphExec_t mtp_kv_graphs_[kMaxVerifyT] = {};

    bool           has_gpu1_ = false;
    bool           has_cpu_  = false;
    CpuMoEWorker   cpu_worker_;
    Gpu1MoEWorker  gpu1_worker_;

    int n_slots_        = 1;
    int slot_pos_[kMaxSlots] = {};
    int mtp_owner_slot_ = -1;
    int pos_            = 0; // mirrors slot_pos_[0]
    int mtp_pos_        = 0;

    // Persistent state buffers on GPU0
    // GDP live state: [n_slots, n_gdp, ...]
    size_t gdp_S_slot_stride_  = 0;
    size_t gdp_qh_slot_stride_ = 0;
    size_t gdp_kh_slot_stride_ = 0;
    size_t gdp_vh_slot_stride_ = 0;
    float* d_gdp_S_     = nullptr;
    float* d_gdp_qhist_ = nullptr;
    float* d_gdp_khist_ = nullptr;
    float* d_gdp_vhist_ = nullptr;
    // GDP rollback snapshots for T=2..4 verify: [kMaxVerifyT - 1, n_gdp, ...]
    float* d_gdp_S_snap_     = nullptr;
    float* d_gdp_qhist_snap_ = nullptr;
    float* d_gdp_khist_snap_ = nullptr;
    float* d_gdp_vhist_snap_ = nullptr;

    // SDSA KV + DSA indexer cache: [n_slots * n_attn + (mtp?1:0), max_ctx, dim]
    __half* d_k_cache_    = nullptr;
    __half* d_v_cache_    = nullptr;
    int8_t* d_k_cache_q8_ = nullptr;
    __half* d_k_sc_q8_    = nullptr;
    int8_t* d_v_cache_q8_ = nullptr;
    __half* d_v_sc_q8_    = nullptr;
    __half* d_idxk_cache_ = nullptr;
    int     n_attn_slots_ = 0; // total attention layer KV buffers = n_slots * c_.n_attn + (mtp?1:0)
    int     mtp_kv_idx_   = 0; // = n_slots * c_.n_attn

    // Scratch activation buffers on GPU0 (sized for kMaxBatchT!)
    uint16_t*      d_emb_bf16_   = nullptr; // [kMaxBatchT * dim]
    float*         d_R_          = nullptr; // [kMaxBatchT * 3 * dim]
    float*         d_x_          = nullptr; // [kMaxBatchT * dim]
    float*         d_rx_         = nullptr; // [kMaxBatchT * dim]
    float*         d_sx_         = nullptr; // [kMaxBatchT * dim]
    float*         d_u_          = nullptr; // [kMaxBatchT * dim]
    float*         d_fu_         = nullptr; // [kMaxBatchT * dim]
    float*         d_slot_h_final_ = nullptr; // [n_slots * dim]
    float*         d_h_final_    = nullptr; // aliases d_slot_h_final_ (slot 0)
    float*         d_h_final_T_  = nullptr; // [kMaxBatchT * dim] (verify / batch hidden states)
    float*         d_mtp_hin_    = nullptr; // [kMaxVerifyT * dim] (fixed input buffer for MTP graphs)
    float*         d_mtp_h_      = nullptr; // [dim]
    float*         d_mtp_fused_  = nullptr; // [kMaxVerifyT * 2 * dim]
    float*         d_mtp_x_      = nullptr; // [kMaxVerifyT * dim]
    float*         d_mtp_res_    = nullptr; // [dim]

    // GDP scratch (sized for kMaxBatchT)
    float*         d_gdp_q_raw_  = nullptr;
    float*         d_gdp_k_raw_  = nullptr;
    float*         d_gdp_v_raw_  = nullptr;
    float*         d_gdp_q_      = nullptr;
    float*         d_gdp_k_      = nullptr;
    float*         d_gdp_v_      = nullptr;
    float*         d_gdp_dec_    = nullptr;
    float*         d_gdp_beta_   = nullptr;
    float*         d_gdp_gate_   = nullptr;
    float*         d_gdp_o_      = nullptr;
    float*         d_gdp_no_     = nullptr;

    // SDSA + DSA scratch (sized for kMaxBatchT)
    float*         d_attn_q_     = nullptr; // [kMaxBatchT * n_heads * head_dim]
    float*         d_attn_k_     = nullptr; // [kMaxBatchT * head_dim]
    float*         d_attn_v_     = nullptr; // [kMaxBatchT * head_dim]
    float*         d_attn_o_     = nullptr; // [kMaxBatchT * n_heads * head_dim]
    float*         d_attn_split_ = nullptr; // [kMaxBatchT * n_heads * kSdsaSplits * (head_dim + 2)]
    float*         d_idx_qin_    = nullptr; // [kMaxBatchT * dim]
    float*         d_idx_q_      = nullptr; // [kMaxBatchT * dsa_h * dsa_d]
    float*         d_idx_k_raw_  = nullptr; // [kMaxBatchT * dsa_d]
    float*         d_idx_k_      = nullptr; // [kMaxBatchT * dsa_d]
    float*         d_idx_w_      = nullptr; // [kMaxBatchT * dsa_h]
    float*         d_dsa_scores_ = nullptr; // [kMaxBatchT * max_ctx]
    int32_t*       d_dsa_sel_    = nullptr; // [kMaxBatchT * dsa_topk]

    // FFN / MoE scratch (sized for kMaxBatchT)
    float*          d_ffn_h_      = nullptr; // [kMaxBatchT * max(hidden_dim, expert_hidden)]
    float*          d_shared_out_ = nullptr; // [kMaxBatchT * dim]
    float*          d_router_log_ = nullptr; // [kMaxBatchT * n_experts]
    float*          d_latent_     = nullptr; // [kMaxBatchT * expert_latent]
    Gpu0RouteBuf*   d_gpu0_route_ = nullptr;
    GpuQActBlock32* d_gpu0_xq_    = nullptr; // [kMaxBatchT * (expert_latent / 32)]
    float*          d_gpu0_mid_   = nullptr; // [kMaxBatchTopK * expert_hidden]
    GpuQActBlock32* d_gpu0_mq_    = nullptr; // [kMaxBatchTopK * (expert_hidden / 32)]
    float*          d_gpu0_y_     = nullptr; // [kMaxBatchT * expert_latent]
    float*          d_routed_n_   = nullptr; // [kMaxBatchT * expert_latent]
    float*          d_routed_out_ = nullptr; // [kMaxBatchT * dim]

    // Logits & pick (sized for kMaxBatchT)
    float*          d_logits_     = nullptr; // [kMaxBatchT * vocab_size]
    int32_t*        d_pick_       = nullptr; // [kMaxBatchT]
    DenseQ8Act32*   d_dense_xq_   = nullptr; // [kMaxBatchT * max_in_dim / 32]

    std::vector<void*> gpu0_bufs_;
    std::function<void(int, int, const std::vector<float>&)> block_hook_;

    template <typename T>
    T* alloc_gpu0(size_t count) {
        T* p = nullptr;
        CUDA_CHECK(cudaMalloc(&p, count * sizeof(T)));
        gpu0_bufs_.push_back(p);
        return p;
    }
};

} // namespace mistral5
