#pragma once

#include "config.h"
#include "moe_dispatch.h"
#include "safetensors.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <vector>

namespace mistral5 {

// Dense 2D matrix on GPU 0 (row-major [rows, cols])
// Supports native BF16 or load-time Q8S (int8 + block-32 FP16 scale, 0.53x size, lossless on MXFP8 layers)
struct DenseMat {
    __nv_bfloat16* bf16   = nullptr;
    int8_t*        q8     = nullptr; // [rows, cols] int8 (when quantized)
    __half*        scales = nullptr; // [rows, cols/32] fp16
    int            rows   = 0;
    int            cols   = 0;
    bool           is_q8() const { return q8 != nullptr; }
};

struct BlockWeights {
    // Wide residual & norms (small 1D vectors kept in F32 on GPU0 for accuracy & zero conversion overhead)
    float* attn_read   = nullptr; // [3]
    float* attn_write  = nullptr; // [3]
    float* attn_retain = nullptr; // [3]
    float* attn_norm   = nullptr; // [dim]

    // SDSA attention (mixer == '*')
    DenseMat wq, wk, wv, wo;
    float*   idx_q_norm_w = nullptr; // [dim]
    float*   idx_q_norm_b = nullptr; // [dim]
    DenseMat idx_wq_b;               // [dsa_h * dsa_d, dim]
    DenseMat idx_wk;                 // [dsa_d, dim]
    float*   idx_k_norm_w = nullptr; // [dsa_d]
    float*   idx_k_norm_b = nullptr; // [dsa_d]
    DenseMat idx_weights;            // [dsa_h, dim]

    // GDP linear attention (mixer == 'M')
    // Reuses wq, wk, wv, wo above!
    DenseMat w_decay;                // [v_heads, dim]
    DenseMat w_beta;                 // [nh * v_heads, dim]
    DenseMat wo_gate;                // [v_dim, dim]
    float*   q_conv1d = nullptr;     // [qk_dim, 4] F32
    float*   k_conv1d = nullptr;     // [nh * qk_dim, 4] F32
    float*   v_conv1d = nullptr;     // [nh * v_dim, 4] F32
    float*   a_log    = nullptr;     // [v_heads] F32
    float*   dt_bias  = nullptr;     // [v_heads] F32
    float*   o_norm   = nullptr;     // [v_dim] F32

    // FFN wide residual & norm (ffn == '-' or 'E')
    float* ffn_read   = nullptr; // [3]
    float* ffn_write  = nullptr; // [3]
    float* ffn_retain = nullptr; // [3]
    float* ffn_norm   = nullptr; // [dim]

    // Dense FFN (ffn == '-')
    DenseMat ffn_w1, ffn_w2;

    // Latent Shortcut MoE (ffn == 'E')
    float*   moe_sc_read = nullptr;  // [3]
    float*   moe_sc_norm = nullptr;  // [dim]
    DenseMat gate;                   // [n_experts, dim]
    float*   router_biases = nullptr;// [n_experts] F32
    DenseMat latent_down;            // [latent_dim, dim]
    float*   routed_norm = nullptr;  // [latent_dim] F32
    DenseMat latent_up;              // [dim, latent_dim]
    DenseMat shared_w1, shared_w2;   // [expert_hidden, dim], [dim, expert_hidden]
};

struct MtpWeights {
    bool     loaded = false;
    float*   norm_e = nullptr;       // [dim]
    float*   norm_h = nullptr;       // [dim]
    DenseMat eh_proj;                // [dim, 2 * dim]
    float*   final_norm = nullptr;   // [dim]
    int      moe_idx = -1;           // index into expert_loc table (n_moe)
    BlockWeights blk;                // SDSA + Shortcut MoE (no wide-residual logits)
};

enum class DenseMode {
    BF16,   // Keep all dense weights in native BF16
    MXFP8,  // Convert only weights that have official qscale_weight to Q8S (lossless to training)
    Q8,     // Convert all large 2D dense weights + output head to Q8S (~3.8 GiB VRAM saved, ~1.8x faster dense)
};

struct LoadOptions {
    bool      use_gpu1        = true;   // use second GPU (e.g. RTX 3060 #2) as MXFP4 expert accelerator
    bool      load_mtp        = true;
    bool      pin_cpu_pool    = true;   // pin CPU MXFP4 pool for zero-copy PCIe DMA when host RAM allows
    DenseMode dense_mode      = DenseMode::Q8;
    int       io_threads      = 8;
    // Reserve margins on GPU0 (after dense + KV + scratch) and GPU1
    double gpu0_reserve_gib = 1.4;
    double gpu1_reserve_gib = 0.45;
    // Optional explicit limits for testing 3-way split on small models (-1 = auto by free VRAM)
    int  max_gpu0_experts = -1;
    int  max_gpu1_experts = -1;
    // Extra VRAM reservation on GPU0 for KV cache + scratch before sizing GPU0 expert pool
    size_t kv_and_scratch_bytes = 0;
};

class Weights {
public:
    Weights() = default;
    ~Weights() { free_all(); }
    Weights(const Weights&) = delete;
    Weights& operator=(const Weights&) = delete;

    void load(const SafetensorsSet& st, const Mistral5Config& c, const LoadOptions& opts);
    void free_all();

    // Host BF16 token embeddings [vocab_size, dim]
    const uint16_t* tok_embeddings() const { return tok_embd_host_.data(); }

    // GPU0 top-level weights
    float*   wr_readout = nullptr; // [3]
    float*   norm_w     = nullptr; // [dim]
    DenseMat output_head;          // [vocab_size, dim]

    std::vector<BlockWeights> blocks;
    MtpWeights mtp;

    // 3-tier contiguous OCP MXFP4 expert pools (compact slot indices per tier)
    // h_pool_cpu is page-locked via cudaHostRegisterPortable when possible for zero-copy dual-PCIe DMA!
    uint8_t* d_pool_gpu0 = nullptr;
    uint8_t* d_pool_gpu1 = nullptr;
    uint8_t* h_pool_cpu  = nullptr;
    size_t   cpu_pool_bytes  = 0;
    bool     cpu_pool_pinned = false;

    int n_experts_gpu0 = 0;
    int n_experts_gpu1 = 0;
    int n_experts_cpu  = 0;
    bool mtp_all_gpu0  = false;
    int total_moe_layers = 0;
    int per_layer_gpu0 = 0;
    int per_layer_gpu1 = 0;

    // Residency table: [(n_moe + (mtp.loaded?1:0)) * n_experts]
    std::vector<ExpertLoc> h_expert_loc;
    ExpertLoc*             d_expert_loc = nullptr; // copy on GPU0

    double load_seconds = 0.0;

private:
    std::vector<uint16_t> tok_embd_host_;
    std::vector<void*>    gpu0_allocs_;

    DenseMat load_dense_mat(const SafetensorsSet& st, const std::string& name, bool allow_q8);
    float*   load_f32_vec(const SafetensorsSet& st, const std::string& name);
};

} // namespace mistral5
