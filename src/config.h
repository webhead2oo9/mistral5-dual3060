#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace mistral5 {

struct BlockDesc {
    int  blk      = 0;  // sequential block index 0..n_blocks-1
    int  layer_id = 0;  // Megatron safetensors layer index ("layers.{layer_id}.*")
    char mixer    = 0;  // 'M' (GDP), '*' (SDSA), or 0 (none)
    char ffn      = 0;  // '-' (dense FFN), 'E' (Shortcut MoE), or 0 (none)
    int  gdp_idx  = -1; // 0..n_gdp-1 if mixer == 'M'
    int  attn_idx = -1; // 0..n_attn-1 if mixer == '*'
    int  moe_idx  = -1; // 0..n_moe-1 if ffn == 'E'
};

struct Mistral5Config {
    int   dim           = 3072;
    int   n_layers_raw  = 72;
    int   hidden_dim    = 12288;
    int   n_heads       = 16;
    int   n_kv_heads    = 1;
    int   head_dim      = 256;
    int   vocab_size    = 262144;
    int   max_pos_embd  = 1048576;
    float norm_eps      = 1e-5f;
    float sqrelu_clamp  = 16.0f;

    // Wide residual
    int   wr_streams    = 3;
    float wr_max_forget = 0.1f;

    // Gated DeltaProduct (GDP)
    int   gdp_qk_heads    = 24;
    int   gdp_v_heads     = 24;
    int   gdp_qk_dim      = 128;
    int   gdp_v_dim       = 64;
    int   gdp_conv_kernel = 4;
    int   gdp_num_hh      = 3;
    float gdp_decay_lb    = 0.0f; // < 0 if clamped

    // DSA Indexer
    int   dsa_n_heads   = 4;
    int   dsa_head_dim  = 128;
    int   dsa_topk      = 2048;
    float dsa_norm_eps  = 1e-6f;

    // Latent Shortcut MoE
    int   n_experts       = 512;
    int   top_k           = 10;
    int   expert_latent   = 768;
    int   expert_hidden   = 4096;
    float routed_scale    = 3.16f;
    bool  bias_on_logits  = false; // "score" -> false (Nano), "logit" -> true

    // MTP
    bool  has_mtp         = false;
    int   mtp_depth       = 3;
    bool  mtp_shortcut    = true;

    // Pixtral Vision Encoder
    bool  has_vision         = false;
    int   vis_hidden_size    = 2048;
    int   vis_intermediate   = 6144;
    int   vis_n_layers       = 30;
    int   vis_n_heads        = 16;
    int   vis_patch_size     = 14;
    int   vis_merge_size     = 2;
    int   vis_max_image_size = 1540;
    float vis_rope_theta     = 10000.0f;
    int   vis_img_tok        = 10;
    int   vis_img_break_tok  = 12;
    int   vis_img_end_tok    = 13;

    std::string hybrid_pattern;
    std::vector<BlockDesc> blocks;

    int n_gdp  = 0;
    int n_attn = 0;
    int n_moe  = 0;

    // Derived helper sizes
    int gdp_qk_total() const { return gdp_qk_heads * gdp_qk_dim; }
    int gdp_v_total()  const { return gdp_v_heads * gdp_v_dim; }

    size_t expert_w1_code_bytes()  const { return (size_t)expert_hidden * (expert_latent / 2); }
    size_t expert_w1_scale_bytes() const { return (size_t)expert_hidden * (expert_latent / 32); }
    size_t expert_w2_code_bytes()  const { return (size_t)expert_latent * (expert_hidden / 2); }
    size_t expert_w2_scale_bytes() const { return (size_t)expert_latent * (expert_hidden / 32); }
    size_t expert_total_bytes()    const {
        return expert_w1_code_bytes() + expert_w1_scale_bytes() +
               expert_w2_code_bytes() + expert_w2_scale_bytes();
    }

    static Mistral5Config load_params_json(const std::string& path);
};

} // namespace mistral5
