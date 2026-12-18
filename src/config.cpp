#include "config.h"
#include "common.h"
#include "json.h"
#include "moe_dispatch.h"

#include <fstream>
#include <sstream>
#include <stdexcept>

namespace mistral5 {

static std::string read_text_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error(strfmt("cannot open %s", path.c_str()));
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

Mistral5Config Mistral5Config::load_params_json(const std::string& path) {
    std::string text = read_text_file(path);
    Json j;
    std::string err;
    if (!Json::parse(text, j, &err)) {
        throw std::runtime_error(strfmt("failed parsing %s: %s", path.c_str(), err.c_str()));
    }

    Mistral5Config c;
    auto gi = [&](const Json* obj, const char* k, int def) -> int {
        if (!obj) return def;
        const Json* v = obj->find(k);
        return (v && v->is_number()) ? (int)v->as_int(def) : def;
    };
    auto gf = [&](const Json* obj, const char* k, float def) -> float {
        if (!obj) return def;
        const Json* v = obj->find(k);
        return (v && v->is_number()) ? (float)v->as_double(def) : def;
    };
    auto gb = [&](const Json* obj, const char* k, bool def) -> bool {
        if (!obj) return def;
        const Json* v = obj->find(k);
        return (v && v->is_bool()) ? v->as_bool(def) : def;
    };

    c.dim          = gi(&j, "dim", c.dim);
    c.n_layers_raw = gi(&j, "n_layers", c.n_layers_raw);
    c.hidden_dim   = gi(&j, "hidden_dim", c.hidden_dim);
    c.n_heads      = gi(&j, "n_heads", c.n_heads);
    c.n_kv_heads   = gi(&j, "n_kv_heads", c.n_kv_heads);
    c.head_dim     = gi(&j, "head_dim", c.head_dim);
    c.vocab_size   = gi(&j, "vocab_size", c.vocab_size);
    c.max_pos_embd = gi(&j, "max_position_embeddings", c.max_pos_embd);
    c.norm_eps     = gf(&j, "norm_eps", c.norm_eps);
    c.sqrelu_clamp = gf(&j, "squared_relu_tanh_clamp_scale", c.sqrelu_clamp);

    if (const Json* p = j.find("hybrid_layer_pattern"); p && p->is_string()) {
        c.hybrid_pattern = p->as_string();
    } else {
        throw std::runtime_error("params.json missing hybrid_layer_pattern");
    }

    if (const Json* res = j.find("residual")) {
        if (const Json* wr = res->find("wide_residual")) {
            c.wr_streams = gi(wr, "num_residuals", c.wr_streams);
            if (const Json* ret = wr->find("retention")) {
                c.wr_max_forget = gf(ret, "max_forget", c.wr_max_forget);
            }
        }
    }

    if (const Json* gdp = j.find("gdp")) {
        c.gdp_qk_heads    = gi(gdp, "n_qk_heads", c.gdp_qk_heads);
        c.gdp_v_heads     = gi(gdp, "n_v_heads", c.gdp_v_heads);
        c.gdp_qk_dim      = gi(gdp, "qk_head_dim", c.gdp_qk_dim);
        c.gdp_v_dim       = gi(gdp, "v_head_dim", c.gdp_v_dim);
        c.gdp_conv_kernel = gi(gdp, "conv_kernel_size", c.gdp_conv_kernel);
        c.gdp_num_hh      = gi(gdp, "num_householder", c.gdp_num_hh);
        if (const Json* dec = gdp->find("decay")) {
            if (const Json* lb = dec->find("lower_bound"); lb && lb->is_number()) {
                c.gdp_decay_lb = (float)lb->as_double(0.0);
            }
        }
    }

    if (const Json* dsa = j.find("dsa")) {
        c.dsa_topk     = gi(dsa, "topk", c.dsa_topk);
        c.dsa_n_heads  = gi(dsa, "n_heads", c.dsa_n_heads);
        c.dsa_head_dim = gi(dsa, "head_dim", c.dsa_head_dim);
        c.dsa_norm_eps = gf(dsa, "norm_eps", c.dsa_norm_eps);
    }

    if (const Json* moe = j.find("moe")) {
        c.n_experts     = gi(moe, "num_experts", c.n_experts);
        c.top_k         = gi(moe, "num_experts_per_tok", c.top_k);
        c.expert_latent = gi(moe, "expert_latent_dim", c.expert_latent);
        c.expert_hidden = gi(moe, "expert_hidden_dim", c.expert_hidden);
        c.routed_scale  = gf(moe, "routed_scale", c.routed_scale);
        if (const Json* bs = moe->find("router_bias_space"); bs && bs->is_string()) {
            c.bias_on_logits = (bs->as_string() == "logit");
        }
    }

    if (const Json* mtp = j.find("mtp"); mtp && mtp->is_object()) {
        c.has_mtp      = gi(mtp, "n_layers", 0) > 0;
        c.mtp_depth    = gi(mtp, "depth", 3);
        c.mtp_shortcut = gb(mtp, "shortcut_moe", true);
    }

    if (const Json* vis = j.find("vision_encoder"); vis && vis->is_object()) {
        c.has_vision         = gi(vis, "num_hidden_layers", 0) > 0;
        c.vis_hidden_size    = gi(vis, "hidden_size", c.vis_hidden_size);
        c.vis_intermediate   = gi(vis, "intermediate_size", c.vis_intermediate);
        c.vis_n_layers       = gi(vis, "num_hidden_layers", c.vis_n_layers);
        c.vis_n_heads        = gi(vis, "num_attention_heads", c.vis_n_heads);
        c.vis_patch_size     = gi(vis, "patch_size", c.vis_patch_size);
        c.vis_merge_size     = gi(vis, "spatial_merge_size", c.vis_merge_size);
        c.vis_max_image_size = gi(vis, "max_image_size", gi(vis, "image_size", c.vis_max_image_size));
        c.vis_rope_theta     = gf(vis, "rope_theta", c.vis_rope_theta);
        c.vis_img_tok        = gi(vis, "image_token_id", c.vis_img_tok);
        c.vis_img_break_tok  = gi(vis, "image_break_token_id", c.vis_img_break_tok);
        c.vis_img_end_tok    = gi(vis, "image_end_token_id", c.vis_img_end_tok);
    }

    // Parse Megatron hybrid_layer_pattern into fused blocks:
    // Adjacent mixer ('M' or '*') + 'E' fuse at layer_id = pos, leaving pos+1 unused.
    int pos = 0;
    const int n = (int)c.hybrid_pattern.size();
    while (pos < n) {
        char ch = c.hybrid_pattern[pos];
        BlockDesc b;
        b.blk = (int)c.blocks.size();
        b.layer_id = pos;
        if (ch == 'M' || ch == '*') {
            b.mixer = ch;
            if (ch == 'M') b.gdp_idx = c.n_gdp++;
            else           b.attn_idx = c.n_attn++;
            if (pos + 1 < n && c.hybrid_pattern[pos + 1] == 'E') {
                b.ffn = 'E';
                b.moe_idx = c.n_moe++;
                pos += 2;
            } else {
                pos += 1;
            }
        } else if (ch == '-') {
            b.ffn = '-';
            pos += 1;
        } else {
            throw std::runtime_error(strfmt("invalid hybrid_layer_pattern char '%c' at %d", ch, pos));
        }
        c.blocks.push_back(b);
    }

    if (c.wr_streams != 3 || c.n_kv_heads != 1 || c.gdp_conv_kernel != 4 || c.gdp_num_hh != 3) {
        throw std::runtime_error("unexpected NemoChonk structural parameters");
    }
    if (c.dim <= 0 || (c.dim % 128) != 0 || c.vocab_size <= 0 || c.n_heads <= 0) {
        throw std::runtime_error("invalid dim / vocab_size / n_heads in params.json");
    }
    if (c.head_dim != 64 && c.head_dim != 128 && c.head_dim != 256) {
        throw std::runtime_error(strfmt("unsupported head_dim=%d (supported: 64, 128, 256)", c.head_dim));
    }
    if (c.n_gdp > 0) {
        if ((c.gdp_qk_dim != 64 && c.gdp_qk_dim != 128) ||
            c.gdp_v_dim <= 0 || c.gdp_v_dim > 128 || (c.gdp_v_dim % 16) != 0 ||
            c.gdp_qk_heads <= 0 || c.gdp_v_heads <= 0 || (c.gdp_v_heads % c.gdp_qk_heads) != 0) {
            throw std::runtime_error("unsupported GDP dimensions in params.json");
        }
    }
    if (c.n_attn > 0) {
        if (c.dsa_head_dim <= 0 || (c.dsa_head_dim % 32) != 0 || c.dsa_n_heads <= 0 || c.dsa_topk <= 0) {
            throw std::runtime_error("unsupported DSA dimensions in params.json");
        }
    }
    if (c.n_moe > 0 || c.has_mtp) {
        if (c.n_experts <= 0 || c.n_experts > 512 ||
            c.top_k <= 0 || c.top_k > kMaxTopK || c.top_k > c.n_experts ||
            c.expert_latent <= 0 || c.expert_latent > kMaxLatent || (c.expert_latent % 128) != 0 ||
            c.expert_hidden <= 0 || (c.expert_hidden % 128) != 0) {
            throw std::runtime_error("unsupported MoE dimensions or kernel limits exceeded in params.json");
        }
    }
    return c;
}

} // namespace mistral5
