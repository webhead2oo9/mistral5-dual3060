#pragma once

#include "config.h"
#include "safetensors.h"

#include <cstdint>
#include <list>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace mistral5 {

// Encoded Pixtral image ready to inject into Mistral 5 prompt stream:
// nrows x ncols merged visual tokens, each a BF16 embedding of length proj_dim (3072).
// Prompt expansion inserts [IMG]=10 for each token in a row, [IMG_BREAK]=12 between rows, [IMG_END]=13 after last row.
struct EncodedImage {
    int                   ncols     = 0; // merged visual token columns
    int                   nrows     = 0; // merged visual token rows
    int                   proj_dim  = 0; // LLM embedding dim (3072)
    uint64_t              hash      = 0;
    double                encode_ms = 0.0;
    std::vector<uint16_t> embd_bf16;     // [nrows * ncols * proj_dim]

    int n_visual_tokens() const { return nrows * ncols; }
    int n_total_tokens()  const { return nrows * (ncols + 1); } // includes IMG_BREAK / IMG_END
};

struct RgbImage {
    int                  width  = 0;
    int                  height = 0;
    std::vector<uint8_t> rgb; // [height * width * 3]
};

// Standalone Mistral 5 Pixtral 30-layer ViT + Mistral3 2x2 PatchMerger + Vision-Language Adapter.
// Loads all 276 BF16 weights into host RAM (~3.11 GiB) with ZERO permanent VRAM usage.
// When encoding an image, streams weights layer-by-layer onto GPU 0 (RTX 4090) using BF16 Tensor Cores
// + tiled online-softmax attention, then releases all transient GPU buffers immediately.
class VisionEncoder {
public:
    VisionEncoder(const SafetensorsSet& st, const Mistral5Config& c, int device = 0);
    ~VisionEncoder();
    VisionEncoder(const VisionEncoder&) = delete;
    VisionEncoder& operator=(const VisionEncoder&) = delete;

    EncodedImage encode_bytes(std::span<const uint8_t> bytes);
    EncodedImage encode_url(std::string_view url, bool allow_file = false);
    EncodedImage encode_rgb(const RgbImage& img, uint64_t hash = 0);

    int    proj_dim() const { return proj_dim_; }
    int    n_layers() const { return n_layers_; }
    double load_seconds() const { return load_seconds_; }

private:
    struct LayerHost {
        std::vector<float>    attn_norm; // [D]
        std::vector<uint16_t> wq;        // [D, D] BF16
        std::vector<uint16_t> wk;        // [D, D] BF16
        std::vector<uint16_t> wv;        // [D, D] BF16
        std::vector<uint16_t> wo;        // [D, D] BF16
        std::vector<float>    ffn_norm;  // [D]
        std::vector<uint16_t> w1;        // [FF, D] BF16
        std::vector<uint16_t> w2;        // [D, FF] BF16
        std::vector<uint16_t> w3;        // [FF, D] BF16
    };

    RgbImage     resize_for_pixtral(const RgbImage& src, int& out_ncols, int& out_nrows) const;
    EncodedImage run_vit(const RgbImage& resized, int ncols, int nrows, uint64_t hash);

    int   device_       = 0;
    int   hidden_dim_   = 2048;
    int   ffn_dim_      = 6144;
    int   n_layers_     = 30;
    int   n_heads_      = 16;
    int   head_dim_     = 128;
    int   patch_size_   = 14;
    int   merge_size_   = 2;
    int   max_img_size_ = 1540;
    int   proj_dim_     = 3072;
    float rope_theta_   = 10000.0f;
    float norm_eps_     = 1e-5f;
    float mean_[3]      = {0.48145466f, 0.45782750f, 0.40821073f};
    float std_[3]       = {0.26862954f, 0.26130258f, 0.27577711f};
    double load_seconds_ = 0.0;

    std::vector<uint16_t> patch_conv_w_;  // [D, 3 * P * P] BF16
    std::vector<float>    ln_pre_w_;      // [D]
    std::vector<LayerHost> layers_;
    std::vector<float>    pre_proj_norm_; // [D]
    std::vector<uint16_t> patch_merger_w_;// [D, 4 * D] BF16
    std::vector<uint16_t> adapter_in_w_;  // [proj_dim, D] BF16
    std::vector<uint16_t> adapter_out_w_; // [proj_dim, proj_dim] BF16

    struct CacheEntry {
        uint64_t     hash = 0;
        size_t       size = 0;
        EncodedImage img;
    };
    std::mutex            cache_mtx_;
    std::list<CacheEntry> cache_;
};

RgbImage             decode_image_bytes(std::span<const uint8_t> bytes);
std::vector<uint8_t> base64_decode(std::string_view b64);
std::vector<uint8_t> fetch_image_url(std::string_view url, bool allow_file = false);
uint64_t             hash_bytes64(std::span<const uint8_t> bytes);

} // namespace mistral5
