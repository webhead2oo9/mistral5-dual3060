#pragma once

#include "moe_dispatch.h"
#include "mxfp4_dev.cuh"
#include "weights.h"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace mistral5 {

// Dense matrix-vector / small-batch (T=1..4) multiply:
// y[t, row] = sum_c W[row, c] * x[t, c]  for t in [0..T-1], row in [0..out_rows-1].
// If row_limit > 0 && row_limit < W.rows, computes only the first row_limit rows (for --draft-vocab).
// If prequantized_xq is true, d_xq_scratch already holds quant(x[0..T-1]).
struct DenseQ8Act32 {
    int32_t q[8];  // 32 contiguous signed int8s
    float   scale; // amax / 127.0f
};
void launch_quant_dense_act(const float* x, DenseQ8Act32* xq, int cols, cudaStream_t s, int T = 1);
void launch_bf16_matvec(const DenseMat& W, const float* x, float* y, cudaStream_t s,
                        DenseQ8Act32* d_xq_scratch = nullptr, bool prequantized_xq = false,
                        int row_limit = -1);
void launch_bf16_matvec_T(const DenseMat& W, const float* x, float* y, int T, cudaStream_t s,
                          DenseQ8Act32* d_xq_scratch = nullptr, bool prequantized_xq = false,
                          int row_limit = -1);

// Wide residual ops (3 FP32 streams [T, 3, dim])
void launch_wr_init(const uint16_t* d_emb_bf16, float* d_R, int dim, cudaStream_t s, int T = 1);
void launch_wr_read_rmsnorm(const float* d_R, const float* d_read_logit, const float* d_norm_w,
                            float* d_out, int dim, float eps, cudaStream_t s, int T = 1);
void launch_wr_write(float* d_R, const float* d_u, const float* d_write_logit,
                     const float* d_retain_logit, int dim, float max_forget, cudaStream_t s, int T = 1);

// Standard norms & elementwise
void launch_rmsnorm(const float* x, const float* w, float* out, int dim, float eps, cudaStream_t s, int T = 1);
void launch_layernorm(const float* x, const float* w, const float* b, float* out, int dim, float eps, cudaStream_t s, int T = 1);
void launch_clamped_sqrelu(float* x, int n, float clamp_val, cudaStream_t s);
void launch_vec_add(const float* a, const float* b, float* out, int n, cudaStream_t s);
void launch_bf16_to_f32(const uint16_t* src, float* dst, int n, cudaStream_t s);

// Gated DeltaProduct (GDP) single-token (T=1) & multi-token verify (T=2..4) kernels with rollback snapshots.
// When T > 1 and snap_base != nullptr, post-token states for t = 0..T-2 are saved at
// snap_base + t * snap_stride (so restoring on draft rejection is a single D2D memcpy!).
void launch_gdp_conv1d_silu(float* conv_hist, const float* x_in, const float* cw, float* x_out,
                            int channels, int k, cudaStream_t s,
                            int T = 1, float* conv_snap_base = nullptr, size_t snap_stride = 0);
void launch_gdp_l2norm_qk(float* q, float* k, int qk_heads, int qk_dim, int nh, cudaStream_t s, int T = 1);
void launch_gdp_recur_step(float* S, const float* q, const float* k, const float* v,
                           const float* dec_raw, const float* beta_raw,
                           const float* a_log, const float* dt_bias,
                           float* o_out,
                           int qk_heads, int v_heads, int qk_dim, int v_dim, int nh, float decay_lb,
                           cudaStream_t s,
                           int T = 1, float* S_snap_base = nullptr, size_t S_snap_stride = 0);
void launch_gdp_mamba2_gate_norm(const float* o, const float* gate_raw, const float* o_norm,
                                 float* out, int v_heads, int v_dim, float eps, cudaStream_t s, int T = 1);

// Multi-slot continuous-batching GDP & SDSA decode kernels (B independent slots in parallel!)
void launch_gdp_conv1d_silu_batch(float* conv_hist_base, size_t slot_hist_stride,
                                  const int32_t* d_slots,
                                  const float* x_in, const float* cw, float* x_out,
                                  int channels, int k, int B, cudaStream_t s);
void launch_gdp_recur_step_batch(float* S_base, size_t slot_S_stride,
                                 const int32_t* d_slots,
                                 const float* q, const float* k, const float* v,
                                 const float* dec_raw, const float* beta_raw,
                                 const float* a_log, const float* dt_bias,
                                 float* o_out,
                                 int qk_heads, int v_heads, int qk_dim, int v_dim,
                                 int nh, float decay_lb, int B, cudaStream_t s);
void launch_kv_store_f16_batch(const float* k, const float* v, const float* idx_k,
                               __half* k_cache_base, __half* v_cache_base, __half* idx_k_base,
                               size_t slot_kv_stride, size_t slot_idx_stride,
                               const int32_t* d_slots, const int32_t* d_pos_batch,
                               int head_dim, int dsa_head_dim, int B, cudaStream_t s);
void launch_kv_store_q8_batch(const float* k, const float* v, const float* idx_k,
                              int8_t* k_q8_base, __half* k_sc_base,
                              int8_t* v_q8_base, __half* v_sc_base,
                              __half* idx_k_base,
                              size_t slot_kv_stride, size_t slot_sc_stride, size_t slot_idx_stride,
                              const int32_t* d_slots, const int32_t* d_pos_batch,
                              int head_dim, int dsa_head_dim, int B, cudaStream_t s);
void launch_dsa_score_batch(const float* qi, const float* wi_raw,
                            const __half* idx_k_base, size_t slot_idx_stride,
                            float* scores,
                            const int32_t* d_slots, const int32_t* d_pos_batch,
                            int max_n_keys, int topk,
                            int dsa_heads, int dsa_head_dim, int B, cudaStream_t s);
void launch_dsa_topk_batch(const float* scores, int32_t* sel_pos,
                           const int32_t* d_pos_batch, int max_n_keys,
                           int topk, int B, cudaStream_t s);
void launch_sdsa_attn_decode_batch(const float* q,
                                   const __half* k_cache_base, const __half* v_cache_base,
                                   size_t slot_kv_stride,
                                   const int32_t* sel_pos,
                                   const int32_t* d_slots, const int32_t* d_pos_batch,
                                   int dsa_topk,
                                   float* attn_out, float* split_buf,
                                   int n_heads, int head_dim, int B, cudaStream_t s);
void launch_sdsa_attn_decode_q8_batch(const float* q,
                                      const int8_t* k_q8_base, const __half* k_sc_base,
                                      const int8_t* v_q8_base, const __half* v_sc_base,
                                      size_t slot_kv_stride, size_t slot_sc_stride,
                                      const int32_t* sel_pos,
                                      const int32_t* d_slots, const int32_t* d_pos_batch,
                                      int dsa_topk,
                                      float* attn_out, float* split_buf,
                                      int n_heads, int head_dim, int B, cudaStream_t s);

// NoPE Sparse MQA + DSA Indexer (device-pointer d_pos for CUDA Graph compatibility, supports T=1..4!)
void launch_kv_store_f16(const float* k, const float* v, const float* idx_k,
                         __half* k_cache, __half* v_cache, __half* idx_k_cache,
                         const int32_t* d_pos, int head_dim, int dsa_head_dim, cudaStream_t s, int T = 1);
void launch_kv_store_q8(const float* k, const float* v, const float* idx_k,
                        int8_t* k_q8, __half* k_sc, int8_t* v_q8, __half* v_sc, __half* idx_k_cache,
                        const int32_t* d_pos, int head_dim, int dsa_head_dim, cudaStream_t s, int T = 1);
void launch_dsa_score(const float* qi, const float* wi_raw, const __half* idx_k_cache,
                      float* scores, const int32_t* d_pos, int max_n_keys,
                      int dsa_heads, int dsa_head_dim, cudaStream_t s, int T = 1);
void launch_dsa_topk(const float* scores, int32_t* sel_pos, const int32_t* d_pos, int max_n_keys,
                     int topk, cudaStream_t s, int T = 1);
static constexpr int kSdsaSplits = 16;
void launch_sdsa_attn_decode(const float* q, const __half* k_cache, const __half* v_cache,
                             const int32_t* sel_pos, const int32_t* d_pos, int dsa_topk,
                             float* attn_out, float* split_buf, int n_heads, int head_dim,
                             cudaStream_t s, int T = 1);
void launch_sdsa_attn_decode_q8(const float* q,
                                const int8_t* k_q8, const __half* k_sc,
                                const int8_t* v_q8, const __half* v_sc,
                                const int32_t* sel_pos, const int32_t* d_pos, int dsa_topk,
                                float* attn_out, float* split_buf, int n_heads, int head_dim,
                                cudaStream_t s, int T = 1);

// 3-Way Parallel Latent Shortcut MoE (supports T=1..4 in ONE roundtrip per layer!)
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
    cudaStream_t s, int T = 1);

void launch_moe_gpu0_mxfp4(
    const uint8_t* d_pool_gpu0, size_t expert_stride,
    const Gpu0RouteBuf* d_route,
    const float* d_latent,
    GpuQActBlock32* d_xq, float* d_mid, GpuQActBlock32* d_mq, float* d_y_gpu0,
    int latent_dim, int expert_hidden, float sqrelu_clamp, bool exact_mxfp4,
    cudaStream_t s, int T = 1);

void launch_moe_join_and_norm(
    const float* d_y_gpu0,
    const DispatchSlot* h_slot,
    const uint32_t* d_seq,
    bool wait_gpu1, bool wait_cpu,
    const float* d_routed_norm,
    float* d_out,
    int latent_dim, float eps,
    cudaStream_t s, int T = 1);

// MTP fusion: concat(RMSNorm(e, norm_e), RMSNorm(h, norm_h)) -> [T, 2*dim]
void launch_mtp_fuse_eh(const uint16_t* d_emb_bf16, const float* d_h,
                        const float* d_norm_e, const float* d_norm_h,
                        float* d_fused, int dim, float eps, cudaStream_t s, int T = 1);

// Argmax on GPU0 (for T=1..4 rows of [vocab_size])
void launch_argmax(const float* d_logits, int32_t* d_pick, int vocab_size, cudaStream_t s, int T = 1);

// Batched prefill (T > 4) Tensor Core GEMM & MXFP4 MoE helpers
void launch_f32_to_bf16(const float* src, __nv_bfloat16* dst, int n, cudaStream_t s);
void launch_q8s_to_bf16(const int8_t* q8, const __half* scales, __nv_bfloat16* dst, int rows, int cols, cudaStream_t s);
void launch_dense_gemm(cublasHandle_t cublas, const DenseMat& W, const float* x, float* y, int T,
                       __nv_bfloat16* d_x_bf16, __nv_bfloat16* d_w_bf16, cudaStream_t s,
                       DenseQ8Act32* d_xq_scratch = nullptr);

void launch_moe_gpu0_prefill(
    const uint8_t* d_pool_gpu0, size_t expert_stride,
    const PrefillExpertJob* d_jobs, int n_jobs,
    const int32_t* d_pair_toks, const float* d_pair_wts, int n_pairs,
    const float* d_latent, int T,
    GpuQActBlock32* d_xq, float* d_mid, GpuQActBlock32* d_mq, float* d_y_gpu0,
    int latent_dim, int expert_hidden, float sqrelu_clamp, bool exact_mxfp4,
    cudaStream_t s);

void launch_moe_add3_and_rmsnorm(
    const float* y0, const float* y1, const float* y2,
    bool has_y1, bool has_y2,
    const float* norm_w, float* out,
    int latent_dim, float eps, int T, cudaStream_t s);

// Fast Tensor-Core batched prefill helpers (GPU0 & GPU1)
void launch_router_topk_prefill(
    const float* d_logits, const float* d_biases,
    int32_t* d_topk_ids, float* d_topk_wts,
    int T, int n_experts, int topk, float routed_scale, bool bias_on_logits,
    cudaStream_t s);

void launch_mxfp4_dequant_bf16(
    const uint8_t* codes, const uint8_t* scales, __nv_bfloat16* out,
    int rows, int cols, cudaStream_t s);

// Fast FP16 Tensor-Core DSA scoring, multi-block 2-pass FP16 radix top-k, and 1-pass MQA shared-KV prefill attention
void launch_dsa_score_prefill(cublasHandle_t cublas,
                              const float* qi, const float* wi_raw, const __half* idx_k_cache,
                              __half* d_qi_f16, __half* d_dots_f16, __half* scores_f16,
                              int base_pos, int max_n_keys,
                              int dsa_heads, int dsa_head_dim, int T, cudaStream_t s);
void launch_dsa_topk_prefill(const __half* scores_f16, int32_t* sel_pos,
                             uint32_t* d_tk_hist, uint32_t* d_tk_meta,
                             int base_pos, int max_n_keys, int topk, int T, cudaStream_t s);
void launch_sdsa_attn_prefill(const float* q, const __half* k_cache, const __half* v_cache,
                              const int32_t* sel_pos, int base_pos, int dsa_topk,
                              float* attn_out, int n_heads, int head_dim, int T, cudaStream_t s);
void launch_sdsa_attn_prefill_q8(const float* q,
                                 const int8_t* k_q8, const __half* k_sc,
                                 const int8_t* v_q8, const __half* v_sc,
                                 const int32_t* sel_pos, int base_pos, int dsa_topk,
                                 float* attn_out, int n_heads, int head_dim, int T, cudaStream_t s);

void launch_mxfp4_expert_tc(
    cublasHandle_t cublas,
    const uint8_t* d_exp_raw,
    const int32_t* d_toks, const float* d_wts, int count,
    const float* d_latent, float* d_y_out,
    __nv_bfloat16* d_w_bf16, __nv_bfloat16* d_act_bf16,
    float* d_mid_f32, float* d_out_f32,
    int latent_dim, int expert_hidden, float sqrelu_clamp,
    cudaStream_t s);

} // namespace mistral5
