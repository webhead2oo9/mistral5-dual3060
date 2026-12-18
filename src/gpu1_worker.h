#pragma once

#include "moe_dispatch.h"

#include <atomic>
#include <condition_variable>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <exception>
#include <mutex>
#include <thread>

namespace mistral5 {

// Persistent CUDA worker running on GPU 1 (RTX 3060) that polls DispatchSlot in mapped pinned RAM
// and executes GPU1-resident OCP MXFP4 experts in parallel with GPU0 (4090) and CPU (7950X3D).
class Gpu1MoEWorker {
public:
    Gpu1MoEWorker() = default;
    ~Gpu1MoEWorker() { shutdown(); }
    Gpu1MoEWorker(const Gpu1MoEWorker&) = delete;
    Gpu1MoEWorker& operator=(const Gpu1MoEWorker&) = delete;

    void init(int device,
              const uint8_t* d_pool,
              size_t expert_stride,
              int latent_dim,
              int expert_hidden,
              float sqrelu_clamp,
              DispatchSlot* slot);

    void start_persistent();
    void stop_persistent();

    // Asynchronous batched prefill on GPU1 (resident + optional PCIe-streamed cold DDR5 experts!)
    void run_prefill_async(const PrefillExpertJob* h_jobs, int n_jobs,
                           const int32_t* h_pair_toks, const float* h_pair_wts, int n_pairs,
                           const float* h_x, float* h_y, int T, bool exact_f32,
                           const uint8_t* h_cpu_pool = nullptr,
                           bool cpu_pool_pinned = false,
                           const PrefillExpertJob* h_stream_jobs = nullptr, int n_stream_jobs = 0,
                           const int32_t* h_stream_toks = nullptr, const float* h_stream_wts = nullptr,
                           int n_stream_pairs = 0);
    void wait_prefill();

    void shutdown();
    bool is_persistent() const { return persistent_running_; }

private:
    int            device_ = 1;
    const uint8_t* d_pool_ = nullptr;
    size_t         expert_stride_ = 0;
    int            ld_ = 768;
    int            fe_ = 4096;
    float          clamp_ = 16.0f;
    DispatchSlot*  slot_ = nullptr;

    cudaStream_t   stream_ = nullptr;
    cublasHandle_t cublas_ = nullptr;
    float*         d_mid_  = nullptr;
    void*          d_xq_   = nullptr;
    void*          d_mq_   = nullptr;
    int32_t*       d_sync_slots_ = nullptr;
    int32_t*       d_sync_toks_  = nullptr;
    int32_t*       d_meta_       = nullptr;
    float*         d_sync_wts_   = nullptr;
    float*         d_sync_x_     = nullptr;
    float*         d_sync_y_     = nullptr;
    volatile uint32_t* h_local_stop_ = nullptr;
    bool           persistent_running_ = false;
    bool           initialized_ = false;

    // Lazily allocated prefill scratch on GPU1
    PrefillExpertJob* d_pf_jobs_ = nullptr;
    int32_t*          d_pf_toks_ = nullptr;
    float*            d_pf_wts_  = nullptr;
    int32_t*          h_pf_toks_ = nullptr;
    float*            h_pf_wts_  = nullptr;
    float*            d_pf_x_    = nullptr;
    float*            d_pf_y_    = nullptr;
    float*            d_pf_mid_  = nullptr;
    float*            d_pf_out_  = nullptr;
    __nv_bfloat16*    d_pf_w_bf16_   = nullptr;
    __nv_bfloat16*    d_pf_act_bf16_ = nullptr;
    void*             d_pf_xq_   = nullptr;
    void*             d_pf_mq_   = nullptr;
    int               pf_cap_T_        = 0;
    int               pf_cap_jobs_     = 0;
    int               pf_cap_pairs_    = 0;
    int               pf_cap_mid_rows_ = 0;

    // 4-slot PCIe 4.0 x16 cold-expert streaming ring on GPU1
    static constexpr int kRingSlots = 4;
    cudaStream_t      copy_stream_     = nullptr;
    cudaEvent_t       ev_dma_[kRingSlots]  = {nullptr, nullptr, nullptr, nullptr};
    cudaEvent_t       ev_comp_[kRingSlots] = {nullptr, nullptr, nullptr, nullptr};
    uint8_t*          d_exp_stage_[kRingSlots] = {nullptr, nullptr, nullptr, nullptr};
    uint8_t*          h_exp_stage_[2]  = {nullptr, nullptr};
    // Persistent host submission thread so GPU1's ~1,200 WDDM launches NEVER stall GPU0's main thread!
    struct PfReq {
        const PrefillExpertJob* h_jobs = nullptr;
        int n_jobs = 0;
        const int32_t* h_pair_toks = nullptr;
        const float*   h_pair_wts  = nullptr;
        int n_pairs = 0;
        const float* h_x = nullptr;
        float*       h_y = nullptr;
        int T = 0;
        bool exact_f32 = false;
        const uint8_t* h_cpu_pool = nullptr;
        bool cpu_pool_pinned = false;
        const PrefillExpertJob* h_stream_jobs = nullptr;
        int n_stream_jobs = 0;
        const int32_t* h_stream_toks = nullptr;
        const float*   h_stream_wts  = nullptr;
        int n_stream_pairs = 0;
    };
    void run_prefill_impl(const PfReq& r);
    void pf_thread_loop();

    std::mutex              pf_mtx_;
    std::condition_variable pf_cv_;
    std::condition_variable pf_done_cv_;
    PfReq                   pf_req_{};
    bool                    pf_has_work_ = false;
    bool                    pf_stop_     = false;
    std::exception_ptr      pf_err_{};
    std::thread             pf_worker_thread_;
};

} // namespace mistral5
