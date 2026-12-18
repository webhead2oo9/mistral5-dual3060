#pragma once

#include "moe_dispatch.h"

#include <atomic>
#include <cstdint>
#include <thread>
#include <vector>

namespace mistral5 {

// Persistent multi-thread AVX-512 (VNNI or Skylake-W AVX-512BW) worker pool for RAM-resident OCP MXFP4 experts.
class CpuMoEWorker {
public:
    CpuMoEWorker() = default;
    ~CpuMoEWorker() { shutdown(); }
    CpuMoEWorker(const CpuMoEWorker&) = delete;
    CpuMoEWorker& operator=(const CpuMoEWorker&) = delete;

    // Returns physical core count on Windows (falls back to hardware_concurrency).
    static int detect_physical_cores();

    void start(const uint8_t* ram_pool,
               size_t expert_stride,
               int latent_dim,
               int expert_hidden,
               float sqrelu_clamp,
               DispatchSlot* slot,
               int n_threads = 0,
               bool force_no_vnni = false);

    void shutdown();
    void set_watching(bool on);

    void run_sync(const int32_t* slots, const float* wts, int n_active,
                  const float* x_in, float* y_out, bool exact_f32 = false);

    // Asynchronous 16-core AVX-512 batched prefill (T up to 256) overlapped with GPU0 + GPU1!
    // Caller must call set_watching(false) before prefill and set_watching(true) after.
    void run_prefill_async(const PrefillExpertJob* jobs, int n_jobs,
                           const int32_t* pair_toks, const float* pair_wts,
                           const float* x_in, float* y_out, int T, bool exact_f32);
    void wait_prefill();

private:
    void compute_experts(int batch_T, const int32_t* slots, const int32_t* toks, const float* wts, int n_active,
                         const float* x_in, float* y_out, bool exact_f32);
    void worker_slice(int tid);
    void prefill_slice(int tid);
    void run_phase(int phase);

    const uint8_t* ram_pool_ = nullptr;
    size_t         expert_stride_ = 0;
    size_t         w1_code_bytes_ = 0;
    size_t         w1_scale_bytes_ = 0;
    size_t         w2_code_bytes_ = 0;
    size_t         w2_scale_bytes_ = 0;
    int            ld_ = 768;
    int            fe_ = 4096;
    float          clamp_ = 16.0f;
    DispatchSlot*  slot_ = nullptr;
    int            n_threads_ = 0;
    bool           use_vnni_  = false;

    std::atomic<bool>     stop_{false};
    std::atomic<bool>     watching_{false};
    std::atomic<uint64_t> job_gen_{0};
    std::atomic<int>      done_count_{0};
    std::thread           watcher_;
    std::vector<std::thread> workers_;

    int            cur_T_     = 1;
    const int32_t* cur_slots_ = nullptr;
    const int32_t* cur_toks_  = nullptr;
    const float*   cur_wts_   = nullptr;
    int            cur_n_     = 0;
    bool           cur_exact_ = false;
    const float*   cur_x_f32_ = nullptr;
    void*          cur_xq_    = nullptr;
    float*         mid_buf_   = nullptr;
    void*          mid_q_     = nullptr;
    float*         partial_out_ = nullptr;
    int            cur_phase_ = 0;

    // Async batched prefill state
    std::atomic<uint64_t> prefill_req_{0};
    std::atomic<uint64_t> prefill_ack_{0};
    std::atomic<int>      prefill_next_job_{0};
    const PrefillExpertJob* pf_jobs_ = nullptr;
    int            pf_n_jobs_ = 0;
    const int32_t* pf_toks_   = nullptr;
    const float*   pf_wts_    = nullptr;
    const float*   pf_x_      = nullptr;
    float*         pf_y_      = nullptr;
    int            pf_T_      = 0;
    bool           pf_exact_  = false;
    void*          pf_xq_     = nullptr;
    size_t         pf_xq_cap_ = 0;
    float*         pf_partial_ = nullptr;
    size_t         pf_partial_cap_ = 0;
};

} // namespace mistral5
