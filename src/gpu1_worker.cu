#include "gpu1_worker.h"
#include "cuda_util.h"
#include "kernels.h"
#include "mxfp4_dev.cuh"

#include <cooperative_groups.h>
#include <atomic>
#include <cstring>

namespace cg = cooperative_groups;

namespace mistral5 {

__global__ void gpu1_persistent_mxfp4_kernel(
    const uint8_t* __restrict__ pool,
    size_t expert_stride,
    int ld,
    int fe,
    float clamp_val,
    DispatchSlot* __restrict__ slot,
    volatile uint32_t* __restrict__ local_stop,
    int32_t* __restrict__ d_meta,
    int32_t* __restrict__ d_slots_loc,
    int32_t* __restrict__ d_toks_loc,
    float* __restrict__ d_wts_loc,
    float* __restrict__ d_x_local,
    float* __restrict__ d_y_local,
    float* __restrict__ d_mid,
    GpuQActBlock32* __restrict__ d_xq,
    GpuQActBlock32* __restrict__ d_mq,
    uint32_t start_seq)
{
    cg::grid_group grid = cg::this_grid();
    const int n_blocks = gridDim.x;
    const int n_warps_block = blockDim.x >> 5;
    const int warp_global = blockIdx.x * n_warps_block + (threadIdx.x >> 5);
    const int total_warps = n_blocks * n_warps_block;
    const int lane = threadIdx.x & 31;
    const int tid_global = blockIdx.x * blockDim.x + threadIdx.x;
    const int total_threads = n_blocks * blockDim.x;

    const size_t w1_c_bytes = (size_t)fe * (ld / 2);
    const size_t w1_s_bytes = (size_t)fe * (ld / 32);
    const size_t w2_c_bytes = (size_t)ld * (fe / 2);
    const float inv_clamp = (clamp_val > 0.0f) ? (1.0f / clamp_val) : 0.0f;

    uint32_t seq = start_seq;

    while (true) {
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            uint32_t s = seq;
            uint32_t st = 0;
            while (true) {
                st = sys_ld_u32(local_stop) | sys_ld_u32(&slot->stop_flag);
                if (st) break;
                s = sys_ld_u32(&slot->req_seq);
                if (s != seq) break;
            }
            __threadfence_system();
            d_meta[0] = (int32_t)s;
            d_meta[3] = (int32_t)st;
            if (!st) {
                int na = sys_ld_i32(&slot->n_gpu1);
                d_meta[1] = na;
                d_meta[2] = sys_ld_i32(&slot->exact_mxfp4);
                d_meta[4] = sys_ld_i32(&slot->batch_T);
                for (int a = 0; a < na; ++a) {
                    d_slots_loc[a] = sys_ld_i32(&slot->gpu1_slots[a]);
                    d_toks_loc[a]  = sys_ld_i32(&slot->gpu1_toks[a]);
                    d_wts_loc[a]   = sys_ld_f32(&slot->gpu1_wts[a]);
                }
            }
        }
        grid.sync();

        if (d_meta[3]) break;
        seq = (uint32_t)d_meta[0];
        const int na = d_meta[1];
        const int exact = d_meta[2];
        const int bT = d_meta[4];

        if (na > 0) {
            const int total_x = bT * ld;
            for (int i = tid_global; i < total_x; i += total_threads) {
                d_x_local[i] = sys_ld_f32(&slot->x_in[i]);
                d_y_local[i] = 0.0f;
            }
            grid.sync();

            if (!exact) {
                const int nb_x_per = ld / 32;
                const int nb_x = bT * nb_x_per;
                for (int b = warp_global; b < nb_x; b += total_warps) {
                    quantize_block32_warp(d_x_local + b * 32, &d_xq[b], lane);
                }
                grid.sync();

                const int total_rows1 = na * fe;
                for (int idx = warp_global; idx < total_rows1; idx += total_warps) {
                    const int a = idx / fe;
                    const int row = idx % fe;
                    const int tok = d_toks_loc[a];
                    const uint8_t* base = pool + (size_t)d_slots_loc[a] * expert_stride;
                    float dot = mxfp4_dot_dp4a_warp(
                        base + (size_t)row * (ld / 2),
                        base + w1_c_bytes + (size_t)row * (ld / 32),
                        d_xq + (size_t)tok * nb_x_per, nb_x_per, lane);
                    if (lane == 0) {
                        float v = (clamp_val > 0.0f) ? (clamp_val * tanhf(dot * inv_clamp)) : dot;
                        d_mid[(size_t)a * fe + row] = (v > 0.0f) ? (v * v) : 0.0f;
                    }
                }
                grid.sync();

                const int nb_fe = fe / 32;
                const int nb_m = na * nb_fe;
                for (int b = warp_global; b < nb_m; b += total_warps) {
                    quantize_block32_warp(d_mid + b * 32, &d_mq[b], lane);
                }
                grid.sync();

                const int total_rows2 = na * ld;
                for (int idx = warp_global; idx < total_rows2; idx += total_warps) {
                    const int a = idx / ld;
                    const int row = idx % ld;
                    const int tok = d_toks_loc[a];
                    const uint8_t* base = pool + (size_t)d_slots_loc[a] * expert_stride;
                    const uint8_t* w2c = base + w1_c_bytes + w1_s_bytes;
                    const uint8_t* w2s = w2c + w2_c_bytes;
                    float dot = mxfp4_dot_dp4a_warp(
                        w2c + (size_t)row * (fe / 2),
                        w2s + (size_t)row * (fe / 32),
                        d_mq + (size_t)a * nb_fe, nb_fe, lane);
                    if (lane == 0) atomicAdd(&d_y_local[(size_t)tok * ld + row], d_wts_loc[a] * dot);
                }
            } else {
                const int total_rows1 = na * fe;
                for (int idx = warp_global; idx < total_rows1; idx += total_warps) {
                    const int a = idx / fe;
                    const int row = idx % fe;
                    const int tok = d_toks_loc[a];
                    const uint8_t* base = pool + (size_t)d_slots_loc[a] * expert_stride;
                    float dot = mxfp4_dot_f32_warp(
                        base + (size_t)row * (ld / 2),
                        base + w1_c_bytes + (size_t)row * (ld / 32),
                        d_x_local + (size_t)tok * ld, ld / 32, lane);
                    if (lane == 0) {
                        float v = (clamp_val > 0.0f) ? (clamp_val * tanhf(dot * inv_clamp)) : dot;
                        d_mid[(size_t)a * fe + row] = (v > 0.0f) ? (v * v) : 0.0f;
                    }
                }
                grid.sync();

                const int total_rows2 = na * ld;
                for (int idx = warp_global; idx < total_rows2; idx += total_warps) {
                    const int a = idx / ld;
                    const int row = idx % ld;
                    const int tok = d_toks_loc[a];
                    const uint8_t* base = pool + (size_t)d_slots_loc[a] * expert_stride;
                    const uint8_t* w2c = base + w1_c_bytes + w1_s_bytes;
                    const uint8_t* w2s = w2c + w2_c_bytes;
                    float dot = mxfp4_dot_f32_warp(
                        w2c + (size_t)row * (fe / 2),
                        w2s + (size_t)row * (fe / 32),
                        d_mid + (size_t)a * fe, fe / 32, lane);
                    if (lane == 0) atomicAdd(&d_y_local[(size_t)tok * ld + row], d_wts_loc[a] * dot);
                }
            }
            grid.sync();
            for (int i = tid_global; i < total_x; i += total_threads) {
                slot->y_gpu1[i] = d_y_local[i];
            }
            __threadfence_system();
        }
        // Unconditional grid sync BEFORE ack so even na == 0 cannot race with slower blocks reading d_meta[]!
        grid.sync();

        if (blockIdx.x == 0 && threadIdx.x == 0) {
            slot->gpu1_ack = seq;
            __threadfence_system();
        }
    }
}

void Gpu1MoEWorker::init(int device,
                         const uint8_t* d_pool,
                         size_t expert_stride,
                         int latent_dim,
                         int expert_hidden,
                         float sqrelu_clamp,
                         DispatchSlot* slot)
{
    shutdown();
    device_        = device;
    d_pool_        = d_pool;
    expert_stride_ = expert_stride;
    ld_            = latent_dim;
    fe_            = expert_hidden;
    clamp_         = sqrelu_clamp;
    slot_          = slot;

    int prev_dev = 0;
    CUDA_CHECK(cudaGetDevice(&prev_dev));
    CUDA_CHECK(cudaSetDevice(device_));
    CUDA_CHECK(cudaStreamCreate(&stream_));
    CUDA_CHECK(cudaStreamCreate(&copy_stream_));
    for (int i = 0; i < kRingSlots; ++i) {
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_dma_[i],  cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_comp_[i], cudaEventDisableTiming));
        CUDA_CHECK(cudaMalloc(&d_exp_stage_[i], expert_stride_));
    }
    CUDA_CHECK(cudaHostAlloc((void**)&h_exp_stage_[0], expert_stride_, cudaHostAllocPortable));
    CUDA_CHECK(cudaHostAlloc((void**)&h_exp_stage_[1], expert_stride_, cudaHostAllocPortable));
    CUBLAS_CHECK(cublasCreate(&cublas_));
    CUBLAS_CHECK(cublasSetStream(cublas_, stream_));
    CUDA_CHECK(cudaMalloc(&d_mid_, (size_t)kMaxBatchTopK * fe_ * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_xq_, (size_t)kMaxBatchT * (ld_ / 32) * sizeof(GpuQActBlock32)));
    CUDA_CHECK(cudaMalloc(&d_mq_, (size_t)kMaxBatchTopK * (fe_ / 32) * sizeof(GpuQActBlock32)));
    CUDA_CHECK(cudaMalloc(&d_sync_slots_, kMaxBatchTopK * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_sync_toks_,  kMaxBatchTopK * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_meta_, 8 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_sync_wts_, kMaxBatchTopK * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sync_x_, (size_t)kMaxBatchT * ld_ * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sync_y_, (size_t)kMaxBatchT * ld_ * sizeof(float)));
    CUDA_CHECK(cudaHostAlloc((void**)&h_local_stop_, sizeof(uint32_t), cudaHostAllocMapped | cudaHostAllocPortable));
    *h_local_stop_ = 0;
    pf_stop_     = false;
    pf_has_work_ = false;
    pf_err_      = nullptr;
    pf_worker_thread_ = std::thread(&Gpu1MoEWorker::pf_thread_loop, this);
    initialized_ = true;
    CUDA_CHECK(cudaSetDevice(prev_dev));
}

void Gpu1MoEWorker::start_persistent() {
    if (!initialized_ || persistent_running_ || !slot_) return;
    int prev_dev = 0;
    CUDA_CHECK(cudaGetDevice(&prev_dev));
    CUDA_CHECK(cudaSetDevice(device_));
    *h_local_stop_ = 0;

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device_));
    int max_per_sm = 1;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_per_sm, gpu1_persistent_mxfp4_kernel, 256, 0));
    int n_blocks = prop.multiProcessorCount * std::max(1, std::min(max_per_sm, 2));
    uint32_t start_seq = slot_->req_seq;
    GpuQActBlock32* xq_ptr = (GpuQActBlock32*)d_xq_;
    GpuQActBlock32* mq_ptr = (GpuQActBlock32*)d_mq_;
    void* args[] = {
        &d_pool_, &expert_stride_, &ld_, &fe_, &clamp_,
        &slot_, &h_local_stop_, &d_meta_, &d_sync_slots_, &d_sync_toks_, &d_sync_wts_,
        &d_sync_x_, &d_sync_y_, &d_mid_, &xq_ptr, &mq_ptr, &start_seq
    };
    CUDA_CHECK(cudaLaunchCooperativeKernel((const void*)gpu1_persistent_mxfp4_kernel,
                                           dim3(n_blocks), dim3(256), args, 0, stream_));
    persistent_running_ = true;
    CUDA_CHECK(cudaSetDevice(prev_dev));
}

void Gpu1MoEWorker::stop_persistent() {
    if (!persistent_running_) return;
    *h_local_stop_ = 1;
    std::atomic_thread_fence(std::memory_order_release);
    int prev_dev = 0;
    CUDA_CHECK(cudaGetDevice(&prev_dev));
    CUDA_CHECK(cudaSetDevice(device_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    persistent_running_ = false;
    CUDA_CHECK(cudaSetDevice(prev_dev));
}

void Gpu1MoEWorker::pf_thread_loop() {
    while (true) {
        PfReq req;
        {
            std::unique_lock<std::mutex> lk(pf_mtx_);
            pf_cv_.wait(lk, [&]() { return pf_has_work_ || pf_stop_; });
            if (pf_stop_) return;
            req = pf_req_;
        }
        std::exception_ptr err;
        try {
            run_prefill_impl(req);
        } catch (...) {
            err = std::current_exception();
        }
        {
            std::lock_guard<std::mutex> lk(pf_mtx_);
            pf_err_ = err;
            pf_has_work_ = false;
        }
        pf_done_cv_.notify_one();
    }
}

void Gpu1MoEWorker::run_prefill_async(const PrefillExpertJob* h_jobs, int n_jobs,
                                      const int32_t* h_pair_toks, const float* h_pair_wts, int n_pairs,
                                      const float* h_x, float* h_y, int T, bool exact_f32,
                                      const uint8_t* h_cpu_pool,
                                      bool cpu_pool_pinned,
                                      const PrefillExpertJob* h_stream_jobs, int n_stream_jobs,
                                      const int32_t* h_stream_toks, const float* h_stream_wts,
                                      int n_stream_pairs)
{
    if (!initialized_ || (n_jobs <= 0 && n_stream_jobs <= 0)) {
        if (h_y && T > 0) std::memset(h_y, 0, (size_t)T * ld_ * sizeof(float));
        return;
    }
    {
        std::unique_lock<std::mutex> lk(pf_mtx_);
        pf_done_cv_.wait(lk, [&]() { return !pf_has_work_; });
        pf_req_ = PfReq{
            h_jobs, n_jobs, h_pair_toks, h_pair_wts, n_pairs,
            h_x, h_y, T, exact_f32, h_cpu_pool, cpu_pool_pinned,
            h_stream_jobs, n_stream_jobs, h_stream_toks, h_stream_wts, n_stream_pairs
        };
        pf_err_ = nullptr;
        pf_has_work_ = true;
    }
    pf_cv_.notify_one();
}

void Gpu1MoEWorker::run_prefill_impl(const PfReq& r)
{
    const PrefillExpertJob* h_jobs         = r.h_jobs;
    const int               n_jobs         = r.n_jobs;
    const int32_t*          h_pair_toks    = r.h_pair_toks;
    const float*            h_pair_wts     = r.h_pair_wts;
    const int               n_pairs        = r.n_pairs;
    const float*            h_x            = r.h_x;
    float*                  h_y            = r.h_y;
    const int               T              = r.T;
    const bool              exact_f32      = r.exact_f32;
    const uint8_t*          h_cpu_pool     = r.h_cpu_pool;
    const bool              cpu_pool_pinned = r.cpu_pool_pinned;
    const PrefillExpertJob* h_stream_jobs  = r.h_stream_jobs;
    const int               n_stream_jobs  = r.n_stream_jobs;
    const int32_t*          h_stream_toks  = r.h_stream_toks;
    const float*            h_stream_wts   = r.h_stream_wts;
    const int               n_stream_pairs = r.n_stream_pairs;

    CUDA_CHECK(cudaSetDevice(device_));

    const int tot_pairs = n_pairs + n_stream_pairs;
    const int max_pairs = std::max({1, tot_pairs, n_pairs, n_stream_pairs});
    if (T > pf_cap_T_) {
        if (d_pf_x_)        { cudaFree(d_pf_x_);        d_pf_x_        = nullptr; }
        if (d_pf_y_)        { cudaFree(d_pf_y_);        d_pf_y_        = nullptr; }
        if (d_pf_out_)      { cudaFree(d_pf_out_);      d_pf_out_      = nullptr; }
        if (d_pf_act_bf16_) { cudaFree(d_pf_act_bf16_); d_pf_act_bf16_ = nullptr; }
        if (d_pf_xq_)       { cudaFree(d_pf_xq_);       d_pf_xq_       = nullptr; }
        pf_cap_T_ = 0;
        CUDA_CHECK(cudaMalloc(&d_pf_x_,        (size_t)T * ld_ * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pf_y_,        (size_t)T * ld_ * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pf_out_,      (size_t)T * ld_ * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pf_act_bf16_, (size_t)T * fe_ * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_pf_xq_,       (size_t)T * (ld_ / 32) * sizeof(GpuQActBlock32)));
        if (!d_pf_w_bf16_) {
            CUDA_CHECK(cudaMalloc(&d_pf_w_bf16_, (size_t)2 * fe_ * ld_ * sizeof(__nv_bfloat16)));
        }
        pf_cap_T_ = T;
    }
    if (n_jobs > pf_cap_jobs_) {
        if (d_pf_jobs_) { cudaFree(d_pf_jobs_); d_pf_jobs_ = nullptr; }
        pf_cap_jobs_ = 0;
        CUDA_CHECK(cudaMalloc(&d_pf_jobs_, (size_t)n_jobs * sizeof(PrefillExpertJob)));
        pf_cap_jobs_ = n_jobs;
    }
    const int need_mid_rows = exact_f32 ? std::max(1, max_pairs) : std::max(1, T);
    if (need_mid_rows > pf_cap_mid_rows_) {
        if (d_pf_mid_) { cudaFree(d_pf_mid_); d_pf_mid_ = nullptr; }
        pf_cap_mid_rows_ = 0;
        CUDA_CHECK(cudaMalloc(&d_pf_mid_, (size_t)need_mid_rows * fe_ * sizeof(float)));
        pf_cap_mid_rows_ = need_mid_rows;
    }
    if (max_pairs > pf_cap_pairs_ || (exact_f32 && !d_pf_mq_)) {
        const int cap_p = std::max({1, max_pairs, pf_cap_pairs_});
        if (d_pf_toks_) { cudaFree(d_pf_toks_);     d_pf_toks_ = nullptr; }
        if (d_pf_wts_)  { cudaFree(d_pf_wts_);      d_pf_wts_  = nullptr; }
        if (h_pf_toks_) { cudaFreeHost(h_pf_toks_); h_pf_toks_ = nullptr; }
        if (h_pf_wts_)  { cudaFreeHost(h_pf_wts_);  h_pf_wts_  = nullptr; }
        if (d_pf_mq_)   { cudaFree(d_pf_mq_);       d_pf_mq_   = nullptr; }
        pf_cap_pairs_ = 0;
        CUDA_CHECK(cudaMalloc(&d_pf_toks_, (size_t)cap_p * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_pf_wts_,  (size_t)cap_p * sizeof(float)));
        CUDA_CHECK(cudaHostAlloc(&h_pf_toks_, (size_t)cap_p * sizeof(int32_t), cudaHostAllocPortable));
        CUDA_CHECK(cudaHostAlloc(&h_pf_wts_,  (size_t)cap_p * sizeof(float),   cudaHostAllocPortable));
        if (exact_f32) {
            CUDA_CHECK(cudaMalloc(&d_pf_mq_, (size_t)cap_p * (fe_ / 32) * sizeof(GpuQActBlock32)));
        }
        pf_cap_pairs_ = cap_p;
    }

    CUDA_CHECK(cudaMemcpyAsync(d_pf_x_, h_x, (size_t)T * ld_ * sizeof(float), cudaMemcpyHostToDevice, stream_));

    if (!exact_f32) {
        CUDA_CHECK(cudaMemsetAsync(d_pf_y_, 0, (size_t)T * ld_ * sizeof(float), stream_));
        const bool direct_dma = (n_stream_jobs > 0 && h_cpu_pool && cpu_pool_pinned);
        // Pack BOTH resident and streamed pair indices/weights into ONE pinned async H2D copy (zero mid-stream sync!)
        if (n_pairs > 0) {
            std::memcpy(h_pf_toks_, h_pair_toks, (size_t)n_pairs * sizeof(int32_t));
            std::memcpy(h_pf_wts_,  h_pair_wts,  (size_t)n_pairs * sizeof(float));
        }
        if (direct_dma && n_stream_pairs > 0) {
            std::memcpy(h_pf_toks_ + n_pairs, h_stream_toks, (size_t)n_stream_pairs * sizeof(int32_t));
            std::memcpy(h_pf_wts_  + n_pairs, h_stream_wts,  (size_t)n_stream_pairs * sizeof(float));
        }
        const int copy_pairs = direct_dma ? tot_pairs : n_pairs;
        if (copy_pairs > 0) {
            CUDA_CHECK(cudaMemcpyAsync(d_pf_toks_, h_pf_toks_, (size_t)copy_pairs * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
            CUDA_CHECK(cudaMemcpyAsync(d_pf_wts_,  h_pf_wts_,  (size_t)copy_pairs * sizeof(float),   cudaMemcpyHostToDevice, stream_));
        }
        if (direct_dma) {
            // Pre-fill 4-slot PCIe DMA ring while GPU1 runs resident experts!
            const int pre = std::min(kRingSlots, n_stream_jobs);
            for (int i = 0; i < pre; ++i) {
                CUDA_CHECK(cudaMemcpyAsync(
                    d_exp_stage_[i],
                    h_cpu_pool + (size_t)h_stream_jobs[i].slot * expert_stride_,
                    expert_stride_, cudaMemcpyHostToDevice, copy_stream_));
                CUDA_CHECK(cudaEventRecord(ev_dma_[i], copy_stream_));
            }
        }
        if (n_jobs > 0) {
            for (int j = 0; j < n_jobs; ++j) {
                const auto& job = h_jobs[j];
                launch_mxfp4_expert_tc(
                    cublas_,
                    d_pool_ + (size_t)job.slot * expert_stride_,
                    d_pf_toks_ + job.offset, d_pf_wts_ + job.offset, job.count,
                    d_pf_x_, d_pf_y_,
                    d_pf_w_bf16_, d_pf_act_bf16_, d_pf_mid_, d_pf_out_,
                    ld_, fe_, clamp_, stream_);
            }
        }
        if (direct_dma) {
            // Pure GPU-side 4-slot zero-copy PCIe 4.0 x16 ring: ZERO memcpy, ZERO helper thread, ZERO host sync!
            const int32_t* d_stoks = d_pf_toks_ + n_pairs;
            const float*   d_swts  = d_pf_wts_  + n_pairs;
            for (int j = 0; j < n_stream_jobs; ++j) {
                const int buf = j & (kRingSlots - 1);
                CUDA_CHECK(cudaStreamWaitEvent(stream_, ev_dma_[buf], 0));
                launch_mxfp4_expert_tc(
                    cublas_,
                    d_exp_stage_[buf],
                    d_stoks + h_stream_jobs[j].offset, d_swts + h_stream_jobs[j].offset, h_stream_jobs[j].count,
                    d_pf_x_, d_pf_y_,
                    d_pf_w_bf16_, d_pf_act_bf16_, d_pf_mid_, d_pf_out_,
                    ld_, fe_, clamp_, stream_);
                CUDA_CHECK(cudaEventRecord(ev_comp_[buf], stream_));
                const int next_j = j + kRingSlots;
                if (next_j < n_stream_jobs) {
                    CUDA_CHECK(cudaStreamWaitEvent(copy_stream_, ev_comp_[buf], 0));
                    CUDA_CHECK(cudaMemcpyAsync(
                        d_exp_stage_[buf],
                        h_cpu_pool + (size_t)h_stream_jobs[next_j].slot * expert_stride_,
                        expert_stride_, cudaMemcpyHostToDevice, copy_stream_));
                    CUDA_CHECK(cudaEventRecord(ev_dma_[buf], copy_stream_));
                }
            }
        } else if (n_stream_jobs > 0 && h_cpu_pool) {
            // Pageable fallback: staged PCIe streaming (already running on dedicated pf_worker_thread_!)
            CUDA_CHECK(cudaMemcpyAsync(d_pf_toks_, h_stream_toks, (size_t)n_stream_pairs * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
            CUDA_CHECK(cudaMemcpyAsync(d_pf_wts_,  h_stream_wts,  (size_t)n_stream_pairs * sizeof(float),   cudaMemcpyHostToDevice, stream_));
            std::memcpy(h_exp_stage_[0], h_cpu_pool + (size_t)h_stream_jobs[0].slot * expert_stride_, expert_stride_);
            CUDA_CHECK(cudaMemcpyAsync(d_exp_stage_[0], h_exp_stage_[0], expert_stride_, cudaMemcpyHostToDevice, copy_stream_));
            CUDA_CHECK(cudaEventRecord(ev_dma_[0], copy_stream_));
            for (int j = 0; j < n_stream_jobs; ++j) {
                int buf = j & 1;
                if (j + 1 < n_stream_jobs) {
                    int nb = (j + 1) & 1;
                    if (j + 1 >= 2) CUDA_CHECK(cudaEventSynchronize(ev_comp_[nb]));
                    std::memcpy(h_exp_stage_[nb], h_cpu_pool + (size_t)h_stream_jobs[j + 1].slot * expert_stride_, expert_stride_);
                    CUDA_CHECK(cudaMemcpyAsync(d_exp_stage_[nb], h_exp_stage_[nb], expert_stride_, cudaMemcpyHostToDevice, copy_stream_));
                    CUDA_CHECK(cudaEventRecord(ev_dma_[nb], copy_stream_));
                }
                CUDA_CHECK(cudaStreamWaitEvent(stream_, ev_dma_[buf], 0));
                launch_mxfp4_expert_tc(
                    cublas_,
                    d_exp_stage_[buf],
                    d_pf_toks_ + h_stream_jobs[j].offset, d_pf_wts_ + h_stream_jobs[j].offset, h_stream_jobs[j].count,
                    d_pf_x_, d_pf_y_,
                    d_pf_w_bf16_, d_pf_act_bf16_, d_pf_mid_, d_pf_out_,
                    ld_, fe_, clamp_, stream_);
                CUDA_CHECK(cudaEventRecord(ev_comp_[buf], stream_));
            }
        }
    } else {
        CUDA_CHECK(cudaMemcpyAsync(d_pf_jobs_, h_jobs, (size_t)n_jobs * sizeof(PrefillExpertJob), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(d_pf_toks_, h_pair_toks, (size_t)n_pairs * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(d_pf_wts_,  h_pair_wts,  (size_t)n_pairs * sizeof(float),   cudaMemcpyHostToDevice, stream_));
        launch_moe_gpu0_prefill(
            d_pool_, expert_stride_,
            d_pf_jobs_, n_jobs, d_pf_toks_, d_pf_wts_, n_pairs,
            d_pf_x_, T, (GpuQActBlock32*)d_pf_xq_, d_pf_mid_, (GpuQActBlock32*)d_pf_mq_, d_pf_y_,
            ld_, fe_, clamp_, exact_f32, stream_);
    }

    CUDA_CHECK(cudaMemcpyAsync(h_y, d_pf_y_, (size_t)T * ld_ * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void Gpu1MoEWorker::wait_prefill() {
    if (!initialized_) return;
    std::exception_ptr err;
    {
        std::unique_lock<std::mutex> lk(pf_mtx_);
        pf_done_cv_.wait(lk, [&]() { return !pf_has_work_; });
        err = pf_err_;
        pf_err_ = nullptr;
    }
    if (err) std::rethrow_exception(err);
}

void Gpu1MoEWorker::shutdown() {
    if (!initialized_) return;
    {
        std::lock_guard<std::mutex> lk(pf_mtx_);
        pf_stop_ = true;
    }
    pf_cv_.notify_one();
    if (pf_worker_thread_.joinable()) pf_worker_thread_.join();
    stop_persistent();
    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    cudaSetDevice(device_);
    for (int i = 0; i < kRingSlots; ++i) {
        if (ev_dma_[i])      { cudaEventDestroy(ev_dma_[i]);      ev_dma_[i] = nullptr; }
        if (ev_comp_[i])     { cudaEventDestroy(ev_comp_[i]);     ev_comp_[i] = nullptr; }
        if (d_exp_stage_[i]) { cudaFree(d_exp_stage_[i]);         d_exp_stage_[i] = nullptr; }
    }
    for (int i = 0; i < 2; ++i) {
        if (h_exp_stage_[i]) { cudaFreeHost(h_exp_stage_[i]);     h_exp_stage_[i] = nullptr; }
    }
    if (copy_stream_) { cudaStreamDestroy(copy_stream_); copy_stream_ = nullptr; }
    if (d_mid_)        cudaFree(d_mid_);
    if (d_xq_)         cudaFree(d_xq_);
    if (d_mq_)         cudaFree(d_mq_);
    if (d_sync_slots_) cudaFree(d_sync_slots_);
    if (d_sync_toks_)  cudaFree(d_sync_toks_);
    if (d_meta_)       cudaFree(d_meta_);
    if (d_sync_wts_)   cudaFree(d_sync_wts_);
    if (d_sync_x_)     cudaFree(d_sync_x_);
    if (d_sync_y_)     cudaFree(d_sync_y_);
    if (d_pf_jobs_)    cudaFree(d_pf_jobs_);
    if (d_pf_toks_)    cudaFree(d_pf_toks_);
    if (d_pf_wts_)     cudaFree(d_pf_wts_);
    if (h_pf_toks_)    cudaFreeHost(h_pf_toks_);
    if (h_pf_wts_)     cudaFreeHost(h_pf_wts_);
    if (d_pf_x_)       cudaFree(d_pf_x_);
    if (d_pf_y_)       cudaFree(d_pf_y_);
    if (d_pf_mid_)      cudaFree(d_pf_mid_);
    if (d_pf_out_)      cudaFree(d_pf_out_);
    if (d_pf_w_bf16_)   cudaFree(d_pf_w_bf16_);
    if (d_pf_act_bf16_) cudaFree(d_pf_act_bf16_);
    if (d_pf_xq_)       cudaFree(d_pf_xq_);
    if (d_pf_mq_)       cudaFree(d_pf_mq_);
    if (h_local_stop_)  cudaFreeHost((void*)h_local_stop_);
    if (cublas_)        cublasDestroy(cublas_);
    if (stream_)        cudaStreamDestroy(stream_);
    d_mid_ = nullptr; d_xq_ = nullptr; d_mq_ = nullptr;
    d_sync_slots_ = nullptr; d_sync_toks_ = nullptr; d_meta_ = nullptr; d_sync_wts_ = nullptr; d_sync_x_ = nullptr; d_sync_y_ = nullptr;
    d_pf_jobs_ = nullptr; d_pf_toks_ = nullptr; d_pf_wts_ = nullptr; h_pf_toks_ = nullptr; h_pf_wts_ = nullptr; d_pf_x_ = nullptr; d_pf_y_ = nullptr;
    d_pf_mid_ = nullptr; d_pf_out_ = nullptr; d_pf_w_bf16_ = nullptr; d_pf_act_bf16_ = nullptr; d_pf_xq_ = nullptr; d_pf_mq_ = nullptr;
    pf_cap_T_ = 0; pf_cap_jobs_ = 0; pf_cap_pairs_ = 0; pf_cap_mid_rows_ = 0;
    h_local_stop_ = nullptr; cublas_ = nullptr; stream_ = nullptr; slot_ = nullptr;
    initialized_ = false;
    cudaSetDevice(prev_dev);
}

} // namespace mistral5
