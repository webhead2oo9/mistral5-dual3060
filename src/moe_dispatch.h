#pragma once

#include <cstdint>

namespace mistral5 {

static constexpr int kMaxLatent    = 1024; // Nano = 768, mini = 128
static constexpr int kMaxTopK      = 16;   // Nano = 10,  mini = 4
static constexpr int kMaxVerifyT   = 4;    // up to K=3 drafts + 1 accepted token = 4 tokens/verify
static constexpr int kMaxSlots     = 8;    // up to 8 concurrent continuous-batching slots
static constexpr int kMaxBatchT    = 8;    // max batched tokens in one 3-way dispatch roundtrip
static constexpr int kMaxBatchTopK = kMaxBatchT * kMaxTopK; // 128 slots max across B tokens

enum ExpertDevice : int8_t {
    kDevGpu0 = 0, // RTX 4090
    kDevGpu1 = 1, // RTX 3060
    kDevCpu  = 2, // Host DDR5 (7950X3D AVX-512)
};

struct ExpertLoc {
    int32_t dev;  // ExpertDevice
    int32_t slot; // index into that device's contiguous MXFP4 expert pool
};

// Shared mapped pinned-memory slot visible to GPU0 (4090), GPU1 (3060), and CPU (7950X3D).
// Supports T=1 single-token decode, T=2..4 MTP verify, and B=1..kMaxBatchT continuous batching in ONE roundtrip!
struct alignas(64) DispatchSlot {
    volatile uint32_t req_seq;
    volatile uint32_t cpu_ack;
    volatile uint32_t gpu1_ack;
    volatile uint32_t stop_flag;

    int32_t batch_T;       // 1..kMaxBatchT
    int32_t n_cpu;
    int32_t n_gpu1;
    int32_t latent_dim;
    int32_t expert_hidden;
    float   sqrelu_clamp;
    int32_t exact_mxfp4;   // 0 = fast VNNI/DP4A, 1 = exact F32-act FMA
    int32_t pad0;

    int32_t cpu_slots[kMaxBatchTopK];
    int32_t cpu_toks[kMaxBatchTopK];
    float   cpu_wts[kMaxBatchTopK];

    int32_t gpu1_slots[kMaxBatchTopK];
    int32_t gpu1_toks[kMaxBatchTopK];
    float   gpu1_wts[kMaxBatchTopK];

    alignas(64) float x_in[kMaxBatchT * kMaxLatent];
    alignas(64) float y_cpu[kMaxBatchT * kMaxLatent];
    alignas(64) float y_gpu1[kMaxBatchT * kMaxLatent];
};

// GPU0-local routing result for GPU0-resident experts of the current layer (T=1..kMaxBatchT)
struct Gpu0RouteBuf {
    int32_t batch_T;
    int32_t n_gpu0;
    int32_t gpu0_slots[kMaxBatchTopK];
    int32_t gpu0_toks[kMaxBatchTopK];
    float   gpu0_wts[kMaxBatchTopK];
};

// Batched prefill (T up to 256): one unique expert job pointing to a contiguous slice of (tok, wt) pairs
struct PrefillExpertJob {
    int32_t slot;   // physical expert slot in that device's MXFP4 pool
    int32_t offset; // start index into pair_toks[] / pair_wts[] / mid[]
    int32_t count;  // number of tokens routed to this expert
};

} // namespace mistral5
