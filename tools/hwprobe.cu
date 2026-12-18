// Phase 0 GPU + WDDM sync microbenchmark for Mistral 5 Nano on RTX 4090 + RTX 3060 + 7950X3D
#include <cuda_runtime.h>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

extern "C" void run_cpu_mxfp4_bench();

#define CK(call) do { \
    cudaError_t e = (call); \
    if (e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); \
        exit(1); \
    } \
} while (0)

static constexpr int LD = 768;
static constexpr int FE = 4096;
static constexpr int W1_CODE_BYTES = FE * (LD / 2);
static constexpr int W1_SCALE_BYTES = FE * (LD / 32);
static constexpr int W2_CODE_BYTES = LD * (FE / 2);
static constexpr int W2_SCALE_BYTES = LD * (FE / 32);
static constexpr size_t EXPERT_BYTES =
    W1_CODE_BYTES + W1_SCALE_BYTES + W2_CODE_BYTES + W2_SCALE_BYTES;

// Register-only E2M1 -> int8*2 LUT (no __constant__ bank conflicts!):
// Low 8 entries  (0..7):  {0, 1, 2, 3, 4, 6, 8, 12} -> packed in two 32-bit regs (0x03020100, 0x0C080604)
// High 8 entries (8..15): {0,-1,-2,-3,-4,-6,-8,-12} -> negate if bit3 set!
// Even faster: decode 4 nibbles -> 4 packed int8s in 1 uint32 and dot with 4 int8 activations via __dp4a!
__device__ __forceinline__ int8_t e2m1_x2_i8(uint32_t nib) {
    // nib in 0..15; bit3 = sign, bits0..2 = mag
    uint32_t mag = nib & 7u;
    // mag 0..7 -> {0,1,2,3,4,6,8,12} using __byte_perm on two compile-time constants
    uint32_t lut = (mag < 4u) ? 0x03020100u : 0x0C080604u;
    int32_t val = (int32_t)((lut >> ((mag & 3u) * 8u)) & 0xFFu);
    return (nib & 8u) ? (int8_t)(-val) : (int8_t)val;
}

// Even faster: decode 4 nibbles (packed in low 16 bits or 2 bytes) directly to 4 packed signed int8s in a uint32!
__device__ __forceinline__ int32_t decode_4nib_even_i8(uint32_t word) {
    // word has 4 bytes [b0, b1, b2, b3]; extract low nibbles of each byte -> 4 signed int8s
    uint32_t n0 = (word >>  0) & 0xFu;
    uint32_t n1 = (word >>  8) & 0xFu;
    uint32_t n2 = (word >> 16) & 0xFu;
    uint32_t n3 = (word >> 24) & 0xFu;
    auto dec = [](uint32_t n) -> uint32_t {
        uint32_t m = n & 7u;
        int32_t v = (int32_t)(((m < 4u ? 0x03020100u : 0x0C080604u) >> ((m & 3u) * 8u)) & 0xFFu);
        return (uint32_t)((n & 8u ? -v : v) & 0xFF);
    };
    return (int32_t)(dec(n0) | (dec(n1) << 8) | (dec(n2) << 16) | (dec(n3) << 24));
}

__device__ __forceinline__ int32_t decode_4nib_odd_i8(uint32_t word) {
    return decode_4nib_even_i8(word >> 4);
}

__device__ __forceinline__ float ue8m0_scale(uint8_t e8) {
    return (e8 == 0) ? 5.877471754111438e-39f : __uint_as_float((uint32_t)e8 << 23);
}

// Fast DP4A MXFP4 W1 kernel: x is pre-quantized to block-32 (even[4x i32], odd[4x i32], scale) in shared mem!
// 1 warp per output row, 4 warps/block -> 128 threads/block.
// W1: [FE=4096, LD=768] -> 24 blocks of 32 -> lanes 0..23 each read 1 uint4 (16B) + 1 scale byte.
struct GpuQActBlock32 {
    int32_t even[4]; // 16 int8s
    int32_t odd[4];  // 16 int8s
    float scale;     // 0.5f * (amax / 127.0f)
};

__global__ void mxfp4_w1_sqrelu_kernel(
    const uint8_t* __restrict__ pool,
    const int* __restrict__ expert_ids,
    const GpuQActBlock32* __restrict__ xq,
    float* __restrict__ mid_out)
{
    __shared__ GpuQActBlock32 s_xq[24];
    if (threadIdx.x < 24) s_xq[threadIdx.x] = xq[threadIdx.x];
    __syncthreads();

    const int a = blockIdx.y;
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= FE) return;

    const int e = expert_ids[a];
    const uint8_t* base = pool + (size_t)e * EXPERT_BYTES;
    const uint8_t* w1_codes  = base + (size_t)row * (LD / 2);
    const uint8_t* w1_scales = base + W1_CODE_BYTES + (size_t)row * (LD / 32);

    float acc = 0.0f;
    if (lane < 24) {
        uint4 v = reinterpret_cast<const uint4*>(w1_codes)[lane];
        float sc = ue8m0_scale(w1_scales[lane]) * s_xq[lane].scale;
        int32_t dot = 0;
        dot = __dp4a(decode_4nib_even_i8(v.x), s_xq[lane].even[0], dot);
        dot = __dp4a(decode_4nib_odd_i8(v.x),  s_xq[lane].odd[0],  dot);
        dot = __dp4a(decode_4nib_even_i8(v.y), s_xq[lane].even[1], dot);
        dot = __dp4a(decode_4nib_odd_i8(v.y),  s_xq[lane].odd[1],  dot);
        dot = __dp4a(decode_4nib_even_i8(v.z), s_xq[lane].even[2], dot);
        dot = __dp4a(decode_4nib_odd_i8(v.z),  s_xq[lane].odd[2],  dot);
        dot = __dp4a(decode_4nib_even_i8(v.w), s_xq[lane].even[3], dot);
        dot = __dp4a(decode_4nib_odd_i8(v.w),  s_xq[lane].odd[3],  dot);
        acc = (float)dot * sc;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) {
        float v = 16.0f * tanhf(acc * (1.0f / 16.0f));
        mid_out[(size_t)a * FE + row] = (v > 0.0f) ? (v * v) : 0.0f;
    }
}

__global__ void mxfp4_w2_accum_kernel(
    const uint8_t* __restrict__ pool,
    const int* __restrict__ expert_ids,
    const float* __restrict__ expert_wts,
    int n_active,
    const GpuQActBlock32* __restrict__ mid_q,
    float* __restrict__ y_out)
{
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= LD) return;

    float total = 0.0f;
    for (int a = 0; a < n_active; ++a) {
        const int e = expert_ids[a];
        const uint8_t* base = pool + (size_t)e * EXPERT_BYTES;
        const uint8_t* w2_codes  = base + W1_CODE_BYTES + W1_SCALE_BYTES + (size_t)row * (FE / 2);
        const uint8_t* w2_scales = base + W1_CODE_BYTES + W1_SCALE_BYTES + W2_CODE_BYTES + (size_t)row * (FE / 32);
        const GpuQActBlock32* mq = mid_q + (size_t)a * (FE / 32);

        float acc = 0.0f;
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            int blk = it * 32 + lane;
            uint4 v = reinterpret_cast<const uint4*>(w2_codes)[blk];
            float sc = ue8m0_scale(w2_scales[blk]) * mq[blk].scale;
            int32_t dot = 0;
            dot = __dp4a(decode_4nib_even_i8(v.x), mq[blk].even[0], dot);
            dot = __dp4a(decode_4nib_odd_i8(v.x),  mq[blk].odd[0],  dot);
            dot = __dp4a(decode_4nib_even_i8(v.y), mq[blk].even[1], dot);
            dot = __dp4a(decode_4nib_odd_i8(v.y),  mq[blk].odd[1],  dot);
            dot = __dp4a(decode_4nib_even_i8(v.z), mq[blk].even[2], dot);
            dot = __dp4a(decode_4nib_odd_i8(v.z),  mq[blk].odd[2],  dot);
            dot = __dp4a(decode_4nib_even_i8(v.w), mq[blk].even[3], dot);
            dot = __dp4a(decode_4nib_odd_i8(v.w),  mq[blk].odd[3],  dot);
            acc += (float)dot * sc;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
        if (lane == 0) total += expert_wts[a] * acc;
    }
    if (lane == 0) y_out[row] = total;
}

static void run_gpu_mxfp4_bench(int dev) {
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, dev));
    CK(cudaSetDevice(dev));
    printf("\n=== 2. GPU %d (%s, sm_%d%d) DP4A MXFP4 Expert Benchmark ===\n",
           dev, prop.name, prop.major, prop.minor);

    constexpr int POOL_EXPERTS = 512; // 1.594 GiB (exceeds L2 by >20x)
    const size_t pool_bytes = (size_t)POOL_EXPERTS * EXPERT_BYTES;
    uint8_t* d_pool = nullptr;
    CK(cudaMalloc(&d_pool, pool_bytes));
    CK(cudaMemset(d_pool, 0x7A, pool_bytes));

    GpuQActBlock32 *d_xq = nullptr, *d_mq = nullptr;
    float *d_mid = nullptr, *d_y = nullptr, *d_wts = nullptr;
    int* d_ids = nullptr;
    CK(cudaMalloc(&d_xq, (LD / 32) * sizeof(GpuQActBlock32)));
    CK(cudaMalloc(&d_mq, 16 * (FE / 32) * sizeof(GpuQActBlock32)));
    CK(cudaMalloc(&d_mid, 16 * FE * sizeof(float)));
    CK(cudaMalloc(&d_y, LD * sizeof(float)));
    CK(cudaMalloc(&d_ids, 16 * sizeof(int)));
    CK(cudaMalloc(&d_wts, 16 * sizeof(float)));
    CK(cudaMemset(d_xq, 0x11, (LD / 32) * sizeof(GpuQActBlock32)));
    CK(cudaMemset(d_mq, 0x11, 16 * (FE / 32) * sizeof(GpuQActBlock32)));

    std::vector<float> h_wts(16, 0.316f);
    CK(cudaMemcpy(d_wts, h_wts.data(), 16 * sizeof(float), cudaMemcpyHostToDevice));

    cudaEvent_t ev0, ev1;
    CK(cudaEventCreate(&ev0));
    CK(cudaEventCreate(&ev1));

    for (int na : {1, 2, 4, 6, 8, 10}) {
        std::vector<int> h_ids(na);
        for (int k = 0; k < na; ++k) h_ids[k] = (k * 47) % POOL_EXPERTS;
        CK(cudaMemcpy(d_ids, h_ids.data(), na * sizeof(int), cudaMemcpyHostToDevice));

        dim3 g1(FE / 4, na);
        dim3 g2(LD / 4, 1);
        for (int w = 0; w < 20; ++w) {
            mxfp4_w1_sqrelu_kernel<<<g1, 128>>>(d_pool, d_ids, d_xq, d_mid);
            mxfp4_w2_accum_kernel<<<g2, 128>>>(d_pool, d_ids, d_wts, na, d_mq, d_y);
        }
        CK(cudaDeviceSynchronize());

        const int iters = 200;
        CK(cudaEventRecord(ev0));
        for (int it = 0; it < iters; ++it) {
            mxfp4_w1_sqrelu_kernel<<<g1, 128>>>(d_pool, d_ids, d_xq, d_mid);
            mxfp4_w2_accum_kernel<<<g2, 128>>>(d_pool, d_ids, d_wts, na, d_mq, d_y);
        }
        CK(cudaEventRecord(ev1));
        CK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CK(cudaEventElapsedTime(&ms, ev0, ev1));
        double us = (ms * 1000.0) / iters;
        double bytes = (double)na * EXPERT_BYTES;
        double gbps = (bytes / 1e9) / (us / 1e6);
        printf("  %2d experts (%5.2f MiB): %6.1f us  | %6.1f GB/s  | x28 layers = %5.2f ms\n",
               na, bytes / (1024.0 * 1024.0), us, gbps, us * 28.0 / 1000.0);
    }

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaFree(d_pool); cudaFree(d_xq); cudaFree(d_mq); cudaFree(d_mid); cudaFree(d_y); cudaFree(d_ids); cudaFree(d_wts);
}

// Mapped pinned-memory zero-overhead spin sync between GPU0 -> CPU -> GPU0 and GPU0 -> GPU1 -> GPU0
struct alignas(64) SyncSlot {
    volatile uint32_t req_seq;
    volatile uint32_t cpu_ack;
    volatile uint32_t gpu1_ack;
    uint32_t pad[13];
    float x_in[LD];
    float y_cpu[LD];
    float y_gpu1[LD];
};

__global__ void gpu0_send_and_wait_kernel(SyncSlot* slot, uint32_t seq, int wait_cpu, int wait_gpu1, float* out) {
    int tid = threadIdx.x;
    for (int i = tid; i < LD; i += blockDim.x) {
        slot->x_in[i] = (float)i * 0.001f + (float)seq;
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        slot->req_seq = seq;
        __threadfence_system();
        if (wait_cpu) {
            while (slot->cpu_ack < seq) {}
        }
        if (wait_gpu1) {
            while (slot->gpu1_ack < seq) {}
        }
        __threadfence_system();
    }
    __syncthreads();
    for (int i = tid; i < LD; i += blockDim.x) {
        float s = 0.0f;
        if (wait_cpu)  s += slot->y_cpu[i];
        if (wait_gpu1) s += slot->y_gpu1[i];
        out[i] = s;
    }
}

__global__ void gpu1_responder_kernel(SyncSlot* slot, uint32_t n_iters) {
    int tid = threadIdx.x;
    for (uint32_t seq = 1; seq <= n_iters; ++seq) {
        if (tid == 0) {
            while (slot->req_seq < seq) {}
            __threadfence_system();
        }
        __syncthreads();
        for (int i = tid; i < LD; i += blockDim.x) {
            slot->y_gpu1[i] = slot->x_in[i] * 0.5f;
        }
        __syncthreads();
        if (tid == 0) {
            __threadfence_system();
            slot->gpu1_ack = seq;
            __threadfence_system();
        }
    }
}

static void run_sync_bench() {
    printf("\n=== 3. WDDM Mapped-Pinned Spin-Sync Roundtrip (3 KB in + 3 KB out) ===\n");
    CK(cudaSetDevice(0));
    SyncSlot* slot = nullptr;
    CK(cudaHostAlloc(&slot, sizeof(SyncSlot), cudaHostAllocMapped | cudaHostAllocPortable));
    memset((void*)slot, 0, sizeof(SyncSlot));

    float* d_out = nullptr;
    CK(cudaMalloc(&d_out, LD * sizeof(float)));

    // 3a. GPU0 <-> CPU roundtrip
    {
        constexpr uint32_t N = 500;
        std::atomic<bool> ready{false};
        std::thread cpu_th([&]() {
            SetThreadAffinityMask(GetCurrentThread(), 1ULL << 2);
            ready.store(true, std::memory_order_release);
            for (uint32_t seq = 1; seq <= N; ++seq) {
                while (slot->req_seq < seq) { _mm_pause(); }
                std::atomic_thread_fence(std::memory_order_acquire);
                for (int i = 0; i < LD; ++i) slot->y_cpu[i] = slot->x_in[i] * 0.25f;
                std::atomic_thread_fence(std::memory_order_release);
                slot->cpu_ack = seq;
            }
        });
        while (!ready.load(std::memory_order_acquire)) {}

        auto t0 = std::chrono::high_resolution_clock::now();
        for (uint32_t seq = 1; seq <= N; ++seq) {
            gpu0_send_and_wait_kernel<<<1, 256>>>(slot, seq, 1, 0, d_out);
        }
        CK(cudaDeviceSynchronize());
        auto t1 = std::chrono::high_resolution_clock::now();
        cpu_th.join();
        double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / N;
        printf("  4090 <-> CPU  (3KB+3KB pinned flag): %6.2f us/layer  | x28 layers = %5.2f ms\n",
               us, us * 28.0 / 1000.0);
    }

    // 3b. GPU0 <-> GPU1 persistent kernel roundtrip (no WDDM submission overhead!)
    int dev_count = 0;
    CK(cudaGetDeviceCount(&dev_count));
    if (dev_count >= 2) {
        memset((void*)slot, 0, sizeof(SyncSlot));
        constexpr uint32_t N = 500;
        cudaStream_t s0, s1;
        CK(cudaSetDevice(0)); CK(cudaStreamCreate(&s0));
        CK(cudaSetDevice(1)); CK(cudaStreamCreate(&s1));
        gpu1_responder_kernel<<<1, 256, 0, s1>>>(slot, N);
        CK(cudaSetDevice(0));

        auto t0 = std::chrono::high_resolution_clock::now();
        for (uint32_t seq = 1; seq <= N; ++seq) {
            gpu0_send_and_wait_kernel<<<1, 256, 0, s0>>>(slot, seq, 0, 1, d_out);
        }
        CK(cudaStreamSynchronize(s0));
        CK(cudaSetDevice(1));
        CK(cudaStreamSynchronize(s1));
        auto t1 = std::chrono::high_resolution_clock::now();
        double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / N;
        printf("  4090 <-> 3060 (3KB+3KB persistent):  %6.2f us/layer  | x28 layers = %5.2f ms\n",
               us, us * 28.0 / 1000.0);
        cudaStreamDestroy(s1);
        CK(cudaSetDevice(0));
        cudaStreamDestroy(s0);
    }

    cudaFree(d_out);
    cudaFreeHost(slot);
}

int main() {
    run_cpu_mxfp4_bench();
    int n_dev = 0;
    CK(cudaGetDeviceCount(&n_dev));
    for (int d = 0; d < n_dev; ++d) run_gpu_mxfp4_bench(d);
    run_sync_bench();
    return 0;
}
