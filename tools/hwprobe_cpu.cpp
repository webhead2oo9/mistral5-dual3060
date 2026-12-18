// Phase 0 CPU microbenchmark: 7950X3D AVX-512 MXFP4 expert matvec (w1 [4096,768] -> sqrelu -> w2 [768,4096])
// Native Mistral OCP MXFP4 layout: codes[out, in/2] U8 (lo=even, hi=odd), scales[out, in/32] U8 (UE8M0).
#include <immintrin.h>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

static constexpr int LD = 768;
static constexpr int FE = 4096;
static constexpr int W1_CODE_BYTES = FE * (LD / 2);     // 1,572,864
static constexpr int W1_SCALE_BYTES = FE * (LD / 32);   //    98,304
static constexpr int W2_CODE_BYTES = LD * (FE / 2);     // 1,572,864
static constexpr int W2_SCALE_BYTES = LD * (FE / 32);   //    98,304
static constexpr size_t EXPERT_BYTES =
    W1_CODE_BYTES + W1_SCALE_BYTES + W2_CODE_BYTES + W2_SCALE_BYTES; // 3,342,336 B (3.1875 MiB)

struct CpuExpert {
    const uint8_t* w1_codes;
    const uint8_t* w1_scales;
    const uint8_t* w2_codes;
    const uint8_t* w2_scales;
};

// Signed int8 LUT for FP4 E2M1 * 2 (exact integers: -12..+12)
// indices 0..7:  0, 1, 2, 3, 4, 6, 8, 12
// indices 8..15: 0,-1,-2,-3,-4,-6,-8,-12
alignas(64) static const int8_t E2M1_I8_LUT[64] = {
    0, 1, 2, 3, 4, 6, 8, 12,  0, -1, -2, -3, -4, -6, -8, -12,
    0, 1, 2, 3, 4, 6, 8, 12,  0, -1, -2, -3, -4, -6, -8, -12,
    0, 1, 2, 3, 4, 6, 8, 12,  0, -1, -2, -3, -4, -6, -8, -12,
    0, 1, 2, 3, 4, 6, 8, 12,  0, -1, -2, -3, -4, -6, -8, -12,
};

// Quantize F32 vector x[len] (multiple of 32) into per-block-32 int8 + f32 scale.
// Also pack interleaved even/odd so we match OCP adjacent nibbles with ZERO shuffle!
// Wait: OCP byte j has lo = elem[2j], hi = elem[2j+1].
// If we pre-deinterleave x_q into x_even[16] and x_odd[16] per 32-element block:
// then loading 16 bytes of codes gives 16 lo nibbles (even) and 16 hi nibbles (odd) directly!
struct QActBlock32 {
    int8_t even[16];
    int8_t odd[16];
    float scale; // x_real ~= x_q * scale; combined with E2M1*2 -> multiply by (0.5f * scale * e8_scale)
};

static inline void quantize_act_blocks(const float* __restrict x, int len, QActBlock32* __restrict out) {
    const int nb = len / 32;
    for (int b = 0; b < nb; ++b) {
        const float* xb = x + b * 32;
        __m512 v0 = _mm512_loadu_ps(xb);
        __m512 v1 = _mm512_loadu_ps(xb + 16);
        __m512 a0 = _mm512_abs_ps(v0);
        __m512 a1 = _mm512_abs_ps(v1);
        float amax = _mm512_reduce_max_ps(_mm512_max_ps(a0, a1));
        float scale = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
        float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        out[b].scale = 0.5f * scale; // fold the 0.5 from E2M1*2 here
        for (int j = 0; j < 16; ++j) {
            int ve = (int)lrintf(xb[2 * j] * inv);
            int vo = (int)lrintf(xb[2 * j + 1] * inv);
            if (ve > 127) ve = 127; else if (ve < -127) ve = -127;
            if (vo > 127) vo = 127; else if (vo < -127) vo = -127;
            out[b].even[j] = (int8_t)ve;
            out[b].odd[j]  = (int8_t)vo;
        }
    }
}

static inline float ue8m0_to_f32(uint8_t e8) {
    if (e8 == 0) return 5.877471754111438e-39f; // 2^-127
    uint32_t bits = (uint32_t)e8 << 23;
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

// Compute dot(row_mxfp4, qact) over nb blocks of 32 (nb must be even, e.g. 24 for LD=768, 128 for FE=4096)
// Processes 4 blocks (128 weights = 64 code bytes) per AVX-512 iteration using vpshufb + vpmaddubsw/vpdpbusd!
// Note: vpdpbusd takes (u8, i8); since E2M1_I8 is signed [-12..12], we shift E2M1 by +12 -> u8 [0..24]
// and subtract 12 * sum(x_q) per block! Even cleaner: use _mm512_maddubs_epi16(u8_w, i8_x) + _mm512_madd_epi16!
// Let's precompute bias_sum = 12 * sum(x_q_32) per block so u8_w = E2M1_I8 + 12 in [0..24] works with VNNI!
alignas(64) static const uint8_t E2M1_U8_BIAS12[64] = {
    12, 13, 14, 15, 16, 18, 20, 24,  12, 11, 10, 9, 8, 6, 4, 0,
    12, 13, 14, 15, 16, 18, 20, 24,  12, 11, 10, 9, 8, 6, 4, 0,
    12, 13, 14, 15, 16, 18, 20, 24,  12, 11, 10, 9, 8, 6, 4, 0,
    12, 13, 14, 15, 16, 18, 20, 24,  12, 11, 10, 9, 8, 6, 4, 0,
};

struct QActPacked4 {
    // 4 consecutive blocks of 32 = 128 elements packed for a single 512-bit load:
    // even[64] = [b0.even[0..15], b1.even[0..15], b2.even[0..15], b3.even[0..15]]
    // odd[64]  = [b0.odd[0..15],  b1.odd[0..15],  b2.odd[0..15],  b3.odd[0..15]]
    alignas(64) int8_t even[64];
    alignas(64) int8_t odd[64];
    alignas(16) float scale[4];
    alignas(16) int32_t bias12[4]; // 12 * sum(all 32 x_q in block)
};

static inline void quantize_act_packed4(const float* __restrict x, int len, QActPacked4* __restrict out) {
    const int ng = len / 128;
    for (int g = 0; g < ng; ++g) {
        for (int k = 0; k < 4; ++k) {
            const float* xb = x + (g * 4 + k) * 32;
            __m512 v0 = _mm512_loadu_ps(xb);
            __m512 v1 = _mm512_loadu_ps(xb + 16);
            float amax = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_abs_ps(v0), _mm512_abs_ps(v1)));
            float scale = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
            float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            out[g].scale[k] = 0.5f * scale;
            int32_t sum_q = 0;
            for (int j = 0; j < 16; ++j) {
                int ve = (int)lrintf(xb[2 * j] * inv);
                int vo = (int)lrintf(xb[2 * j + 1] * inv);
                if (ve > 127) ve = 127; else if (ve < -127) ve = -127;
                if (vo > 127) vo = 127; else if (vo < -127) vo = -127;
                out[g].even[k * 16 + j] = (int8_t)ve;
                out[g].odd[k * 16 + j]  = (int8_t)vo;
                sum_q += ve + vo;
            }
            out[g].bias12[k] = 12 * sum_q;
        }
    }
}

// Fast AVX-512 VNNI row dot product for 4 rows at once (amortizes loading x_q!)
static inline void mxfp4_matvec_4rows_vnni(
    const uint8_t* __restrict codes,
    const uint8_t* __restrict scales,
    const QActPacked4* __restrict xq,
    int in_dim,
    int row0,
    float* __restrict out4)
{
    const int ng = in_dim / 128;
    const size_t code_stride = (size_t)(in_dim / 2);
    const size_t scale_stride = (size_t)(in_dim / 32);

    const __m512i lut = _mm512_load_si512(E2M1_U8_BIAS12);
    const __m512i mask_lo = _mm512_set1_epi8(0x0F);

    const uint8_t* c0 = codes + (size_t)(row0 + 0) * code_stride;
    const uint8_t* c1 = codes + (size_t)(row0 + 1) * code_stride;
    const uint8_t* c2 = codes + (size_t)(row0 + 2) * code_stride;
    const uint8_t* c3 = codes + (size_t)(row0 + 3) * code_stride;

    const uint8_t* s0 = scales + (size_t)(row0 + 0) * scale_stride;
    const uint8_t* s1 = scales + (size_t)(row0 + 1) * scale_stride;
    const uint8_t* s2 = scales + (size_t)(row0 + 2) * scale_stride;
    const uint8_t* s3 = scales + (size_t)(row0 + 3) * scale_stride;

    __m128 acc0 = _mm_setzero_ps();
    __m128 acc1 = _mm_setzero_ps();
    __m128 acc2 = _mm_setzero_ps();
    __m128 acc3 = _mm_setzero_ps();

    auto lane4_sum = [](const __m512i v) -> __m128i {
        // v has 16 int32s: 4 groups of 4 int32s (one 128-bit lane per 32-element block)
        // Sum each 128-bit lane horizontally -> 4 int32s in __m128i
        __m128i a0 = _mm512_extracti32x4_epi32(v, 0);
        __m128i a1 = _mm512_extracti32x4_epi32(v, 1);
        __m128i a2 = _mm512_extracti32x4_epi32(v, 2);
        __m128i a3 = _mm512_extracti32x4_epi32(v, 3);
        // transpose-add 4x4 int32 -> 4 sums
        __m128i t0 = _mm_hadd_epi32(a0, a1);
        __m128i t1 = _mm_hadd_epi32(a2, a3);
        return _mm_hadd_epi32(t0, t1);
    };

    auto ue8m0x4_to_ps = [](const uint8_t* sp) -> __m128 {
        uint32_t raw;
        memcpy(&raw, sp, 4);
        __m128i b = _mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)raw));
        __m128i sh = _mm_slli_epi32(b, 23);
        // handle e8==0 -> 2^-127 (very rare; approximate 0 or exact blend)
        return _mm_castsi128_ps(sh);
    };

    for (int g = 0; g < ng; ++g) {
        const __m512i xe = _mm512_load_si512(xq[g].even);
        const __m512i xo = _mm512_load_si512(xq[g].odd);
        const __m128 xsc = _mm_load_ps(xq[g].scale);
        const __m128i xbias = _mm_load_si128((const __m128i*)xq[g].bias12);

        auto do_row = [&](const uint8_t* cp, const uint8_t* sp, __m128& acc) {
            __m512i raw = _mm512_loadu_si512(cp + g * 64);
            __m512i lo = _mm512_and_si512(raw, mask_lo);
            __m512i hi = _mm512_and_si512(_mm512_srli_epi16(raw, 4), mask_lo);
            __m512i we = _mm512_shuffle_epi8(lut, lo);
            __m512i wo = _mm512_shuffle_epi8(lut, hi);
            __m512i dot = _mm512_dpbusd_epi32(_mm512_setzero_si512(), we, xe);
            dot = _mm512_dpbusd_epi32(dot, wo, xo);
            __m128i s4 = _mm_sub_epi32(lane4_sum(dot), xbias);
            __m128 sc = _mm_mul_ps(xsc, ue8m0x4_to_ps(sp + g * 4));
            acc = _mm_fmadd_ps(_mm_cvtepi32_ps(s4), sc, acc);
        };

        do_row(c0, s0, acc0);
        do_row(c1, s1, acc1);
        do_row(c2, s2, acc2);
        do_row(c3, s3, acc3);
    }

    auto hsum4 = [](__m128 v) -> float {
        __m128 shuf = _mm_movehdup_ps(v);
        __m128 sums = _mm_add_ps(v, shuf);
        shuf = _mm_movehl_ps(shuf, sums);
        sums = _mm_add_ss(sums, shuf);
        return _mm_cvtss_f32(sums);
    };

    out4[0] = hsum4(acc0);
    out4[1] = hsum4(acc1);
    out4[2] = hsum4(acc2);
    out4[3] = hsum4(acc3);
}

// Persistent spin-barrier threadpool for sub-microsecond wakeup
struct CpuMoEPool {
    int n_threads = 16;
    std::vector<std::thread> workers;
    std::atomic<bool> stop{false};
    std::atomic<uint64_t> job_gen{0};
    std::atomic<int> done_count{0};

    // Current job state
    const CpuExpert* experts = nullptr;
    const int* expert_ids = nullptr;
    const float* expert_weights = nullptr;
    int n_active = 0;
    const QActPacked4* xq_in = nullptr;
    float* mid_buf = nullptr;       // [n_active, FE]
    QActPacked4* mid_q = nullptr;   // [n_active, FE/128]
    float* partial_out = nullptr;   // [n_threads, LD]
    int phase = 0;                  // 0 = w1+sqrelu+quant, 1 = w2

    void start(int nt) {
        n_threads = nt;
        partial_out = (float*)_aligned_malloc((size_t)nt * LD * sizeof(float), 64);
        mid_buf = (float*)_aligned_malloc((size_t)16 * FE * sizeof(float), 64);
        mid_q = (QActPacked4*)_aligned_malloc((size_t)16 * (FE / 128) * sizeof(QActPacked4), 64);
        workers.reserve(nt - 1);
        for (int t = 1; t < nt; ++t) {
            workers.emplace_back([this, t]() {
                // Pin to logical core (even threads first to hit physical cores on 16C/32T)
                DWORD_PTR mask = 1ULL << ((t * 2) % 32 + ((t >= 16) ? 1 : 0));
                SetThreadAffinityMask(GetCurrentThread(), mask);
                uint64_t seen = 0;
                while (!stop.load(std::memory_order_relaxed)) {
                    uint64_t g = job_gen.load(std::memory_order_acquire);
                    if (g == seen) {
                        _mm_pause();
                        continue;
                    }
                    seen = g;
                    if (stop.load(std::memory_order_relaxed)) break;
                    run_slice(t);
                    done_count.fetch_add(1, std::memory_order_release);
                }
            });
        }
        SetThreadAffinityMask(GetCurrentThread(), 1ULL << 0);
    }

    void shutdown() {
        stop.store(true, std::memory_order_release);
        job_gen.fetch_add(1, std::memory_order_release);
        for (auto& w : workers) w.join();
        workers.clear();
        _aligned_free(partial_out);
        _aligned_free(mid_buf);
        _aligned_free(mid_q);
    }

    void run_slice(int tid) {
        if (phase == 0) {
            // Split (n_active * FE/4) 4-row chunks across threads
            // Wait: simpler & better cache: each thread gets contiguous chunks of (e, r4)
            int total_r4 = n_active * (FE / 4);
            int start = (total_r4 * tid) / n_threads;
            int end   = (total_r4 * (tid + 1)) / n_threads;
            for (int idx = start; idx < end; ++idx) {
                int a = idx / (FE / 4);
                int r = (idx % (FE / 4)) * 4;
                const auto& ex = experts[expert_ids[a]];
                float tmp[4];
                mxfp4_matvec_4rows_vnni(ex.w1_codes, ex.w1_scales, xq_in, LD, r, tmp);
                float* dst = mid_buf + (size_t)a * FE + r;
                for (int k = 0; k < 4; ++k) {
                    float v = 16.0f * tanhf(tmp[k] * (1.0f / 16.0f));
                    dst[k] = (v > 0.0f) ? (v * v) : 0.0f;
                }
            }
        } else if (phase == 1) {
            // Quantize mid_buf -> mid_q in parallel (chunks of 128)
            int total_g = n_active * (FE / 128);
            int start = (total_g * tid) / n_threads;
            int end   = (total_g * (tid + 1)) / n_threads;
            for (int idx = start; idx < end; ++idx) {
                int a = idx / (FE / 128);
                int g = idx % (FE / 128);
                quantize_act_packed4(mid_buf + (size_t)a * FE + g * 128, 128, mid_q + (size_t)a * (FE / 128) + g);
            }
        } else {
            // W2: split (n_active * LD/4) across threads; accumulate into partial_out[tid]
            float* acc = partial_out + (size_t)tid * LD;
            memset(acc, 0, LD * sizeof(float));
            int total_r4 = n_active * (LD / 4);
            int start = (total_r4 * tid) / n_threads;
            int end   = (total_r4 * (tid + 1)) / n_threads;
            for (int idx = start; idx < end; ++idx) {
                int a = idx / (LD / 4);
                int r = (idx % (LD / 4)) * 4;
                const auto& ex = experts[expert_ids[a]];
                float tmp[4];
                mxfp4_matvec_4rows_vnni(ex.w2_codes, ex.w2_scales, mid_q + (size_t)a * (FE / 128), FE, r, tmp);
                float w = expert_weights[a];
                for (int k = 0; k < 4; ++k) acc[r + k] += w * tmp[k];
            }
        }
    }

    void dispatch(int p) {
        phase = p;
        done_count.store(0, std::memory_order_relaxed);
        job_gen.fetch_add(1, std::memory_order_release);
        run_slice(0);
        while (done_count.load(std::memory_order_acquire) < n_threads - 1) {
            _mm_pause();
        }
    }

    void run_experts(const CpuExpert* exps, const int* ids, const float* wts, int na,
                     const float* x_in, float* y_out) {
        experts = exps;
        expert_ids = ids;
        expert_weights = wts;
        n_active = na;
        alignas(64) QActPacked4 xq[LD / 128];
        quantize_act_packed4(x_in, LD, xq);
        xq_in = xq;
        dispatch(0);
        dispatch(1);
        dispatch(2);
        memset(y_out, 0, LD * sizeof(float));
        for (int t = 0; t < n_threads; ++t) {
            const float* pt = partial_out + (size_t)t * LD;
            for (int d = 0; d < LD; ++d) y_out[d] += pt[d];
        }
    }
};

extern "C" void run_cpu_mxfp4_bench() {
    printf("\n=== 1. CPU 7950X3D AVX-512 VNNI MXFP4 Expert Benchmark ===\n");
    // Allocate 1024 experts = 3.1875 GiB (far larger than 128 MB L3 -> forces real DDR5 traffic)
    constexpr int POOL_EXPERTS = 1024;
    const size_t pool_bytes = (size_t)POOL_EXPERTS * EXPERT_BYTES;
    uint8_t* pool = (uint8_t*)VirtualAlloc(nullptr, pool_bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (!pool) { printf("VirtualAlloc failed\n"); return; }

    // Touch all pages with deterministic non-zero pattern
    for (size_t i = 0; i < pool_bytes; i += 4096) pool[i] = (uint8_t)(0x7F ^ (i >> 12));
    // Set scales to 0x7E (~0.5) so no denormals
    std::vector<CpuExpert> experts(POOL_EXPERTS);
    for (int e = 0; e < POOL_EXPERTS; ++e) {
        uint8_t* base = pool + (size_t)e * EXPERT_BYTES;
        experts[e].w1_codes  = base;
        experts[e].w1_scales = base + W1_CODE_BYTES;
        experts[e].w2_codes  = base + W1_CODE_BYTES + W1_SCALE_BYTES;
        experts[e].w2_scales = base + W1_CODE_BYTES + W1_SCALE_BYTES + W2_CODE_BYTES;
        memset((void*)experts[e].w1_scales, 0x7A, W1_SCALE_BYTES);
        memset((void*)experts[e].w2_scales, 0x7A, W2_SCALE_BYTES);
    }

    float x_in[LD], y_out[LD];
    for (int i = 0; i < LD; ++i) x_in[i] = sinf(i * 0.1f) * 0.5f;

    for (int nt : {16, 24, 32}) {
        CpuMoEPool mp;
        mp.start(nt);
        printf("-- %d threads --\n", nt);
        for (int na : {1, 2, 3, 4, 5, 10}) {
            int ids[10];
            float wts[10];
            for (int k = 0; k < na; ++k) wts[k] = 0.316f;
            // Warmup
            for (int w = 0; w < 10; ++w) {
                for (int k = 0; k < na; ++k) ids[k] = (w * 13 + k * 37) % POOL_EXPERTS;
                mp.run_experts(experts.data(), ids, wts, na, x_in, y_out);
            }
            const int iters = (na <= 4) ? 100 : 50;
            auto t0 = std::chrono::high_resolution_clock::now();
            float sink = 0.0f;
            for (int it = 0; it < iters; ++it) {
                // Rotate across all 1024 experts so every iter is cold DDR5
                for (int k = 0; k < na; ++k) ids[k] = (it * na + k * 97) % POOL_EXPERTS;
                mp.run_experts(experts.data(), ids, wts, na, x_in, y_out);
                sink += y_out[0];
            }
            auto t1 = std::chrono::high_resolution_clock::now();
            double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
            double bytes = (double)na * EXPERT_BYTES;
            double gbps = (bytes / 1e9) / (us / 1e6);
            printf("  %2d experts (%5.2f MiB): %7.1f us  | %5.1f GB/s  | x28 layers = %5.2f ms  (sink=%.3f)\n",
                   na, bytes / (1024.0 * 1024.0), us, gbps, us * 28.0 / 1000.0, sink * 1e-6f);
        }
        mp.shutdown();
    }
    VirtualFree(pool, 0, MEM_RELEASE);
}
