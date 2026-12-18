#include "cpu_moe.h"

#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <intrin.h>
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <cpuid.h>
#include <fstream>
#include <pthread.h>
#include <sched.h>
#include <unistd.h>
#endif

namespace mistral5 {

namespace {

void* aligned_alloc64(size_t nbytes) {
    if (nbytes == 0) nbytes = 64;
#ifdef _WIN32
    return _aligned_malloc(nbytes, 64);
#else
    void* p = nullptr;
    if (posix_memalign(&p, 64, nbytes) != 0) return nullptr;
    return p;
#endif
}

void aligned_free64(void* p) {
    if (!p) return;
#ifdef _WIN32
    _aligned_free(p);
#else
    std::free(p);
#endif
}

void pin_current_thread(int cpu_id) {
    if (cpu_id < 0) return;
#ifdef _WIN32
    if (cpu_id < 64) {
        SetThreadAffinityMask(GetCurrentThread(), DWORD_PTR(1ULL) << cpu_id);
    }
#else
    if (cpu_id < CPU_SETSIZE) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(cpu_id, &set);
        pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
    }
#endif
}

struct CpuIsaInfo {
    bool avx512_f    = false;
    bool avx512_bw   = false;
    bool avx512_vnni = false;
};

CpuIsaInfo detect_cpu_isa() {
    CpuIsaInfo info;
#ifdef _WIN32
    int r[4] = {0, 0, 0, 0};
    __cpuid(r, 0);
    if (r[0] < 7) return info;
    __cpuid(r, 1);
    const bool osxsave = (r[2] & (1 << 27)) != 0;
    if (!osxsave) return info;
    const uint64_t xcr0 = _xgetbv(0);
    // XMM (bit 1) | YMM (bit 2) | opmask (bit 5) | ZMM_Hi256 (bit 6) | Hi16_ZMM (bit 7) == 0xE6
    if ((xcr0 & 0xE6ULL) != 0xE6ULL) return info;
    __cpuidex(r, 7, 0);
    info.avx512_f    = (r[1] & (1 << 16)) != 0;
    info.avx512_bw   = (r[1] & (1 << 30)) != 0;
    info.avx512_vnni = (r[2] & (1 << 11)) != 0;
#else
    unsigned int a = 0, b = 0, c = 0, d = 0;
    if (__get_cpuid_max(0, nullptr) < 7) return info;
    __cpuid_count(1, 0, a, b, c, d);
    const bool osxsave = (c & (1u << 27)) != 0;
    if (!osxsave) return info;
    uint32_t xlo = 0, xhi = 0;
    __asm__ volatile("xgetbv" : "=a"(xlo), "=d"(xhi) : "c"(0));
    const uint64_t xcr0 = ((uint64_t)xhi << 32) | xlo;
    if ((xcr0 & 0xE6ULL) != 0xE6ULL) return info;
    __cpuid_count(7, 0, a, b, c, d);
    info.avx512_f    = (b & (1u << 16)) != 0;
    info.avx512_bw   = (b & (1u << 30)) != 0;
    info.avx512_vnni = (c & (1u << 11)) != 0;
#endif
    return info;
}

struct CpuTopology {
    int n_phys    = 0;
    int n_logical = 0;
    std::vector<int> ordered_cpus; // primary logical CPU per physical core first, then HT siblings
};

CpuTopology detect_cpu_topology() {
    CpuTopology topo;
#ifdef _WIN32
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    if (len > 0) {
        std::vector<uint8_t> buf(len);
        if (GetLogicalProcessorInformationEx(RelationProcessorCore,
                reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()), &len)) {
            std::vector<int> primaries;
            std::vector<int> siblings;
            size_t off = 0;
            while (off < len) {
                auto* rec = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data() + off);
                if (rec->Relationship == RelationProcessorCore && rec->Processor.GroupCount > 0) {
                    const auto& gm = rec->Processor.GroupMask[0];
                    if (gm.Group == 0 && gm.Mask != 0) {
                        ++topo.n_phys;
                        DWORD_PTR m = gm.Mask;
                        bool first = true;
                        for (int bit = 0; bit < 64 && m; ++bit) {
                            if (m & (DWORD_PTR(1ULL) << bit)) {
                                m ^= (DWORD_PTR(1ULL) << bit);
                                ++topo.n_logical;
                                if (first) { primaries.push_back(bit); first = false; }
                                else       { siblings.push_back(bit); }
                            }
                        }
                    }
                }
                off += rec->Size;
            }
            topo.ordered_cpus.reserve(primaries.size() + siblings.size());
            topo.ordered_cpus.insert(topo.ordered_cpus.end(), primaries.begin(), primaries.end());
            topo.ordered_cpus.insert(topo.ordered_cpus.end(), siblings.begin(), siblings.end());
        }
    }
#else
    long nconf = sysconf(_SC_NPROCESSORS_ONLN);
    int n_onln = (nconf > 0) ? (int)nconf : (int)std::max(1u, std::thread::hardware_concurrency());
    std::map<std::pair<int, int>, std::vector<int>> cores;
    for (int cpu = 0; cpu < n_onln; ++cpu) {
        int pkg = 0, cid = cpu;
        std::ifstream fp("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/physical_package_id");
        std::ifstream fc("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/core_id");
        if (fp && fc && (fp >> pkg) && (fc >> cid)) {
            cores[{pkg, cid}].push_back(cpu);
        }
    }
    if (!cores.empty()) {
        std::vector<int> primaries;
        std::vector<int> siblings;
        for (auto& kv : cores) {
            auto& v = kv.second;
            std::sort(v.begin(), v.end());
            ++topo.n_phys;
            for (size_t i = 0; i < v.size(); ++i) {
                ++topo.n_logical;
                if (i == 0) primaries.push_back(v[i]);
                else        siblings.push_back(v[i]);
            }
        }
        topo.ordered_cpus.reserve(primaries.size() + siblings.size());
        topo.ordered_cpus.insert(topo.ordered_cpus.end(), primaries.begin(), primaries.end());
        topo.ordered_cpus.insert(topo.ordered_cpus.end(), siblings.begin(), siblings.end());
    }
#endif
    if (topo.ordered_cpus.empty()) {
        int hc = (int)std::max(1u, std::thread::hardware_concurrency());
        topo.n_logical = hc;
        topo.n_phys    = std::max(1, hc / 2);
        for (int i = 0; i < hc; ++i) topo.ordered_cpus.push_back(i);
    }
    return topo;
}

} // namespace

int CpuMoEWorker::detect_physical_cores() {
    return std::max(1, detect_cpu_topology().n_phys);
}

alignas(64) static const uint8_t kE2M1U8Bias12[64] = {
    12, 13, 14, 15, 16, 18, 20, 24,  12, 11, 10, 9, 8, 6, 4, 0,
    12, 13, 14, 15, 16, 18, 20, 24,  12, 11, 10, 9, 8, 6, 4, 0,
    12, 13, 14, 15, 16, 18, 20, 24,  12, 11, 10, 9, 8, 6, 4, 0,
    12, 13, 14, 15, 16, 18, 20, 24,  12, 11, 10, 9, 8, 6, 4, 0,
};

static constexpr float kE2M1F32[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

struct QActPacked4 {
    alignas(64) int8_t  even[64];
    alignas(64) int8_t  odd[64];
    alignas(16) float   scale[4];
    alignas(16) int32_t bias12[4];
};

static inline float ue8m0_to_f32(uint8_t e8) {
    if (e8 == 0) return 5.877471754111438e-39f;
    uint32_t bits = (uint32_t)e8 << 23;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

static inline void quantize_act_packed4(const float* __restrict x, int len, QActPacked4* __restrict out) {
    const int ng = len / 128;
    for (int g = 0; g < ng; ++g) {
        for (int k = 0; k < 4; ++k) {
            const float* xb = x + (g * 4 + k) * 32;
            __m512 v0 = _mm512_loadu_ps(xb);
            __m512 v1 = _mm512_loadu_ps(xb + 16);
            float amax = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_abs_ps(v0), _mm512_abs_ps(v1)));
            float scale = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
            float inv   = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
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

static inline __m128i lane4_sum_512(const __m512i v) {
    __m128i a0 = _mm512_extracti32x4_epi32(v, 0);
    __m128i a1 = _mm512_extracti32x4_epi32(v, 1);
    __m128i a2 = _mm512_extracti32x4_epi32(v, 2);
    __m128i a3 = _mm512_extracti32x4_epi32(v, 3);
    __m128i t0 = _mm_hadd_epi32(a0, a1);
    __m128i t1 = _mm_hadd_epi32(a2, a3);
    return _mm_hadd_epi32(t0, t1);
}

static inline __m128 ue8m0x4_to_ps(const uint8_t* sp) {
    uint32_t raw;
    std::memcpy(&raw, sp, 4);
    __m128i b  = _mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)raw));
    __m128i sh = _mm_slli_epi32(b, 23);
    return _mm_castsi128_ps(sh);
}

static inline float hsum4_ps(__m128 v) {
    __m128 shuf = _mm_movehdup_ps(v);
    __m128 sums = _mm_add_ps(v, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    return _mm_cvtss_f32(sums);
}

// Skylake-W / Xeon W-2155 path (AVX-512BW only, ZERO VNNI instructions emitted!):
// we, wo in [0..24], xe, xo in [-127..127] => maddubs in [-6096..6096],
// pe + po in [-12192..12192] (zero int16 saturation); 100% bit-identical to VNNI.
#if defined(__GNUC__) && !defined(_MSC_VER)
__attribute__((noinline))
#endif
static void mxfp4_matvec_4rows_bw(
    const uint8_t* __restrict codes,
    const uint8_t* __restrict scales,
    const QActPacked4* __restrict xq,
    int in_dim,
    int row0,
    float* __restrict out4)
{
    const int ng = in_dim / 128;
    const size_t code_stride  = (size_t)(in_dim / 2);
    const size_t scale_stride = (size_t)(in_dim / 32);

    const __m512i lut     = _mm512_load_si512(kE2M1U8Bias12);
    const __m512i mask_lo = _mm512_set1_epi8(0x0F);
    const __m512i ones16  = _mm512_set1_epi16(1);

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

    for (int g = 0; g < ng; ++g) {
        const __m512i xe    = _mm512_load_si512(xq[g].even);
        const __m512i xo    = _mm512_load_si512(xq[g].odd);
        const __m128  xsc   = _mm_load_ps(xq[g].scale);
        const __m128i xbias = _mm_load_si128((const __m128i*)xq[g].bias12);

        auto do_row = [&](const uint8_t* cp, const uint8_t* sp, __m128& acc) {
            __m512i raw = _mm512_loadu_si512(cp + g * 64);
            __m512i lo  = _mm512_and_si512(raw, mask_lo);
            __m512i hi  = _mm512_and_si512(_mm512_srli_epi16(raw, 4), mask_lo);
            __m512i we  = _mm512_shuffle_epi8(lut, lo);
            __m512i wo  = _mm512_shuffle_epi8(lut, hi);
            __m512i pe  = _mm512_maddubs_epi16(we, xe);
            __m512i po  = _mm512_maddubs_epi16(wo, xo);
            __m512i dot = _mm512_madd_epi16(_mm512_add_epi16(pe, po), ones16);
            __m128i s4  = _mm_sub_epi32(lane4_sum_512(dot), xbias);
            __m128  sc  = _mm_mul_ps(xsc, ue8m0x4_to_ps(sp + g * 4));
            acc         = _mm_fmadd_ps(_mm_cvtepi32_ps(s4), sc, acc);
        };

        do_row(c0, s0, acc0);
        do_row(c1, s1, acc1);
        do_row(c2, s2, acc2);
        do_row(c3, s3, acc3);
    }

    out4[0] = hsum4_ps(acc0);
    out4[1] = hsum4_ps(acc1);
    out4[2] = hsum4_ps(acc2);
    out4[3] = hsum4_ps(acc3);
}

// AVX-512 VNNI path (isolated target attribute on GCC so VNNI is NEVER emitted outside this function!)
#if defined(__GNUC__) && !defined(_MSC_VER)
__attribute__((noinline, target("avx512f,avx512bw,avx512vl,avx512vnni,fma")))
#endif
static void mxfp4_matvec_4rows_vnni(
    const uint8_t* __restrict codes,
    const uint8_t* __restrict scales,
    const QActPacked4* __restrict xq,
    int in_dim,
    int row0,
    float* __restrict out4)
{
    const int ng = in_dim / 128;
    const size_t code_stride  = (size_t)(in_dim / 2);
    const size_t scale_stride = (size_t)(in_dim / 32);

    const __m512i lut     = _mm512_load_si512(kE2M1U8Bias12);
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

    for (int g = 0; g < ng; ++g) {
        const __m512i xe    = _mm512_load_si512(xq[g].even);
        const __m512i xo    = _mm512_load_si512(xq[g].odd);
        const __m128  xsc   = _mm_load_ps(xq[g].scale);
        const __m128i xbias = _mm_load_si128((const __m128i*)xq[g].bias12);

        const uint8_t* cps[4] = {c0, c1, c2, c3};
        const uint8_t* sps[4] = {s0, s1, s2, s3};
        __m128* accs[4] = {&acc0, &acc1, &acc2, &acc3};
        for (int r = 0; r < 4; ++r) {
            __m512i raw = _mm512_loadu_si512(cps[r] + g * 64);
            __m512i lo  = _mm512_and_si512(raw, mask_lo);
            __m512i hi  = _mm512_and_si512(_mm512_srli_epi16(raw, 4), mask_lo);
            __m512i we  = _mm512_shuffle_epi8(lut, lo);
            __m512i wo  = _mm512_shuffle_epi8(lut, hi);
            __m512i dot = _mm512_dpbusd_epi32(_mm512_setzero_si512(), we, xe);
            dot         = _mm512_dpbusd_epi32(dot, wo, xo);
            __m128i s4  = _mm_sub_epi32(lane4_sum_512(dot), xbias);
            __m128  sc  = _mm_mul_ps(xsc, ue8m0x4_to_ps(sps[r] + g * 4));
            *accs[r]    = _mm_fmadd_ps(_mm_cvtepi32_ps(s4), sc, *accs[r]);
        }
    }

    out4[0] = hsum4_ps(acc0);
    out4[1] = hsum4_ps(acc1);
    out4[2] = hsum4_ps(acc2);
    out4[3] = hsum4_ps(acc3);
}

static inline void mxfp4_matvec_4rows(
    const uint8_t* __restrict codes,
    const uint8_t* __restrict scales,
    const QActPacked4* __restrict xq,
    int in_dim,
    int row0,
    float* __restrict out4,
    bool use_vnni)
{
    if (use_vnni) {
        mxfp4_matvec_4rows_vnni(codes, scales, xq, in_dim, row0, out4);
    } else {
        mxfp4_matvec_4rows_bw(codes, scales, xq, in_dim, row0, out4);
    }
}

static inline float mxfp4_dot_row_f32(
    const uint8_t* __restrict crow,
    const uint8_t* __restrict srow,
    const float* __restrict x,
    int in_dim)
{
    const int nb = in_dim / 32;
    float total = 0.0f;
    for (int b = 0; b < nb; ++b) {
        float d = ue8m0_to_f32(srow[b]);
        const uint8_t* cb = crow + b * 16;
        const float* xb = x + b * 32;
        float s = 0.0f;
        for (int j = 0; j < 16; ++j) {
            uint8_t byte = cb[j];
            s += kE2M1F32[byte & 0xFu] * xb[2 * j];
            s += kE2M1F32[byte >> 4]   * xb[2 * j + 1];
        }
        total += s * d;
    }
    return total;
}

void CpuMoEWorker::start(const uint8_t* ram_pool,
                         size_t expert_stride,
                         int latent_dim,
                         int expert_hidden,
                         float sqrelu_clamp,
                         DispatchSlot* slot,
                         int n_threads,
                         bool force_no_vnni)
{
    shutdown();
    const CpuIsaInfo isa = detect_cpu_isa();
    if (!isa.avx512_f || !isa.avx512_bw) {
        throw std::runtime_error(
            "CPU MoE worker requires AVX-512F + AVX-512BW (supported by Xeon W-2155 / Skylake-X+ and AMD Zen 4+).");
    }
    use_vnni_ = isa.avx512_vnni && !force_no_vnni;

    const CpuTopology topo = detect_cpu_topology();
    if (n_threads <= 0) {
        n_threads = std::max(1, topo.n_phys);
    }

    ram_pool_       = ram_pool;
    expert_stride_  = expert_stride;
    ld_             = latent_dim;
    fe_             = expert_hidden;
    clamp_          = sqrelu_clamp;
    slot_           = slot;
    n_threads_      = std::max(1, n_threads);
    w1_code_bytes_  = (size_t)fe_ * (ld_ / 2);
    w1_scale_bytes_ = (size_t)fe_ * (ld_ / 32);
    w2_code_bytes_  = (size_t)ld_ * (fe_ / 2);
    w2_scale_bytes_ = (size_t)ld_ * (fe_ / 32);

    std::printf("[cpu_moe] %d threads (%d physical / %d logical cores) | ISA=%s\n",
                n_threads_, topo.n_phys, topo.n_logical,
                use_vnni_ ? "AVX-512 VNNI" : "AVX-512BW (Skylake-W / no-VNNI)");

    partial_out_ = (float*)aligned_alloc64((size_t)n_threads_ * kMaxBatchT * ld_ * sizeof(float));
    mid_buf_     = (float*)aligned_alloc64((size_t)kMaxBatchTopK * fe_ * sizeof(float));
    mid_q_       = aligned_alloc64((size_t)kMaxBatchTopK * (fe_ / 128) * sizeof(QActPacked4));
    cur_xq_      = aligned_alloc64((size_t)kMaxBatchT * (ld_ / 128) * sizeof(QActPacked4));
    if (!partial_out_ || !mid_buf_ || !mid_q_ || !cur_xq_) {
        shutdown();
        throw std::bad_alloc();
    }

    stop_.store(false, std::memory_order_release);
    job_gen_.store(0, std::memory_order_release);

    const auto cpus = topo.ordered_cpus;
    workers_.reserve((size_t)(n_threads_ - 1));
    for (int t = 1; t < n_threads_; ++t) {
        int cpu_id = cpus[(size_t)t % cpus.size()];
        workers_.emplace_back([this, t, cpu_id]() {
            pin_current_thread(cpu_id);
            uint64_t seen = 0;
            while (!stop_.load(std::memory_order_relaxed)) {
                uint64_t g = job_gen_.load(std::memory_order_acquire);
                if (g == seen) {
                    _mm_pause();
                    continue;
                }
                seen = g;
                if (stop_.load(std::memory_order_relaxed)) break;
                worker_slice(t);
                done_count_.fetch_add(1, std::memory_order_release);
            }
        });
    }

    if (slot_) {
        watching_.store(true, std::memory_order_release);
        int wcpu = cpus[0];
        watcher_ = std::thread([this, wcpu]() {
            pin_current_thread(wcpu);
            uint32_t seen_seq = 0;
            uint64_t seen_pf  = 0;
            while (!stop_.load(std::memory_order_relaxed)) {
                if (!watching_.load(std::memory_order_acquire)) {
                    uint64_t pfr = prefill_req_.load(std::memory_order_acquire);
                    if (pfr != seen_pf) {
                        seen_pf = pfr;
                        if (pf_n_jobs_ > 0 && pf_T_ > 0) {
                            if (!pf_exact_) {
                                const int ng_ld = ld_ / 128;
                                for (int t = 0; t < pf_T_; ++t) {
                                    quantize_act_packed4(pf_x_ + (size_t)t * ld_, ld_, (QActPacked4*)pf_xq_ + (size_t)t * ng_ld);
                                }
                            }
                            prefill_next_job_.store(0, std::memory_order_relaxed);
                            run_phase(3);
                            const size_t total_out = (size_t)pf_T_ * ld_;
                            std::memset(pf_y_, 0, total_out * sizeof(float));
                            for (int t = 0; t < n_threads_; ++t) {
                                const float* pt = pf_partial_ + (size_t)t * total_out;
                                for (size_t d = 0; d < total_out; ++d) pf_y_[d] += pt[d];
                            }
                        } else if (pf_y_ && pf_T_ > 0) {
                            std::memset(pf_y_, 0, (size_t)pf_T_ * ld_ * sizeof(float));
                        }
                        prefill_ack_.store(pfr, std::memory_order_release);
                    } else {
                        _mm_pause();
                    }
                    continue;
                }
                uint32_t seq = slot_->req_seq;
                if (seq == seen_seq) {
                    _mm_pause();
                    continue;
                }
                std::atomic_thread_fence(std::memory_order_acquire);
                seen_seq = seq;
                if (slot_->stop_flag) break;
                int na = slot_->n_cpu;
                int bT = slot_->batch_T;
                if (na > 0) {
                    compute_experts(bT, slot_->cpu_slots, slot_->cpu_toks, slot_->cpu_wts, na,
                                    slot_->x_in, slot_->y_cpu, slot_->exact_mxfp4 != 0);
                }
                std::atomic_thread_fence(std::memory_order_release);
                slot_->cpu_ack = seq;
            }
        });
    }
}

void CpuMoEWorker::set_watching(bool on) {
    watching_.store(on, std::memory_order_release);
}

void CpuMoEWorker::shutdown() {
    stop_.store(true, std::memory_order_release);
    if (slot_) {
        slot_->stop_flag = 1;
        std::atomic_thread_fence(std::memory_order_release);
        slot_->req_seq = slot_->req_seq + 1;
    }
    job_gen_.fetch_add(1, std::memory_order_release);
    if (watcher_.joinable()) watcher_.join();
    for (auto& w : workers_) if (w.joinable()) w.join();
    workers_.clear();
    slot_ = nullptr;
    if (partial_out_) { aligned_free64(partial_out_); partial_out_ = nullptr; }
    if (mid_buf_)     { aligned_free64(mid_buf_);     mid_buf_     = nullptr; }
    if (mid_q_)       { aligned_free64(mid_q_);       mid_q_       = nullptr; }
    if (cur_xq_)      { aligned_free64(cur_xq_);      cur_xq_      = nullptr; }
    if (pf_xq_)       { aligned_free64(pf_xq_);       pf_xq_       = nullptr; pf_xq_cap_ = 0; }
    if (pf_partial_)  { aligned_free64(pf_partial_);  pf_partial_  = nullptr; pf_partial_cap_ = 0; }
}

static inline __m512 fast_clamped_sqrelu_ps(__m512 x, float clamp_val, float inv_clamp) {
    const __m512 zero = _mm512_setzero_ps();
    __mmask16 pos_mask = _mm512_cmp_ps_mask(x, zero, _CMP_GT_OQ);
    if (clamp_val <= 0.0f) {
        __m512 xp = _mm512_maskz_mov_ps(pos_mask, x);
        return _mm512_mul_ps(xp, xp);
    }
    __m512 z = _mm512_mul_ps(_mm512_maskz_mov_ps(pos_mask, x), _mm512_set1_ps(inv_clamp));
    __m512 z_clamped = _mm512_min_ps(z, _mm512_set1_ps(5.0f));
    __m512 z2 = _mm512_mul_ps(z_clamped, z_clamped);
    __m512 num = _mm512_add_ps(z2, _mm512_set1_ps(378.0f));
    num = _mm512_fmadd_ps(num, z2, _mm512_set1_ps(17325.0f));
    num = _mm512_fmadd_ps(num, z2, _mm512_set1_ps(135135.0f));
    num = _mm512_mul_ps(num, z_clamped);
    __m512 den = _mm512_fmadd_ps(z2, _mm512_set1_ps(28.0f), _mm512_set1_ps(3150.0f));
    den = _mm512_fmadd_ps(den, z2, _mm512_set1_ps(62370.0f));
    den = _mm512_fmadd_ps(den, z2, _mm512_set1_ps(135135.0f));
    __m512 th = _mm512_div_ps(num, den);
    th = _mm512_min_ps(th, _mm512_set1_ps(1.0f));
    __m512 v = _mm512_mul_ps(th, _mm512_set1_ps(clamp_val));
    return _mm512_maskz_mul_ps(pos_mask, v, v);
}

void CpuMoEWorker::worker_slice(int tid) {
    if (cur_phase_ == 3) {
        prefill_slice(tid);
        return;
    }
    const float inv_clamp = (clamp_ > 0.0f) ? (1.0f / clamp_) : 0.0f;
    if (cur_phase_ == 0) {
        if (!cur_exact_) {
            const int ng_per = fe_ / 128;
            const int ng_ld  = ld_ / 128;
            const int total_g = cur_n_ * ng_per;
            const int start = (total_g * tid) / n_threads_;
            const int end   = (total_g * (tid + 1)) / n_threads_;
            const auto* xq_all = (const QActPacked4*)cur_xq_;
            auto* mq           = (QActPacked4*)mid_q_;
            alignas(64) float tmp128[128];
            for (int idx = start; idx < end; ++idx) {
                const int a = idx / ng_per;
                const int g = idx % ng_per;
                const int r_base = g * 128;
                const int tok = cur_toks_ ? cur_toks_[a] : 0;
                const QActPacked4* xq = xq_all + (size_t)tok * ng_ld;
                const uint8_t* base = ram_pool_ + (size_t)cur_slots_[a] * expert_stride_;
                const uint8_t* w1s  = base + w1_code_bytes_;
                for (int r = 0; r < 128; r += 4) {
                    mxfp4_matvec_4rows(base, w1s, xq, ld_, r_base + r, tmp128 + r, use_vnni_);
                }
                for (int r = 0; r < 128; r += 16) {
                    __m512 v = _mm512_load_ps(tmp128 + r);
                    _mm512_store_ps(tmp128 + r, fast_clamped_sqrelu_ps(v, clamp_, inv_clamp));
                }
                quantize_act_packed4(tmp128, 128, mq + (size_t)a * ng_per + g);
            }
        } else {
            const int total_r = cur_n_ * fe_;
            const int start = (total_r * tid) / n_threads_;
            const int end   = (total_r * (tid + 1)) / n_threads_;
            for (int idx = start; idx < end; ++idx) {
                const int a = idx / fe_;
                const int r = idx % fe_;
                const int tok = cur_toks_ ? cur_toks_[a] : 0;
                const uint8_t* base = ram_pool_ + (size_t)cur_slots_[a] * expert_stride_;
                float v = mxfp4_dot_row_f32(base + (size_t)r * (ld_ / 2),
                                            base + w1_code_bytes_ + (size_t)r * (ld_ / 32),
                                            cur_x_f32_ + (size_t)tok * ld_, ld_);
                if (clamp_ > 0.0f) v = clamp_ * tanhf(v * inv_clamp);
                mid_buf_[(size_t)a * fe_ + r] = (v > 0.0f) ? (v * v) : 0.0f;
            }
        }
    } else {
        float* acc_base = partial_out_ + (size_t)tid * cur_T_ * ld_;
        std::memset(acc_base, 0, (size_t)cur_T_ * ld_ * sizeof(float));
        if (!cur_exact_) {
            const int total_r4 = cur_n_ * (ld_ / 4);
            const int start = (total_r4 * tid) / n_threads_;
            const int end   = (total_r4 * (tid + 1)) / n_threads_;
            const int ng_per = fe_ / 128;
            const auto* mq = (const QActPacked4*)mid_q_;
            for (int idx = start; idx < end; ++idx) {
                const int a = idx / (ld_ / 4);
                const int r = (idx % (ld_ / 4)) * 4;
                const int tok = cur_toks_ ? cur_toks_[a] : 0;
                const uint8_t* base = ram_pool_ + (size_t)cur_slots_[a] * expert_stride_;
                const uint8_t* w2c = base + w1_code_bytes_ + w1_scale_bytes_;
                const uint8_t* w2s = w2c + w2_code_bytes_;
                float tmp[4];
                mxfp4_matvec_4rows(w2c, w2s, mq + (size_t)a * ng_per, fe_, r, tmp, use_vnni_);
                const float w = cur_wts_[a];
                float* acc = acc_base + (size_t)tok * ld_;
                for (int k = 0; k < 4; ++k) acc[r + k] += w * tmp[k];
            }
        } else {
            const int total_r = cur_n_ * ld_;
            const int start = (total_r * tid) / n_threads_;
            const int end   = (total_r * (tid + 1)) / n_threads_;
            for (int idx = start; idx < end; ++idx) {
                const int a = idx / ld_;
                const int r = idx % ld_;
                const int tok = cur_toks_ ? cur_toks_[a] : 0;
                const uint8_t* base = ram_pool_ + (size_t)cur_slots_[a] * expert_stride_;
                const uint8_t* w2c = base + w1_code_bytes_ + w1_scale_bytes_;
                const uint8_t* w2s = w2c + w2_code_bytes_;
                float v = mxfp4_dot_row_f32(w2c + (size_t)r * (fe_ / 2),
                                            w2s + (size_t)r * (fe_ / 32),
                                            mid_buf_ + (size_t)a * fe_, fe_);
                acc_base[(size_t)tok * ld_ + r] += cur_wts_[a] * v;
            }
        }
    }
}

void CpuMoEWorker::run_phase(int phase) {
    cur_phase_ = phase;
    if (n_threads_ > 1) {
        done_count_.store(0, std::memory_order_relaxed);
        job_gen_.fetch_add(1, std::memory_order_release);
        worker_slice(0);
        while (done_count_.load(std::memory_order_acquire) < n_threads_ - 1) {
            _mm_pause();
        }
    } else {
        worker_slice(0);
    }
}

void CpuMoEWorker::compute_experts(int batch_T, const int32_t* slots, const int32_t* toks, const float* wts,
                                   int n_active, const float* x_in, float* y_out, bool exact_f32)
{
    cur_T_     = batch_T;
    cur_slots_ = slots;
    cur_toks_  = toks;
    cur_wts_   = wts;
    cur_n_     = n_active;
    cur_exact_ = exact_f32;
    cur_x_f32_ = x_in;

    if (!exact_f32) {
        const int ng_ld = ld_ / 128;
        for (int t = 0; t < batch_T; ++t) {
            quantize_act_packed4(x_in + (size_t)t * ld_, ld_, (QActPacked4*)cur_xq_ + (size_t)t * ng_ld);
        }
    }
    run_phase(0);
    run_phase(2);

    const size_t total_out = (size_t)batch_T * ld_;
    std::memset(y_out, 0, total_out * sizeof(float));
    for (int t = 0; t < n_threads_; ++t) {
        const float* pt = partial_out_ + (size_t)t * total_out;
        for (size_t d = 0; d < total_out; ++d) y_out[d] += pt[d];
    }
}

void CpuMoEWorker::run_sync(const int32_t* slots, const float* wts, int n_active,
                            const float* x_in, float* y_out, bool exact_f32)
{
    if (n_active <= 0) {
        std::memset(y_out, 0, (size_t)ld_ * sizeof(float));
        return;
    }
    compute_experts(1, slots, nullptr, wts, n_active, x_in, y_out, exact_f32);
}

void CpuMoEWorker::prefill_slice(int tid) {
    const float inv_clamp = (clamp_ > 0.0f) ? (1.0f / clamp_) : 0.0f;
    float* acc_base = pf_partial_ + (size_t)tid * pf_T_ * ld_;
    std::memset(acc_base, 0, (size_t)pf_T_ * ld_ * sizeof(float));

    const int ng_ld = ld_ / 128;
    const int ng_fe = fe_ / 128;
    const auto* xq_all = (const QActPacked4*)pf_xq_;

    // Thread-local mid buffers for up to job.count tokens (stays in L2/L3; w1/w2 rows stay in L1!)
    std::vector<float> mid_f32;
    std::vector<QActPacked4> mid_q;
    alignas(64) float tmp128[128];

    while (true) {
        int j = prefill_next_job_.fetch_add(1, std::memory_order_relaxed);
        if (j >= pf_n_jobs_) break;
        const PrefillExpertJob job = pf_jobs_[j];
        const int cnt = job.count;
        const uint8_t* base = ram_pool_ + (size_t)job.slot * expert_stride_;
        const uint8_t* w1s  = base + w1_code_bytes_;
        const uint8_t* w2c  = base + w1_code_bytes_ + w1_scale_bytes_;
        const uint8_t* w2s  = w2c + w2_code_bytes_;

        if (!pf_exact_) {
            if ((int)mid_q.size() < cnt * ng_fe) mid_q.resize((size_t)cnt * ng_fe);
            // Loop-interchanged W1: each 128-row weight slab (48 KiB) stays hot in L1/L2 across ALL cnt tokens!
            for (int g = 0; g < ng_fe; ++g) {
                const int r_base = g * 128;
                for (int c = 0; c < cnt; ++c) {
                    const int tok = pf_toks_[job.offset + c];
                    const QActPacked4* xq = xq_all + (size_t)tok * ng_ld;
                    for (int r = 0; r < 128; r += 4) {
                        mxfp4_matvec_4rows(base, w1s, xq, ld_, r_base + r, tmp128 + r, use_vnni_);
                    }
                    for (int r = 0; r < 128; r += 16) {
                        __m512 v = _mm512_load_ps(tmp128 + r);
                        _mm512_store_ps(tmp128 + r, fast_clamped_sqrelu_ps(v, clamp_, inv_clamp));
                    }
                    quantize_act_packed4(tmp128, 128, &mid_q[(size_t)c * ng_fe + g]);
                }
            }
            // Loop-interchanged W2: each 4-row weight slab (8.5 KiB) stays 100% in L1 cache across ALL cnt tokens!
            for (int r = 0; r < ld_; r += 4) {
                for (int c = 0; c < cnt; ++c) {
                    const int p = job.offset + c;
                    float* acc = acc_base + (size_t)pf_toks_[p] * ld_;
                    const float wt = pf_wts_[p];
                    float tmp4[4];
                    mxfp4_matvec_4rows(w2c, w2s, &mid_q[(size_t)c * ng_fe], fe_, r, tmp4, use_vnni_);
                    acc[r + 0] += wt * tmp4[0];
                    acc[r + 1] += wt * tmp4[1];
                    acc[r + 2] += wt * tmp4[2];
                    acc[r + 3] += wt * tmp4[3];
                }
            }
        } else {
            if ((int)mid_f32.size() < cnt * fe_) mid_f32.resize((size_t)cnt * fe_);
            for (int r = 0; r < fe_; ++r) {
                const uint8_t* crow = base + (size_t)r * (ld_ / 2);
                const uint8_t* srow = w1s  + (size_t)r * (ld_ / 32);
                for (int c = 0; c < cnt; ++c) {
                    const float* xt = pf_x_ + (size_t)pf_toks_[job.offset + c] * ld_;
                    float v = mxfp4_dot_row_f32(crow, srow, xt, ld_);
                    if (clamp_ > 0.0f) v = clamp_ * tanhf(v * inv_clamp);
                    mid_f32[(size_t)c * fe_ + r] = (v > 0.0f) ? (v * v) : 0.0f;
                }
            }
            for (int r = 0; r < ld_; ++r) {
                const uint8_t* crow = w2c + (size_t)r * (fe_ / 2);
                const uint8_t* srow = w2s + (size_t)r * (fe_ / 32);
                for (int c = 0; c < cnt; ++c) {
                    const int p = job.offset + c;
                    float v = mxfp4_dot_row_f32(crow, srow, &mid_f32[(size_t)c * fe_], fe_);
                    acc_base[(size_t)pf_toks_[p] * ld_ + r] += pf_wts_[p] * v;
                }
            }
        }
    }
}

void CpuMoEWorker::run_prefill_async(const PrefillExpertJob* jobs, int n_jobs,
                                     const int32_t* pair_toks, const float* pair_wts,
                                     const float* x_in, float* y_out, int T, bool exact_f32)
{
    size_t need_xq = (size_t)T * (ld_ / 128) * sizeof(QActPacked4);
    if (need_xq > pf_xq_cap_) {
        void* p = aligned_alloc64(need_xq);
        if (!p) throw std::bad_alloc();
        if (pf_xq_) aligned_free64(pf_xq_);
        pf_xq_ = p;
        pf_xq_cap_ = need_xq;
    }
    size_t need_part = (size_t)n_threads_ * T * ld_ * sizeof(float);
    if (need_part > pf_partial_cap_) {
        float* p = (float*)aligned_alloc64(need_part);
        if (!p) throw std::bad_alloc();
        if (pf_partial_) aligned_free64(pf_partial_);
        pf_partial_ = p;
        pf_partial_cap_ = need_part;
    }
    pf_jobs_   = jobs;
    pf_n_jobs_ = n_jobs;
    pf_toks_   = pair_toks;
    pf_wts_    = pair_wts;
    pf_x_      = x_in;
    pf_y_      = y_out;
    pf_T_      = T;
    pf_exact_  = exact_f32;
    prefill_req_.fetch_add(1, std::memory_order_release);
}

void CpuMoEWorker::wait_prefill() {
    uint64_t target = prefill_req_.load(std::memory_order_relaxed);
    while (prefill_ack_.load(std::memory_order_acquire) < target) {
        _mm_pause();
    }
}

} // namespace mistral5
