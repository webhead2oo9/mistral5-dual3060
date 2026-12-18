# Mistral 5 Nano ("NemoChonk") — Benchmarks & Test Log

## 1. Environment

| Item | Value |
|---|---|
| GPU 0 | RTX 4090, 24,564 MiB (`sm_89`), drives display (~21.0 GiB free at idle), PCIe 4.0 x16 |
| GPU 1 | RTX 3060, 12,288 MiB (`sm_86`), headless (~12.1 GiB free), PCIe 4.0 x16 |
| CPU | AMD Ryzen 9 7950X3D (16C/32T, Zen 4 AVX-512 VBMI + VNNI) |
| RAM | 96 GB DDR5-6000 |
| Storage | `E:` Crucial T700 Gen5 NVMe (67.4 GiB free), `D:` Samsung 970 EVO Plus (110.5 GiB free), `C:` Samsung 970 EVO Plus (225.4 GiB free) |
| OS / Toolchain | Windows 11, CUDA 13.3, MSVC VS 2022 (`/arch:AVX512`), CMake + Ninja |

---

## 2. Phase 0 Hardware Microbenchmarks (`tools/hwprobe.exe`)

Measured 2026-12-17 on exact Mistral 5 Nano expert shapes (`w1 [4096, 768]` + clamped sqrelu + `w2 [768, 4096]`, native OCP MXFP4 = `3.1875 MiB` / `3,342,336 B` per expert).

### 2.1 CPU 7950X3D AVX-512 VNNI MXFP4 (Cold 3.2 GiB DDR5 Pool, 16 Physical Threads)

First-draft kernel (3 spin barriers per call, scalar `tanhf`, no prefetch):

| Active Experts | Bytes Read | Time / Layer | Effective BW | × 28 Layers |
|---:|---:|---:|---:|---:|
| 1 | 3.19 MiB | 94.8 µs | 35.3 GB/s | 2.65 ms |
| 2 | 6.38 MiB | 158.7 µs | 42.1 GB/s | 4.44 ms |
| 3 | 9.56 MiB | 228.3 µs | 43.9 GB/s | 6.39 ms |
| 4 | 12.75 MiB | 285.1 µs | 46.9 GB/s | 7.98 ms |
| 5 | 15.94 MiB | 342.0 µs | 48.9 GB/s | 9.57 ms |
| 10 | 31.88 MiB | 640.5 µs | 52.2 GB/s | 17.93 ms |

*Note: 16 physical threads (`1 per core`) is consistent and avoids SMT contention spikes seen at 32 threads.*

### 2.2 GPU DP4A MXFP4 (`sm_89` 4090 & `sm_86` 3060)

First-draft register-only LUT + `__dp4a` kernel (unoptimized W2 serial loop over `n_active`):

| Active Experts | Bytes | RTX 4090 (µs / GB/s) | RTX 3060 (µs / GB/s) |
|---:|---:|---:|---:|
| 1 | 3.19 MiB | 33.3 µs (100 GB/s) | 27.3 µs (122 GB/s) |
| 2 | 6.38 MiB | 36.4 µs (184 GB/s) | 45.7 µs (146 GB/s) |
| 4 | 12.75 MiB | 37.8 µs (354 GB/s) | 79.6 µs (168 GB/s) |
| 6 | 19.12 MiB | 43.1 µs (465 GB/s) | 114.4 µs (175 GB/s) |
| 8 | 25.50 MiB | 46.8 µs (572 GB/s) | 149.4 µs (179 GB/s) |
| 10 | 31.88 MiB | 48.9 µs (683 GB/s) | 184.1 µs (182 GB/s) |

### 2.3 Windows WDDM Mapped-Pinned Spin-Sync Roundtrip (3 KiB Latent In + 3 KiB Output Out)

| Path | Roundtrip / Layer | × 28 Layers |
|---|---:|---:|
| 4090 ↔ CPU (pinned flag + spin thread) | **19.16 µs** | **0.54 ms** |
| 4090 ↔ 3060 (persistent CUDA worker kernel) | **22.45 µs** | **0.63 ms** |

**Takeaway:** 3-way intra-layer Shortcut-MoE parallelism (4090 + 3060 + 7950X3D) has negligible sync overhead (<0.7 ms/token total) and overlaps CPU DDR5 expert execution directly behind the 4090's GDP/SDSA + Shared Expert window.

---

## 3. Phase 2 Parity & First Real 95B Baseline (`mistral5.exe`)

### 3.1 Mini-Model 3-Way Parity (`data/mini_ckpt`, 5 GPU0 + 5 GPU1 + 6 CPU per layer)

| Mode | Trunk Argmax | Trunk Max Abs Diff | Trunk Min Cosine | MTP Argmax | MTP Max Abs Diff | MTP Min Cosine |
|---|---:|---:|---:|---:|---:|---:|
| Exact F32 MXFP4 (3-way) | **8 / 8** | `4.52e-4` | **1.0000000** | **8 / 8** | `3.94e-4` | **1.0000000** |
| Fast DP4A + AVX-512 VNNI (3-way) | 7 / 8 | `5.56e-1` *(1 DSA tie)* | `0.9884` (`0.99999` non-tie) | 7 / 8 | `3.21e-1` | `0.9940` (`0.99999` non-tie) |

### 3.2 Real 95.2B Mistral 5 Nano (`mistralai/NemoChonk-Nano-95B-A7B-Preview`, Lossless BF16 Dense + OCP MXFP4 Experts)

Expert split: `GPU0 = 4,002 (12.46 GiB)` | `GPU1 = 3,364 (10.47 GiB)` | `CPU = 7,482 (23.29 GiB)` (`138 / 116 / 258` per layer across 29 MoE layers incl. MTP). Load time: `35.7–38.3 s`.

| Build / Optimization Stage | Decode (tok/s) | ms / tok | Notes |
|---|---:|---:|---|
| Phase 2 initial (before PCIe broadcast & GDP unroll fix) | 11.99 | 83.4 | 14K threads re-reading PCIe metadata + dynamic GDP `col[128]` spill |
| Phase 2 + GPU1 metadata cache + compile-time GDP unroll | **42.04** | **23.8** | 3.51× speedup; lossless BF16 dense, eager launches (no CUDA Graph yet), static 50% VRAM split |
| Phase 3a: `--dense bf16` + CUDA Graph + fused AVX-512 (2-barrier Padé tanh) | **56.27** | **17.8** | Byte-identical output to Phase 2; +34% from CUDA Graph + fused CPU kernel |
| Phase 3a: `--dense q8` + CUDA Graph + fused AVX-512 | **67.48** | **14.8** | `177/116/219` split (57.2% VRAM); +3.5 GiB VRAM for +1,131 GPU0 experts; mini-oracle cos=`0.99990` |
| Phase 3b: `--dense q8` + DP4A Q8S + parallel W2 + hot-expert VRAM cache (400 tok C++ coding) | **75.22** | **13.3** | VRAM hit rate jumped `57.2% → 75.8–88.2%` (CPU down to 11.8–21%); eager 1-tok profile: `gdp=5.74, route=3.08, sdsa=2.79, shared=1.77, gpu0_moe=1.72, join_wait=2.55, head=1.17 ms` |
| Phase 4: `--dense q8` + Split-K Flash-Decoding SDSA (`16×16=256` blocks) + CUDA Graph (`K=0` plain) | **80.96** | **12.4** | `176/116/220` split (`1.40 GiB` GPU0 display headroom); constant-time attention up to full `topk=2048` |
| Phase 4: `--dense q8` + Native MTP Speculative Decoding (`--mtp-draft 1 --draft-vocab 65536`) + Split-K SDSA (1,000 tok C++20 SPSC) | **89.56** | **11.16** | `613` rounds, `avg_acc=0.63/1` (`1.63 tok/rnd`, `18.2 ms/rnd`), `VRAM=82.6%` (`CPU=17.4%`), `mtp_step=0.63 ms/draft`; **7.47×** total speedup over Phase 2 baseline! |

### 3.3 Phase 4 MTP Speculative Parity & `K=0..3` Sweep

- **Mini-oracle (`data/mini_ckpt`, exact F32 3-way + Split-K SDSA)**:
  - Trunk argmax: **`8/8`** (`mad=4.535e-4`, `cos=1.0000000`)
  - MTP argmax: **`8/8`** (`mad=3.907e-4`, `cos=1.0000000`)
  - Speculative equivalence (`spec_round(K=1,2,3)` vs plain `step()`): **`16/16` exact match** for BOTH greedy (`temp=0`) AND coupled seeded stochastic sampling (`temp=1.0, min_p=0.005, seed=42`)!
- **Real 95.2B Nano `mtp_step` latency (`--dense q8`)**: `1.52 ms` (full `262,144` vocab), `0.63 ms` (`--draft-vocab 65536`), `0.48 ms` (`--draft-vocab 32768`).
- **Why `K=1` is the optimal default on 3-way CPU-offloaded MoE**: Each additional verify token amortizes dense weights `O(1)` while DDR5 cold-expert traffic scales with active CPU experts (`~5 ms/extra tok`). Thus `K=1` (`T=2` verify) peaks at **`89.56 tok/s`** sustained over 1,000 tokens, while `K=2, 3` remain selectable via `--mtp-draft 2|3` for high-acceptance code-editing / JSON workloads.

---

## 4. Dense Weight Precision Comparison (Real 95.2B Nano, MTP `K=1`, Lossless OCP MXFP4 Experts)

Same prompt (`"Write a concise lock-free C++20 SPSC ring buffer header with acquire/release atomics."`, `--mtp-draft 1 --draft-vocab 65536 --temp 0.0 -n 256`):

| Dense Mode | Expert Split (GPU0 / GPU1 / CPU) | GPU0 Free VRAM | Decode (tok/s) | ms / rnd | MTP Avg Acc | VRAM Hit Rate |
|---|---|---:|---:|---:|---:|---:|
| `--dense bf16` (100% lossless) | `136 / 116 / 260` (3,944 / 3,364 / 7,540) | `1.46 GiB` | **69.97** | `22.6 ms` | `0.58 / 1` | `74.6%` |
| `--dense mxfp8` | `149 / 116 / 247` (4,321 / 3,364 / 7,163) | `1.41 GiB` | **75.47** | `21.2 ms` | `0.60 / 1` | `76.3%` |
| `--dense q8` (DP4A Q8S, default) | `176 / 116 / 220` (5,104 / 3,364 / 6,380) | `1.42 GiB` | **87.60** *(89.56 @ 1K tok)* | `18.6 ms` | `0.63 / 1` | `77.4%` *(82.6% @ 1K tok)* |

---

## 5. Phase 5a — Batched Prefill & Hybrid KV+GDP Prefix Cache

### 5.1 Mini-Oracle Parity (`data/mini_ckpt`, exact F32 3-way)
- `prefill T=8`: `pick=60/60`, `cos=0.9999920`
- `mtp_after_pf`: `pick=223/223`, `cos=0.9999945`
- `prefix cache`: `matched=4/4`, `pick=60/60`, `cos=1.0000000`

### 5.2 Real 95.2B Nano Prefill Optimization Progression (`--dense q8`, 1,536-token prompt)

| Optimization Stage | Prefill (tok/s) | 1,536-tok Wall Time | Notes |
|---|---:|---:|---|
| Initial batched prefill (`kChunk=256`, DP4A MoE, scalar CPU loop) | 252.41 | 6.085 s | CPU AVX-512 bottlenecked (`1,627 ms` wait) |
| L1-tiled AVX-512 CPU prefill | 337.72 | 4.548 s | +34% from L1 tiling |
| `kChunk=1024` + cuBLAS BF16 Tensor Core MoE + single-GPU PCIe streaming | 790.00 | 1.944 s | 3.13× over initial prefill |
| `kChunk=1536` + **Dual-PCIe 4.0 x16 streaming** (40% → 4090, 28% → 3060, 32% → 16C CPU) | **891.88** | **1.722 s** | **3.53×** speedup; near-perfect 3-way balance (`gpu1_wait=82ms, cpu_wait=3ms`) |

### 5.3 Hybrid KV + GDP Prefix Cache Latency (Real 95.2B Nano)
- Snapshot save (1,536 tokens, 5 FP16 SDSA KV slots + 24 GDP recurrent states): **`13.5 ms`**
- Snapshot restore (1,536 tokens): **`2.4–2.9 ms`**
- Multi-turn chat server test (761-tok Turn 2 sharing 730-tok prefix): **`730/761` cached tokens**, total turn latency **`0.92 s`** (`111.8 tok/s` decode).

---

## 6. Phase 5b — Pixtral 30-Layer Vision Encoder (`--vision`, `--image`)

- **Model**: 30-layer Pixtral ViT (`2048` dim, `16` heads, `14×14` patch, interleaved complex 2D RoPE) + `pre_mm_projector_norm` + `F.unfold` 2×2 `PatchMerger` + tanh-GELU `vision_language_adapter` (`2048 → 3072`).
- **Memory**: Loaded into host RAM (~3.11 GiB) in **`1.75 s`** with **`0 GiB` permanent VRAM** (streams layer-by-layer through RTX 4090 cuBLAS BF16 Tensor Cores on demand; 16-image LRU cache).
- **End-to-End Test (`560×392` PNG: red circle left, blue square right, `"MISTRAL 5"` pixel text)**:
  - Encode latency: **`832.2 ms`** (`20×14` merged grid = `294` vision tokens)
  - CLI output: *"A red circle on the left, a blue square on the right, and black pixelated text reading **“MISTRAL 5”** on a white background."* (`86.67 tok/s`)
  - OpenAI `/v1/chat/completions` (`data:image/png;base64,...`): *"Text: **MISTRAL 5** / Shapes: **Red circle**, **Blue square**"* (`106.7 tok/s`, `2.71 s` total)

---

## 7. Phase 6 — Production OpenAI HTTP/SSE Server & Long-Context DSA NIAH Verification

### 7.1 OpenAI HTTP/1.1 + SSE Endpoint Suite (`mistral5 serve --ctx 16384 --dense q8 --mtp-draft 1 --vision`)

| Test Case | Endpoint | Result | Key Metrics |
|---|---|---|---|
| Health & model listing | `GET /health`, `GET /v1/models` | **PASS** | Model loaded + vision active |
| Tokenizer & template | `/tokenize`, `/detokenize`, `/apply-template` | **PASS** | Exact Tekken v15 roundtrip & Mistral 5 template |
| Chat completion (turn 1) | `POST /v1/chat/completions` | **PASS** | `[THINK]` split into `reasoning_content` + `content`; `76.7 tok/s` |
| Multi-turn prefix cache (turn 2) | `POST /v1/chat/completions` | **PASS** | **`730/761` cached tokens**, `0.92 s` wall, **`111.8 tok/s`** decode |
| SSE streaming (`include_usage`) | `POST /v1/chat/completions` | **PASS** | `73` SSE chunks + `[DONE]` + `usage.timings`, **`104.2 tok/s`** |
| Tool calling (`get_weather`) | `POST /v1/chat/completions` | **PASS** | `finish_reason="tool_calls"`, `{"city":"Tokyo","unit":"celsius"}` |
| Multimodal `image_url` (base64) | `POST /v1/chat/completions` | **PASS** | Exact text + shape/color recognition, **`106.7 tok/s`** |
| Raw short completion (6 toks) | `POST /v1/completions` | **PASS** | `" Paris. It is the largest city in France..."` |

### 7.2 Needle-in-a-Haystack Long-Context DSA Recall (`dsa_topk = 2048` exceeded by up to 6.3×)

Verified live through `mistral5 serve` (`--dense q8 --mtp-draft 1 --ctx 16384 --temp 0.0`):

| Context Length | Needle Depth | Expected Passkey | Model Output | Prefill (tok/s) | Decode (tok/s) | Wall Time | Status |
|---:|---:|---|---|---:|---:|---:|---|
| **4,327 tokens** (2.1× `dsa_topk`) | 20% | `COBALT-9184-ZEPHYR` | `COBALT-9184-ZEPHYR` | **1,345.0** *(3.22 s)* | **83.2** | `4.00 s` | **PASS** |
| **8,595 tokens** (4.2× `dsa_topk`) | 50% | `QUARTZ-4472-ORION` | `QUARTZ-4472-ORION` | **1,729.3** *(4.97 s)* | **82.7** | `5.72 s` | **PASS** |
| **12,816 tokens** (6.3× `dsa_topk`) | 15% | `AMBER-8305-VEGA` | `AMBER-8305-VEGA` | **1,677.2** *(7.64 s)* | **87.9** | `8.66 s` | **PASS** |

---

## 8. Phase 7 — Mega-Context & High-Throughput Prefill Optimization (`12K → 512K` Context)

### 8.1 Engineering Optimizations Applied (Zero Quality Loss, `mini_ckpt` Exact Parity `cos=1.0000000`)
1. **Compact Pinned Cold Expert Pool (`cudaHostRegisterPortable`)**: Shrunk `h_pool_cpu` from `46.2 GiB` pageable → `~20.0 GiB` page-locked (saving **~26 GiB RAM**) with 4-slot GPU-side async PCIe 4.0 x16 DMA rings on both GPUs (eliminating single-thread `std::memcpy` and 3× DDR5 bandwidth amplification).
2. **Aliased `PrefillArena` + WDDM-Safe Dynamic `kChunk = 3072`**: Reuses mutually-exclusive Route / GDP / SDSA / FFN / MTP scratch in one union buffer + in-place GDP conv/gate-norm, halving full cold-expert DDR5 sweeps while keeping `~690–750 MiB` GPU 0 VRAM free for Windows display.
3. **Dedicated Persistent GPU 1 Prefill Submission Thread**: Eliminated ~2.2 s of Windows WDDM command-queue host blocking on the main thread (`route`: `2,638 ms → 145 ms`, **18× faster**).
4. **4-Stream Concurrent Expert Execution + Fused W1+W2 MXFP4 Dequant**: Dispatches 4 experts simultaneously across `moe_streams_[0..3]` + `moe_cublas_[0..3]` to saturate all 128 SMs of RTX 4090 even at small per-expert token counts (`count ≈ 50–80`), cutting 35K+ WDDM launches.
5. **Tensor-Core FP16 DSA Scoring + 512-Thread 3-Pass Warp-Aggregated (`__match_any_sync`) Radix Top-K + 1-Pass Full-Chunk MQA `<256>` Flash-Prefill**:
   - Crushed `dsa_tk` at 100K context **23.6×** (`22,395 ms → 950.5 ms`)!
   - Full-chunk `sdsa_av` (`3,072` blocks in one launch) kept 100% SM saturation all the way to 512K (`18.8 s` at 512K vs `39.6 s` at 300K before the fix!).
6. **256-Block / 16-Register Exact FP32 `gdp_recur_prefill_kernel` + 4× Unrolled MLP `conv1d_silu_k4`**:
   - Cut `gdp_recur` **3.5×** (`2,026 ms → 583 ms`) and `gdp_conv` **2.4×** (`524 ms → 219 ms`) with zero register spills.

### 8.2 Real 95.2B Nano Diverse-Text Prefill & Prefix-Cache Scaling (`12K` to `512K` Tokens, `--dense q8`)

| Context (`n_tokens`) | Expert Split (4090 / 3060 / CPU) | GPU0 Free During Prefill | Prefill Speed | Wall Time | Prefix Save | Prefix Restore |
|---:|---|---:|---:|---:|---:|---:|
| **12,288** *(before Phase 7)* | `175 / 116 / 221` | `1.1 GiB` | `~769 tok/s` | `16.67 s` | `42.0 ms` | `9.2 ms` |
| **12,288** *(Phase 7 final)* | `174 / 116 / 222` | `751.5 MiB` | **1,871.9 tok/s** | **6.56 s** | `30.8 ms` | **9.4 ms** |
| **102,400 (100K)** | `161 / 116 / 235` (`21.2 GiB` pinned) | `691.5 MiB` | **1,892.9 tok/s** | **54.10 s** | `234.4 ms` | **62.4 ms** |
| **307,200 (300K)** *(FP16 KV, pre-full-chunk `sdsa_av`)* | `139 / 116 / 257` (`23.2 GiB` pinned) | `739.5 MiB` | **1,482.7 tok/s** | **207.19 s** | `712.9 ms` | **204.4 ms** |
| **512,000 (500K)** *(FP16 KV, FP32 DSA)* | `114 / 116 / 282` (`25.5 GiB` pinned) | `687.5 MiB` | **1,365.4 tok/s** | **374.99 s** | `1,327.4 ms` | **346.0 ms** |
| **512,000 (500K)** *(`--kv q8` + FP16 multi-block DSA)* | `137 / 116 / 259` (`23.4 GiB` pinned, `3.52 GiB` KV) | `678.4 MiB` | **1,826.4 tok/s** | **280.34 s** | `658.7 ms` | **207.5 ms** |
| **1,048,576 (1M window)** *(`--kv q8`, 12K prefill check)* | `99 / 116 / 297` (`26.8 GiB` pinned, `7.03 GiB` KV) | `1.37 GiB` *(init)* | **1,634.5 tok/s** | `7.52 s` *(12K)* | `31.6 ms` | **6.7 ms** |

*Note: At 512,000 tokens, `--kv q8` + FP16 multi-block DSA produced the **exact same next token (`39109`)** as FP16 KV + FP32 DSA, cut `dsa_tk` **4.8×** (`86.6 s → 18.0 s`), cut `dsa_sc` **2.0×** (`56.2 s → 28.9 s`), and passed `mini_ckpt` parity at `cos = 0.9999970` + live 4K/8K/12K NIAH 3/3 verbatim.*

---

## 9. Real-World Multi-Turn Stress Test (`--dense q8 --kv q8 --mtp-draft 1 --vision`, Official `temp=1.0, top_p=1.0, min_p=0.005`)

All 6 multi-turn suites were executed end-to-end against `mistral5 serve --ctx 65536 --dense q8 --kv q8 --mtp-draft 1 --draft-vocab 65536 --vision` using Mistral 5's officially recommended sampling defaults (`temperature=1.0`, `top_p=1.0`, `min_p=0.005`):

| Suite | Workload | Turns | Prefix Cache Hit | Decode Speed | Verified Result |
|---|---|---:|---:|---:|---|
| **1. Stateful Python Engineering** | Implement `LRUCache` → `exec()` unit test → extend w/ TTL, injectable clock & `stats()` → `exec()` unit test → debug 2 bugs in `RateLimiter` → 3-bullet cross-turn summary | 4 | `1,128 / 1,392` | `95.6 – 99.5 tok/s` | **PASS** (100% unit tests + both bugs + exact recall) |
| **2. 20K Multi-Fact Synthesis** | 4 incident reports scattered at 10/35/65/90% across 18.3K tokens → exact totals (`130 min`, `$56,000`) → Turn 2 cost/min reasoning (`US-East-2`, `$800/min`, `Marcus Chen`) | 2 | **`18,288 / 18,540`** | `77.9 – 78.7 tok/s` *(pre `1,708 tok/s`)* | **PASS** (exact retrieval, zero drift, `4.04 s` cached Turn 2) |
| **3. Parallel Tool Calling + Math** | Parallel `get_quote(ZYPH)` + `get_quote(QORX)` → compute exact dollar & percentage spread (`$24.25`, `20.51%`) | 2 | `123 / 192` | `93.9 – 94.8 tok/s` | **PASS** (both parallel calls + exact grounded arithmetic) |
| **4. Anti-Hallucination Check** | Fictional `ZephyrCore-X9` datasheet: 2 answerable specs + 1 unanswerable L3 cache spec | 1 | — | **`106.0 tok/s`** | **PASS** (exact specs; explicitly refused to guess L3 cache) |
| **5. High-Temp (`1.0`) Long-Form + Revision** | 401-word 4-section WAL design note (`max_6gram_repeat=1`) → Turn 2 exact packed C `WalHeader` struct (`22 bytes`, `_Static_assert`s matching Turn 1 fields) | 2 | `124 / 694` | `89.3 – 100.6 tok/s` | **PASS** (zero repetition loops, exact byte offsets) |
| **6. Multi-Turn Pixtral Vision** | Base64 PNG color/position ID → Turn 2 horizontal-mirror spatial reasoning (`Red left / Blue right` → `Blue left`) | 2 | — | **`100.8 – 109.2 tok/s`** | **PASS** (exact visual & spatial follow-up) |

---

## 10. Phase 8 — Multi-Slot Continuous Batching (`--slots 4`: 4×64K & 4×256K Concurrent Agents)

- **Parity (`mini_ckpt`, 4 concurrent slots mixing dense SDSA, sparse DSA, dense→sparse mid-batch transitions, and mixed greedy + stochastic `SampleParams`)**: **`52/52` exact token-for-token match** across both FP16 KV and Q8_0 KV (including 3-way GPU 0 + GPU 1 + CPU execution and `slot0_mtp_valid=yes`).
- **Architecture**: Multi-slot GDP + SDSA/DSA + 4-pass radix-256 top-k `_batch` kernels captured in per-`(B, sparse_bucket)` **CUDA Graphs (`batch_graphs_`)**, shared 1-slot MTP KV buffer (`6.45 GiB` total KV for 4 × 256K `--kv q8`), solo `B=1` automatic MTP `K=1` fast path, and `1024`-token interleaved chunked prefill.

### Live 95.2B Nano Parallel Agent Benchmarks (`--dense q8 --kv q8 --mtp-draft 1 --vision`, `temp=1.0, min_p=0.005`)

| Server Config | Expert Split (4090/3060/CPU) | KV VRAM (Free) | B=1 Solo (MTP) | B=2 Parallel (per stream) | B=4 Steady-State (per stream / peak agg) | 3 Decode + Staggered 10K NIAH |
|---|---|---|---:|---:|---:|---|
| **`--slots 4 --ctx 65536`** | `~155 / 116 / 241` | `1.61 GiB` | **`80.0 tok/s`** | **`49.7 – 56.9 tok/s`** (`~100+` agg) | **`33.1 – 37.7 tok/s`** (**`~151 tok/s`** peak / `132.4` wave) | **PASS** (`FALCON-7741-SIGMA`, zero bleed) |
| **`--slots 4 --ctx 262144` (4×256K)** | **`104 / 116 / 292`** (`26.4 GiB` pinned) | **`6.45 GiB`** (`1.39 GiB` free) | **`70.6 tok/s`** | **`45.1 – 50.2 tok/s`** (`~95+` agg) | **`29.6 – 33.3 tok/s`** (**`~133 tok/s`** peak / `118.5` wave) | **PASS** (`FALCON-7741-SIGMA`, zero bleed) |






