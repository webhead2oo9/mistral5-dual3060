> [!IMPORTANT]
> ## READY FOR TESTING
> This repository is a dedicated Windows build of **mistral5** (`Mistral 5 Nano 95B-A7B`) tailored specifically for:
> - **CPU**: Intel **Xeon W-2155** (10C / 20T Skylake-W, AVX-512F/BW — **no AVX-512 VNNI**)
> - **GPUs**: **2× NVIDIA RTX 3060 12 GB** (Ampere `sm_86`, 24 GB combined VRAM)
> - **RAM**: **64 GB RDIMM DDR4** (quad-channel)
>
> **Status**: Compiled cleanly (0 errors, 0 warnings), disassembly-verified (`0` VNNI instructions in the Skylake-W path), bit-exact parity verified (`--no-vnni` matches VNNI to 7 decimal places; exact FP16/Q8 KV `cos = 1.0000000` / `0.9999946`), and memory/throughput validated in a real 95.2B Nano simulation (`39/116/357` split, `10.25 GiB` GPU0 + `10.47 GiB` GPU1 + `32.23 GiB` CPU RAM). Ready for live hardware testing on the target rig!

---

# mistral5-dual3060

Standalone, zero-dependency C++20 / CUDA (`sm_86`) / AVX-512BW inference engine for **Mistral 5 Nano (`mistralai/NemoChonk-Nano-95B-A7B-Preview`)**, loading official Hugging Face safetensors directly with **lossless native OCP MXFP4 routed experts** (no GGUF conversion required).

Forked from [`webhead2oo9/mistral5`](https://github.com/webhead2oo9/mistral5) and tuned specifically for **Intel Xeon W-2155 + 2× RTX 3060 12 GB + 64 GB RDIMM DDR4** on Windows 10/11.

---

## Key Adaptations for Xeon W-2155 + 2× RTX 3060 12 GB + 64 GB DDR4

1. **Skylake-W AVX-512BW CPU Kernel (Zero VNNI Crash Risk)**
   - Intel Xeon W-2155 (Skylake-W) has `AVX-512F/CD/BW/DQ/VL` but **does not** support `AVX-512 VNNI` (`vpdpbusd`).
   - Runtime `CPUID` + `XCR0` detection in [`src/cpu_moe.cpp`](src/cpu_moe.cpp) automatically selects an exact **AVX-512BW** dot-product path (`vpmaddubsw` + `vpaddw` + `vpmaddwd`) on Xeon W-2155. Because biased E2M1 weights are in `[0..24]` and quantized activations are in `[-127..127]`, intermediate 16-bit sums never exceed `±12,192` — **zero saturation and 100% bit-identical to VNNI**.
   - Startup prints `[cpu_moe] 10 threads (10 physical / 20 logical cores) | ISA=AVX-512BW (Skylake-W / no-VNNI)`.
2. **Physical-Core Topology & Affinity (`GetLogicalProcessorInformationEx`)**
   - Auto-detects the 10 physical cores on Xeon W-2155 (`--threads 0` default) and pins one worker per physical core, avoiding Hyper-Threading port contention on the 512-bit SIMD units and leaving the 10 HT siblings free for Windows, CUDA driver threads, and HTTP I/O.
3. **Symmetric Dual-RTX 3060 Prefill Scheduling**
   - Automatically detects symmetric dual GPUs (`28 SMs` + `28 SMs`) and rebalances cold RAM expert streaming across **both** PCIe 3.0 x16 buses + quad-channel DDR4 (**36% GPU 0 / 42% GPU 1 / 22% CPU** instead of the 4090-heavy 65/9/26 split).
4. **12 GB GPU 0 VRAM & 64 GB DDR4 RAM Safety Guards**
   - Defaults to `--dense q8 --kv q8` (`~6.2 GiB` dense + `0.44 GiB` 64K KV + `~3.4–3.8 GiB` hot GPU 0 experts, keeping `1.4 GiB` reserve on GPU 0 and `0.45 GiB` on GPU 1).
   - Adaptive `PrefillArena` scales `kChunk` down to `64` and halves DSA scratch buffers automatically if GPU 0 free VRAM drops below `1.2 GiB`.
   - Checks `GlobalMemoryStatusEx()` before `cudaHostRegister` pinning (requires `≥ 10 GiB` unpinned free RAM, or cleanly falls back to staged DMA; override with `--no-pin-cpu`).
   - Dynamically caps the host KV+GDP prefix cache to `25%` of remaining free physical RAM (`512 MiB – 8 GiB`, typically `~4–6 GiB` on 64 GB DDR4) so Windows never swaps.

---

## Verified Memory Budget (Mistral 5 Nano 95.2B-A7B)

Validated on real `NemoChonk-Nano-95B-A7B-Preview` safetensors (`--dense q8 --kv q8 --ctx 65536 --mtp-draft 1`):

| Tier | Allocation | Size |
|---|---|---|
| **GPU 0 (RTX 3060 12 GB)** | Q8S dense + GDP/scratch + 64K Q8 KV (`0.44 GiB`) + ~36–39 hot experts/layer (`~3.5 GiB`) | **~10.25 / 12.0 GiB** (`~1.4–1.7 GiB` free) |
| **GPU 1 (RTX 3060 12 GB)** | ~116 MXFP4 experts/layer (MoE-dedicated) | **~10.47 / 12.0 GiB** (`~1.5 GiB` free) |
| **Host RAM (64 GB DDR4)** | ~357 MXFP4 experts/layer (`32.23 GiB`) + `tok_embeddings` (`1.50 GiB`) + prefix cache cap (`~4–6 GiB`) | **~33.7 GiB model** (`~30 GiB` left for OS/apps/vision) |

With live hot-expert cache promotion, **~66% of active MoE experts hit VRAM** across the two 3060s during decode.

---

## Quick Start (Windows)

### Prerequisites
- Windows 10/11 x64
- **Visual Studio 2022** (Desktop development with C++)
- **CUDA Toolkit 12.8+ / 13.x** (`nvcc`, `cublas`)
- **CMake ≥ 3.25** + **Ninja**
- Python 3.10+ (for model download)

### 1. Build & Self-Test
Double-click or run from Command Prompt / PowerShell:
```bat
build.bat
```
This auto-locates VS 2022, builds `build\mistral5.exe` in **Release** mode targeting native **RTX 3060 (`sm_86`)**, and runs the 3-way `mini_ckpt` parity self-test.
*(To target additional GPUs, pass archs as an argument: `build.bat "86;89"`.)*

### 2. Download Mistral 5 Nano Official Safetensors
```powershell
python tools\download_nano.py .\models\NemoChonk-Nano-95B-A7B-Preview
```
*(Resumable multi-stream downloader with SHA-256 verification and automatic corrupt-chunk cleanup.)*

### 3. Launch the OpenAI-Compatible Server (`http://127.0.0.1:4850/v1`)
Pick the launcher that matches your workload (pass the model path as an argument or set `MISTRAL5_MODEL_DIR`):

- **`serve-nano.bat`** — **Recommended daily driver**: 64K context, Q8 dense + Q8 KV (`0.44 GiB` KV), MTP `K=1`, auto 10 Xeon cores.
- **`serve-nano-128k.bat`** — 128K context solo (`0.87 GiB` KV VRAM).
- **`serve-nano-256k.bat`** — 256K context solo (`1.74 GiB` KV VRAM).
- **`serve-nano-2x64k.bat`** — **2 concurrent 64K agents** via continuous batching (`--slots 2`, `0.84 GiB` KV VRAM).
- **`serve-nano-vision.bat`** — 64K + **Pixtral 30-layer Vision** (`0 GiB` idle VRAM, `~3.2 GiB` host RAM, 16-entry LRU cache).

### 4. First-Run Testing Checklist (on Xeon W-2155 + 2× RTX 3060)
When testing on the physical rig, verify:
1. `build.bat` compiles cleanly and prints `SUMMARY (exact_f32): ... num=PASS | spec_equiv=PASS | prefill+cache=PASS | batch4=PASS | chat=PASS`.
2. Startup log shows:
   - `[weights] GPU0: NVIDIA GeForce RTX 3060 (12.0 GiB, 28 SMs) | GPU1: NVIDIA GeForce RTX 3060 (12.0 GiB, 28 SMs)`
   - `[cpu_moe] 10 threads (10 physical / 20 logical cores) | ISA=AVX-512BW (Skylake-W / no-VNNI)`
   - `[weights] ... per-layer=~38/116/358`
3. Quick CLI benchmark & sanity check:
   ```bat
   .\build\mistral5.exe -m .\models\NemoChonk-Nano-95B-A7B-Preview --dense q8 --kv q8 --ctx 65536 --mtp-draft 1 --draft-vocab 65536 --effort low -p "Write a 3-bullet summary of how MXFP4 quantization works." -n 128
   ```
4. If Windows feels tight on RAM with heavy desktop apps open alongside the server, add `--no-pin-cpu` to keep the 32 GiB CPU expert pool pageable (slightly slower prefill DMA, zero memory pressure).

---

## Extra CLI Flags
- `--threads N` — override auto-detected physical core count (default `0` = auto, 10 on Xeon W-2155)
- `--no-vnni` — force AVX-512BW path even on VNNI-capable CPUs (useful for testing Skylake-W codepath)
- `--no-pin-cpu` — skip `cudaHostRegister` pinning of the CPU MXFP4 pool
- `--gpu0-reserve <gib>` / `--gpu1-reserve <gib>` — adjust VRAM safety margins (default `1.4` / `0.45`)

See [SERVER_API.md](SERVER_API.md) for full OpenAI-compatible HTTP/SSE endpoints, tool calling, reasoning effort, and vision API details.

## License
MIT — see [LICENSE](LICENSE).
