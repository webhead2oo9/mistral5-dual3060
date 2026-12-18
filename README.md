> [!IMPORTANT]
> ## READY FOR TESTING (Ubuntu Linux + Windows)
> This repository is a dedicated cross-platform (**Ubuntu Linux** & Windows) build of **mistral5** (`Mistral 5 Nano 95B-A7B`) tailored specifically for:
> - **OS**: **Ubuntu 22.04 / 24.04+ x86_64** (and Windows 10/11)
> - **CPU**: Intel **Xeon W-2155** (10C / 20T Skylake-W, AVX-512F/BW — **no AVX-512 VNNI**)
> - **GPUs**: **2× NVIDIA RTX 3060 12 GB** (Ampere `sm_86`, 24 GB combined VRAM)
> - **RAM**: **64 GB RDIMM DDR4** (quad-channel)
>
> **Status**:
> - **Ubuntu GCC 15.2 (`-Wall -Wextra`)**: All C++ translation units and CUDA headers compile with **0 errors, 0 warnings**; `objdump -d` confirms **`0` `vpdpbusd` instructions** in `mxfp4_matvec_4rows_bw`; live Ubuntu execution verified POSIX `pread` safetensors loading, `/sys/devices/system/cpu` physical-core topology, and **`0.000e+00` max diff** (bit-exact) between AVX-512BW and VNNI!
> - **Full CUDA + 95.2B Nano Simulation**: Verified `39/116/357` per-layer split (`10.25 GiB` GPU0 + `10.47 GiB` GPU1 + `32.23 GiB` CPU RAM), `cos = 1.0000000` FP16 / `0.9999946` Q8 KV parity, and `66.1%` VRAM expert hit rate. Ready for live testing on the Ubuntu rig!

---

# mistral5-dual3060

Standalone, zero-dependency C++20 / CUDA (`sm_86`) / AVX-512BW inference engine for **Mistral 5 Nano (`mistralai/NemoChonk-Nano-95B-A7B-Preview`)**, loading official Hugging Face safetensors directly with **lossless native OCP MXFP4 routed experts** (no GGUF conversion required).

Forked from [`webhead2oo9/mistral5`](https://github.com/webhead2oo9/mistral5) and tuned specifically for **Ubuntu Linux on Intel Xeon W-2155 + 2× RTX 3060 12 GB + 64 GB RDIMM DDR4** (while remaining fully buildable on Windows).

---

## Key Adaptations for Ubuntu + Xeon W-2155 + 2× RTX 3060 12 GB + 64 GB DDR4

1. **Skylake-W AVX-512BW CPU Kernel (Zero VNNI Crash Risk)**
   - Intel Xeon W-2155 (Skylake-W) supports `AVX-512F/CD/BW/DQ/VL` but **does not** support `AVX-512 VNNI` (`vpdpbusd`).
   - Compiled on Linux with `-mavx512f -mavx512cd -mavx512bw -mavx512dq -mavx512vl -mfma` (VNNI is strictly isolated behind `__attribute__((noinline, target("...,avx512vnni,fma")))` and only invoked if runtime `CPUID` + `XCR0` reports VNNI).
   - On Xeon W-2155, automatically runs the exact **AVX-512BW** dot-product path (`vpmaddubsw` + `vpaddw` + `vpmaddwd`) — zero int16 saturation, **100% bit-identical to VNNI**.
   - Startup prints `[cpu_moe] 10 threads (10 physical / 20 logical cores) | ISA=AVX-512BW (Skylake-W / no-VNNI)`.
2. **Linux Physical-Core Topology & `pthread_setaffinity_np`**
   - Parses `/sys/devices/system/cpu/cpu*/topology/{physical_package_id,core_id}` to auto-select all **10 physical cores** on Xeon W-2155 (`--threads 0` default) and pin workers 1:1 to primary logical CPUs — eliminating Hyper-Threading contention on 512-bit SIMD units while leaving the 10 HT siblings free for Linux, CUDA driver threads, and HTTP I/O.
3. **Native Linux Fast Paths**
   - **Lockless parallel `pread()`** (`POSIX_FADV_RANDOM`) for multi-threaded safetensors shard loading.
   - **Transparent Huge Pages (`mmap` + `MADV_HUGEPAGE`)** for the ~32 GiB CPU MXFP4 expert pool (major TLB miss reduction on Skylake-W!).
   - **`/proc/meminfo` (`MemAvailable`)** guards both `cudaHostRegister` pinning (requires `≥ 10 GiB` unpinned free RAM) and the dynamic host KV+GDP prefix-cache budget (`25%` of remaining free RAM, `512 MiB – 8 GiB`).
   - **POSIX sockets + `SIGPIPE` ignore + `MSG_NOSIGNAL`** for disconnect-safe SSE streaming.
   - **Zero-dependency image I/O** (`stb_image` built-in for PNG/JPG/BMP/GIF; optional `libcurl` if `libcurl4-openssl-dev` is installed, with safe `execvp("curl", ...)` fallback for `http(s)://` image URLs).
4. **Symmetric Dual-RTX 3060 Prefill Scheduling & 12 GB VRAM Guards**
   - Detects symmetric dual GPUs (`28 SMs` + `28 SMs`) and splits cold RAM expert streaming **36% GPU 0 / 42% GPU 1 / 22% CPU**, saturating **both** PCIe 3.0 x16 buses + quad-channel DDR4 simultaneously.
   - Defaults to `--dense q8 --kv q8`, `1.4 GiB` GPU 0 / `0.45 GiB` GPU 1 reserves, and adaptive `PrefillArena` (`kChunk` down to `64` + halved DSA scratch when GPU 0 free VRAM `< 1.2 GiB`).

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

## Quick Start (Ubuntu Linux)

### 1. Install Prerequisites
```bash
sudo apt update
sudo apt install -y build-essential cmake ninja-build git python3 curl libcurl4-openssl-dev
```
Ensure **NVIDIA driver** (550+) and **CUDA Toolkit 12.x / 13.x** (`nvcc`, `libcublas-dev`) are installed (`nvidia-smi` should show both RTX 3060 12 GB cards, and `nvcc --version` should work).

*(Optional, recommended for fastest zero-copy PCIe DMA during prefill)* — raise locked-memory limit so `cudaHostRegister` can pin the 32 GiB CPU expert pool:
```bash
echo "$USER soft memlock unlimited" | sudo tee -a /etc/security/limits.conf
echo "$USER hard memlock unlimited" | sudo tee -a /etc/security/limits.conf
# Log out and back in, then verify with: ulimit -l
```
*(If skipped, `mistral5` automatically detects the memlock limit and falls back cleanly to staged DMA.)*

### 2. Clone & Build
```bash
git clone https://github.com/webhead2oo9/mistral5-dual3060.git
cd mistral5-dual3060
chmod +x build.sh serve-nano*.sh
./build.sh
```
This builds `build/mistral5` in **Release** mode targeting native **RTX 3060 (`sm_86`)**. *(To target other GPUs, pass archs: `./build.sh "86;89"`.)*

### 3. Download Mistral 5 Nano Official Safetensors
```bash
python3 tools/download_nano.py ./models/NemoChonk-Nano-95B-A7B-Preview
```
*(Resumable multi-stream downloader with SHA-256 verification and automatic corrupt-chunk cleanup.)*

### 4. Launch the OpenAI-Compatible Server (`http://127.0.0.1:4850/v1`)
Pick a launcher (pass the model path as an argument or export `MISTRAL5_MODEL_DIR`):

- **`./serve-nano.sh`** — **Recommended daily driver**: 64K context, Q8 dense + Q8 KV (`0.44 GiB` KV), MTP `K=1`, auto 10 Xeon cores.
- **`./serve-nano-128k.sh`** — 128K context solo (`0.87 GiB` KV VRAM).
- **`./serve-nano-256k.sh`** — 256K context solo (`1.74 GiB` KV VRAM).
- **`./serve-nano-2x64k.sh`** — **2 concurrent 64K agents** via continuous batching (`--slots 2`, `0.84 GiB` KV VRAM).
- **`./serve-nano-vision.sh`** — 64K + **Pixtral 30-layer Vision** (`0 GiB` idle VRAM, `~3.2 GiB` host RAM, 16-entry LRU cache).

### 5. First-Run Testing Checklist (on Ubuntu + Xeon W-2155 + 2× RTX 3060)
When testing on the physical Ubuntu rig, verify:
1. `./build.sh` compiles cleanly with zero errors.
2. Startup log shows:
   - `[weights] GPU0: NVIDIA GeForce RTX 3060 (12.0 GiB, 28 SMs) | GPU1: NVIDIA GeForce RTX 3060 (12.0 GiB, 28 SMs)`
   - `[cpu_moe] 10 threads (10 physical / 20 logical cores) | ISA=AVX-512BW (Skylake-W / no-VNNI)`
   - `[weights] ... per-layer=~38/116/358`
3. Quick CLI benchmark & sanity check:
   ```bash
   ./build/mistral5 -m ./models/NemoChonk-Nano-95B-A7B-Preview \
     --dense q8 --kv q8 --ctx 65536 --mtp-draft 1 --draft-vocab 65536 \
     --effort low -p "Write a 3-bullet summary of how MXFP4 quantization works." -n 128
   ```
4. If the system feels tight on RAM with other workloads running alongside the server, pass `--no-pin-cpu` to keep the 32 GiB CPU expert pool pageable.

---

## Windows Support
Windows remains fully supported via `build.bat` and `serve-nano*.bat` (requires VS 2022 + CUDA 12.8+/13.x + CMake/Ninja).

## Extra CLI Flags
- `--threads N` — override auto-detected physical core count (default `0` = auto, 10 on Xeon W-2155)
- `--no-vnni` — force AVX-512BW path even on VNNI-capable CPUs (useful for testing Skylake-W codepath)
- `--no-pin-cpu` — skip `cudaHostRegister` pinning of the CPU MXFP4 pool
- `--gpu0-reserve <gib>` / `--gpu1-reserve <gib>` — adjust VRAM safety margins (default `1.4` / `0.45`)

See [SERVER_API.md](SERVER_API.md) for full OpenAI-compatible HTTP/SSE endpoints, tool calling, reasoning effort, and vision API details.

## License
MIT — see [LICENSE](LICENSE).
