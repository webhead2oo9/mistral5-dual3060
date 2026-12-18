# Mistral 5 Nano (`mistral5.exe`) — Server & CLI Reference

Standalone C++20 / CUDA / AVX-512 inference engine for **Mistral 5 Nano (`mistralai/NemoChonk-Nano-95B-A7B-Preview`)**, loading official safetensors directly with lossless OCP MXFP4 routed experts across **RTX 4090 (GPU 0) + RTX 3060 (GPU 1) + Ryzen 9 7950X3D AVX-512 (CPU)**.

---

## 1. Quick Launchers

| Script | Mode | Context | Port | Notes |
|---|---|---:|---:|---|
| `serve-nano.bat` | `--dense q8` + MTP `K=1` + Vision | 64K (~700 MiB KV) | `4850` | Recommended daily driver (`~85–110 tok/s` decode, `~1,870–1,890 tok/s` prefill) |
| `serve-nano-bf16.bat` | `--dense bf16` + MTP `K=1` + Vision | 64K (~700 MiB KV) | `4850` | 100% lossless BF16 dense weights + lossless MXFP4 experts |
| `serve-nano-256k.bat` | `--dense q8` + MTP `K=1` + Vision | 256K (~2.8 GiB FP16 KV) | `4850` | Long-context FP16 KV mode (`11.0 MiB / 1K toks`) |
| `serve-nano-512k.bat` | `--dense q8 --kv q8` + MTP `K=1` + Vision | 512K (~3.5 GiB Q8_0 KV) | `4850` | Mega-context mode (`6.87 MiB / 1K toks`, **`1,826 tok/s`** @ 512K; `--ctx 1048576` also fits full 1M in `7.03 GiB` KV!) |
| `serve-nano-4x256k.bat` | `--slots 4 --dense q8 --kv q8` + Vision | **4 × 256K** (`6.45 GiB` KV) | `4850` | Multi-agent continuous batching (`104/116/292` split, `~133 tok/s` peak aggregate @ B=4, `70.6 tok/s` solo MTP) |

*(Pass the model directory as an argument, e.g. `serve-nano.bat path\to\NemoChonk-Nano-95B-A7B-Preview`, or set `MISTRAL5_MODEL_DIR`.)*

---

## 2. CLI Subcommands & Flags

### Server Mode
```powershell
.\build\mistral5.exe serve `
  -m .\models\NemoChonk-Nano-95B-A7B-Preview `
  --alias mistral5-nano `
  --dense q8 `
  --mtp-draft 1 --draft-vocab 65536 `
  --vision `
  --ctx 65536 `
  --host 0.0.0.0 --port 4850
```

### One-Shot CLI Generation (Text or Vision)
```powershell
.\build\mistral5.exe `
  -m .\models\NemoChonk-Nano-95B-A7B-Preview `
  --dense q8 --mtp-draft 1 --draft-vocab 65536 `
  --image path\to\image.png `
  -p "Describe this image concisely." -n 256
```

### Key Flags

| Flag | Default | Description |
|---|---|---|
| `-m, --model <dir>` | *(required)* | Path to safetensors checkpoint directory (`params.json`, `tekken.json`, `*.safetensors`) |
| `--dense <bf16\|mxfp8\|q8>` | `bf16` | Dense weight quantization (`q8` recommended: DP4A Q8S frees +3.5 GiB VRAM for +1,100 hot experts) |
| `--kv <fp16\|q8>` | `fp16` | KV cache precision (`q8` uses block-32 Q8_0 K/V + FP16 `idxK`: 1.6× smaller KV, `cos=0.999997` vs FP32, fits up to 1M context) |
| `--mtp-draft <0..3>` | `1` (serve) / `0` (CLI) | Native MTP speculative draft steps (`1` is fastest on 3-way CPU-offloaded MoE) |
| `--draft-vocab <N>` | `0` (full 262k) | Truncate MTP draft LM head rows (`65536` cuts `mtp_step` from 1.52 ms to 0.63 ms) |
| `--vision` | off | Load Pixtral 30-layer ViT + 2×2 PatchMerger into host RAM (~3.11 GiB RAM, **0 VRAM idle**) |
| `--ctx <N>` | `8192` | Max context length per slot (up to `1048576`; `11.0 MiB` FP16 / `6.87 MiB` Q8_0 KV per 1K tokens) |
| `--slots <1..8>` | `1` | Concurrent continuous-batching slots (each slot has independent KV, GDP state, and `SampleParams`; solo `B=1` on slot 0 auto-uses MTP `--mtp-draft`, `B≥2` uses CUDA-Graphed `step_batch` + 1024-tok interleaved chunked prefill) |
| `--no-gpu1` / `--threads <N>` | off / `16` | Disable secondary GPU (`GPU 1`) or set AVX-512 CPU MoE worker thread count |
| `--no-graph` | off | Disable CUDA Graphs |
| `--no-cache-rebalance` | off | Disable dynamic hot-expert VRAM cache promotion |
| `--host <ip>` / `--port <N>` | `127.0.0.1` / `4850` | HTTP bind address and port |
| `--alias <name>` | `mistral5-nano-95b` | Model ID advertised in `/v1/models` and responses |
| `--api-key <secret>` | *(none)* | Require `Authorization: Bearer <secret>` on `/v1/*` routes |
| `--idle-unload <min>` | `0` (never) | Unload weights after N idle minutes and auto-reload on next request |
| `--effort <low\|high\|max>` | `high` | Default Mistral 5 `reasoning_effort` |
| `--temp`, `--top-p`, `--min-p`, `--top-k`, `--seed` | `1.0 / 1.0 / 0.005 / 0 / 0` | Default GPU sampler parameters (overrideable per API request) |

---

## 3. HTTP / OpenAI-Compatible API Endpoints

| Method & Path | Description |
|---|---|
| `GET /health` | Returns `{"status":"ok","model":"...","loaded":true,"vision":true,"slots":N,"active_slots":A,"queued":Q}` |
| `GET /v1/models` | OpenAI model listing |
| `POST /v1/chat/completions` | Chat completions with SSE streaming, `reasoning_content`, tool calls, multimodal `image_url`, and automatic hybrid KV+GDP prefix caching |
| `POST /v1/completions` | Raw text completions (streaming and non-streaming) |
| `POST /tokenize` | Tekken v15 tokenizer (`{"content":"...","add_special":true}` → `{"tokens":[...]}`) |
| `POST /detokenize` | Token ID decoder (`{"tokens":[...]}` → `{"content":"..."}`) |
| `POST /apply-template` | Render Mistral 5 chat template (`[SYSTEM_PROMPT]`, `[AVAILABLE_TOOLS]`, `[MODEL_SETTINGS]`, `[INST]`) |

### Reasoning Effort (`[THINK]` / `[/THINK]`)
Pass `"reasoning_effort": "low" | "high" | "max"` at top level (or inside `"chat_template_kwargs"`). Reasoning text is automatically split out into `message.reasoning_content` (or `delta.reasoning_content` in SSE streams), while the final answer is emitted in `content`.

### Tool Calling (`[AVAILABLE_TOOLS]` / `[TOOL_CALLS]` / `[ARGS]`)
Pass standard OpenAI `"tools": [{"type":"function","function":{...}}]`. Model tool invocations are streamed and returned as standard OpenAI `tool_calls` with `finish_reason: "tool_calls"`.

### Multimodal Vision (`image_url`)
When started with `--vision`, `user` or `tool` messages accept OpenAI `content` arrays containing `{"type":"image_url","image_url":{"url":"data:image/png;base64,..."}}` (base64 data URIs or `http(s)://` URLs; JPEG/PNG/WebP/BMP/GIF via stb_image + Windows WIC). Up to 16 recently encoded images are cached in an LRU table by content hash.

### Hybrid KV + GDP Prefix Caching
Text-only chat conversations automatically snapshot all 9 MQA KV slots (8 SDSA trunk + 1 MTP, FP16 or Q8_0) and all 24 Gated Delta Product recurrent states (`S`, `q/k/v` conv histories) in host DDR5. Follow-up turns sharing a system prompt or prior turns restore in **~2.5–9 ms** (or ~62 ms at 100K), reporting `usage.prompt_tokens_details.cached_tokens`.

### Default Output Token Budget
When `max_tokens` / `max_completion_tokens` is omitted on `/v1/chat/completions` or `/v1/completions`, the server defaults to **32,768** tokens (automatically clamped to remaining context `max_ctx - prompt_tokens - 4`) so reasoning traces (`[THINK]...[/THINK]`) are never prematurely truncated.

### Performance Timings
Every response (and final SSE chunk when `"stream_options":{"include_usage":true}`) includes `usage.timings`:
```json
"usage": {
  "prompt_tokens": 761,
  "completion_tokens": 48,
  "total_tokens": 809,
  "prompt_tokens_details": { "cached_tokens": 730 },
  "timings": {
    "prefill_ms": 42.1,
    "decode_ms": 512.3,
    "prefill_tok_per_s": 736.3,
    "decode_tok_per_s": 93.7
  }
}
```
