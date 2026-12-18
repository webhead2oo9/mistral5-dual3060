#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

MODEL_DIR="${1:-${MISTRAL5_MODEL_DIR:-./models/NemoChonk-Nano-95B-A7B-Preview}}"
[ -f "$MODEL_DIR/params.json" ] || { echo "[ERROR] Model not found: $MODEL_DIR"; exit 1; }

echo "Starting Mistral 5 Nano + Pixtral 30-layer Vision (64K Q8_0 KV, 0 GiB idle VRAM, ~3.2 GiB RAM)..."
exec ./build/mistral5 serve \
  -m "$MODEL_DIR" \
  --alias "mistral5-nano" \
  --dense q8 \
  --kv q8 \
  --mtp-draft 1 \
  --draft-vocab 65536 \
  --vision \
  --ctx 65536 \
  --slots 1 \
  --temp 1.0 \
  --top-p 1.0 \
  --min-p 0.005 \
  --effort high \
  --host 0.0.0.0 \
  --port 4850
