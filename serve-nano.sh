#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

MODEL_DIR="${1:-${MISTRAL5_MODEL_DIR:-./models/NemoChonk-Nano-95B-A7B-Preview}}"

if [ ! -f "$MODEL_DIR/params.json" ]; then
  echo "[ERROR] Model directory not found: $MODEL_DIR"
  echo "Usage: $0 /path/to/NemoChonk-Nano-95B-A7B-Preview"
  echo "Or download with: python3 tools/download_nano.py ./models/NemoChonk-Nano-95B-A7B-Preview"
  exit 1
fi

echo "Starting Mistral 5 Nano (95B-A7B) for 2x RTX 3060 12GB + Xeon W-2155 + 64GB DDR4..."
echo "Model:     $MODEL_DIR"
echo "Mode:      Q8S dense + Q8_0 KV (64K ctx, ~0.44 GiB KV), MTP K=1, auto 10 physical cores (AVX-512BW)"
echo "Defaults:  temp=1.0, top_p=1.0, min_p=0.005, effort=high"
echo "Listen:    0.0.0.0:4850 (http://127.0.0.1:4850/v1)"
echo ""

exec ./build/mistral5 serve \
  -m "$MODEL_DIR" \
  --alias "mistral5-nano" \
  --dense q8 \
  --kv q8 \
  --mtp-draft 1 \
  --draft-vocab 65536 \
  --ctx 65536 \
  --slots 1 \
  --temp 1.0 \
  --top-p 1.0 \
  --min-p 0.005 \
  --effort high \
  --host 0.0.0.0 \
  --port 4850
