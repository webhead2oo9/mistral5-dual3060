#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

ARCHS="${1:-86}"

echo "============================================================================"
echo " mistral5-dual3060 Build Script (Ubuntu x86_64 / SM ${ARCHS} RTX 3060 / AVX-512BW)"
echo "============================================================================"

# Auto-add standard CUDA Toolkit path if nvcc is not yet in PATH
if ! command -v nvcc >/dev/null 2>&1; then
  for d in /usr/local/cuda/bin /usr/local/cuda-13*/bin /usr/local/cuda-12*/bin; do
    if [ -x "$d/nvcc" ]; then
      export PATH="$d:$PATH"
      break
    fi
  done
fi

if ! command -v nvcc >/dev/null 2>&1; then
  echo "[ERROR] nvcc not found. Install NVIDIA CUDA Toolkit 12.x/13.x or add /usr/local/cuda/bin to PATH."
  exit 1
fi

GEN_ARGS=()
if command -v ninja >/dev/null 2>&1; then
  GEN_ARGS=(-G Ninja)
fi

echo "[build] Configuring CMake (Release, CUDA arch=${ARCHS})..."
cmake -S . -B build "${GEN_ARGS[@]}" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="${ARCHS}"

echo "[build] Compiling mistral5..."
cmake --build build -j"$(nproc)"

if [ -f "data/mini_ckpt/params.json" ]; then
  echo ""
  echo "[test] Running mini_ckpt parity self-test (3-way GPU0+GPU1+CPU, AVX-512BW)..."
  ./build/mistral5 -m ./data/mini_ckpt --parity --exact-mxfp4 --no-vnni --max-gpu0-experts 5 --max-gpu1-experts 5
fi

echo ""
echo "[OK] Build complete! Binary: $(pwd)/build/mistral5"
