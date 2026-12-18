@echo off
setlocal
title Mistral 5 Nano (95B-A7B) - Dual RTX 3060 12GB + Xeon W-2155 (64K Q8 KV, Port 4850)
cd /d "%~dp0"

set "MODEL_DIR=%~1"
if "%MODEL_DIR%"=="" set "MODEL_DIR=%MISTRAL5_MODEL_DIR%"
if "%MODEL_DIR%"=="" set "MODEL_DIR=%~dp0models\NemoChonk-Nano-95B-A7B-Preview"

if not exist "%MODEL_DIR%\params.json" (
  echo [ERROR] Model directory not found: "%MODEL_DIR%"
  echo Pass the path as an argument, or set MISTRAL5_MODEL_DIR, e.g.:
  echo   %~nx0 "D:\models\NemoChonk-Nano-95B-A7B-Preview"
  echo Or download with: python tools\download_nano.py
  pause
  exit /b 1
)

echo Starting Mistral 5 Nano (95B-A7B) for 2x RTX 3060 12GB + Xeon W-2155 + 64GB DDR4...
echo Model:     %MODEL_DIR%
echo Mode:      Q8S dense + Q8_0 KV (64K ctx, ~0.44 GiB KV), MTP K=1, auto 10 physical cores (AVX-512BW)
echo Defaults:  temp=1.0, top_p=1.0, min_p=0.005, effort=high
echo Listen:    0.0.0.0:4850 (http://127.0.0.1:4850/v1)
echo.

"%~dp0build\mistral5.exe" serve ^
  -m "%MODEL_DIR%" ^
  --alias "mistral5-nano" ^
  --dense q8 ^
  --kv q8 ^
  --mtp-draft 1 ^
  --draft-vocab 65536 ^
  --ctx 65536 ^
  --slots 1 ^
  --temp 1.0 ^
  --top-p 1.0 ^
  --min-p 0.005 ^
  --effort high ^
  --host 0.0.0.0 ^
  --port 4850

echo.
pause
