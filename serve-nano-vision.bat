@echo off
setlocal
title Mistral 5 Nano (95B-A7B) - Dual RTX 3060 12GB + Pixtral Vision (64K Q8 KV, Port 4850)
cd /d "%~dp0"

set "MODEL_DIR=%~1"
if "%MODEL_DIR%"=="" set "MODEL_DIR=%MISTRAL5_MODEL_DIR%"
if "%MODEL_DIR%"=="" set "MODEL_DIR=%~dp0models\NemoChonk-Nano-95B-A7B-Preview"

if not exist "%MODEL_DIR%\params.json" (
  echo [ERROR] Model directory not found: "%MODEL_DIR%"
  echo Pass the path as an argument, or set MISTRAL5_MODEL_DIR.
  pause
  exit /b 1
)

echo Starting Mistral 5 Nano + Pixtral 30-layer Vision (64K Q8_0 KV, 0 GiB idle VRAM, ~3.2 GiB RAM)...
"%~dp0build\mistral5.exe" serve ^
  -m "%MODEL_DIR%" ^
  --alias "mistral5-nano" ^
  --dense q8 ^
  --kv q8 ^
  --mtp-draft 1 ^
  --draft-vocab 65536 ^
  --vision ^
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
