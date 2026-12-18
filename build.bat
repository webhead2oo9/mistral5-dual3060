@echo off
setlocal
cd /d "%~dp0"

echo ============================================================================
echo  mistral5-dual3060 Build Script ^(Windows x64 / SM 8.6 RTX 3060 / AVX-512BW^)
echo ============================================================================

set "VCVARS="
if exist "%ProgramFiles%\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=%ProgramFiles%\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
if not defined VCVARS if exist "%ProgramFiles%\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=%ProgramFiles%\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
if not defined VCVARS if exist "%ProgramFiles%\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=%ProgramFiles%\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat"
if not defined VCVARS if exist "%ProgramFiles%\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=%ProgramFiles%\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat"

if defined VCVARS goto :have_vs

set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if exist "%VSWHERE%" (
  for /f "usebackq tokens=*" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do (
    if exist "%%i\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=%%i\VC\Auxiliary\Build\vcvars64.bat"
  )
)

:have_vs
if not defined VCVARS (
  echo [ERROR] Could not find Visual Studio 2022 vcvars64.bat.
  echo Install Visual Studio 2022 Desktop development with C++ or run from x64 Native Tools Command Prompt.
  exit /b 1
)

call "%VCVARS%" >nul
if errorlevel 1 exit /b 1

set "ARCHS=%~1"
if "%ARCHS%"=="" set "ARCHS=86"

echo [build] Configuring CMake ^(Release, Ninja, CUDA arch=%ARCHS%^)...
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="%ARCHS%"
if errorlevel 1 exit /b 1

echo [build] Compiling mistral5.exe...
ninja -C build
if errorlevel 1 exit /b 1

if exist "%~dp0data\mini_ckpt\params.json" (
  echo.
  echo [test] Running mini_ckpt parity self-test ^(3-way GPU0+GPU1+CPU, AVX-512BW^)...
  "%~dp0build\mistral5.exe" -m "%~dp0data\mini_ckpt" --parity --exact-mxfp4 --no-vnni --max-gpu0-experts 5 --max-gpu1-experts 5
  if errorlevel 1 (
    echo [ERROR] Parity self-test failed!
    exit /b 1
  )
)

echo.
echo [OK] Build complete! Binary: %~dp0build\mistral5.exe
exit /b 0
