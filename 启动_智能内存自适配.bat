@echo off
chcp 65001 >nul
setlocal
set PYTHONDONTWRITEBYTECODE=1
set PYTHONUTF8=1
cd /d "%~dp0"
set "PY_EXE="
set "PY_ARGS="
for /f "delims=" %%P in ('where python 2^>nul') do (
    echo "%%P" | findstr /i /c:"\WindowsApps\" >nul
    if errorlevel 1 if not defined PY_EXE set "PY_EXE=%%P"
)
if not defined PY_EXE (
    py -3 -c "import sys" >nul 2>nul && (
        set "PY_EXE=py"
        set "PY_ARGS=-3"
    )
)
if not defined PY_EXE set "PY_EXE=python"

if defined MODEL_DIR set "DEEPSEEK_MODEL_DIR=%MODEL_DIR:"=%"
if defined ENGRAM_DIR set "DEEPSEEK_ENGRAM_DIR=%ENGRAM_DIR:"=%"

echo ============================================================
echo   CausalElastic-750B (DeepSeek-V4.1-Flash-1214 / 748B)
echo   [Auto-Adaptive Host RAM Mode]
echo   - Default Engine : Dynamic-Precision Adaptive Engine
echo                      (Official 475 GB Direct Read / 0 GB Extra Disk Cache)
echo   - Strict Exact   : Pass --strict-exact for 0%% Compression MXFP4 Top-6
echo   - Web UI Modes   : Adaptive (default) / Exact Top-6 / 0-SSD Preview (smoke-test only)
echo   - 32 GB PC       : auto-sealed ^<= 22.0 GiB (recommend ^>= 23-24 GB FREE RAM)
echo   - 64 GB PC       : auto-scales to 44.0 GiB (All-40L 3.50b + K256 + 0-SSD Corridor)
echo   - 512 GB PC      : auto-preloads all 15,360 native MXFP4 experts in RAM
echo   - Threads / GPU  : --threads 0 (auto) / --gpu-hubs-gb -1 (auto VRAM)
echo   - Context Window : 131,072 tokens (up to 1M via --ctx-len)
echo   - Model Path     : Set MODEL_DIR / ENGRAM_DIR or pick in Web UI
echo   - 3D Explorer UI : http://127.0.0.1:8787/
echo   - OpenAI / Agent : http://127.0.0.1:8787/v1
echo ============================================================
"%PY_EXE%" %PY_ARGS% -B -m engine.server --ram-cap-gb 0 --ctx-len 131072 --threads 0 --gpu-hubs-gb -1 %*
pause
