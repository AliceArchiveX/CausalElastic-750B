@echo off
setlocal
cd /d "%~dp0"
REM Build V4.1 Dual-ISA AVX-512 VNNI + AVX2 Native DLLs with MSVC 2022 x64
set "VCVARS=C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
if not exist "%VCVARS%" set "VCVARS=C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat"
if not exist "%VCVARS%" set "VCVARS=C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat"
if not exist "%VCVARS%" set "VCVARS=C:\Program Files\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
if not exist "%VCVARS%" set "VCVARS=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
if not exist "%VCVARS%" (
    echo [ERROR] MSVC vcvars64.bat not found!
    exit /b 1
)
call "%VCVARS%" >nul
if not exist "..\bin" mkdir "..\bin"
cl /nologo /LD /O2 /Oi /Ot /GL /EHsc /arch:AVX512 /DUSE_AVX512 elastic_moe_v41.cpp /Fe:..\bin\elastic_moe_v41_avx512.dll /link /LTCG
if errorlevel 1 exit /b 1
cl /nologo /LD /O2 /Oi /Ot /GL /EHsc /arch:AVX2 elastic_moe_v41.cpp /Fe:..\bin\elastic_moe_v41_avx2.dll /link /LTCG
if errorlevel 1 exit /b 1
del /q elastic_moe_v41.obj ..\bin\*.lib ..\bin\*.exp 2>nul
echo [OK] Built elastic_moe_v41_avx512.dll and elastic_moe_v41_avx2.dll
