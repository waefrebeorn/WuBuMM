@echo off
REM build_bench_linear.bat - CPU benchmark for the token refiner's matmul (no device)
set PATH=C:\Windows\System32;C:\Windows
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat" x64 >nul
if errorlevel 1 exit /b 1
cl /nologo /O2 /arch:AVX2 /std:c11 /openmp /Fe:build\bench_linear_t.exe tools\bench_linear_t.c
if errorlevel 1 exit /b 1
if errorlevel 1 exit /b 1
echo BUILD OK BENCH LINEAR
