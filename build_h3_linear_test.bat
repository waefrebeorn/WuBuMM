@echo off
REM build_h3_linear_test.bat - all three matmul kernels across blocking/tail boundaries (CPU only)
set PATH=C:\Windows\System32;C:\Windows
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat" x64 >nul
if errorlevel 1 exit /b 1
cl /nologo /O2 /arch:AVX2 /std:c11 /openmp /I src /Fe:build\test_h3_linear.exe tests\test_h3_linear.c src\h3_linear.c
if errorlevel 1 exit /b 1
if errorlevel 1 exit /b 1
echo BUILD OK H3 LINEAR
