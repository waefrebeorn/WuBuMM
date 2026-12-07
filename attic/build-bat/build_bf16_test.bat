@echo off
REM build_bf16_test.bat - exhaustive bf16->f32 widening test (CPU only)
set PATH=C:\Windows\System32;C:\Windows
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat" x64 >nul
if errorlevel 1 exit /b 1
cl /nologo /O2 /arch:AVX2 /std:c11 /I src /Fe:build\test_bf16_convert.exe tests\test_bf16_convert.c src\wubumm_safetensors.c
if errorlevel 1 exit /b 1
if errorlevel 1 exit /b 1
echo BUILD OK BF16 CONVERT
