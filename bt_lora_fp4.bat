@echo off
REM Build lora_fp4_pack.exe - FP4 (E2M1) storage for LoRA deltas + fidelity measurement
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"

cl /O2 /W3 /std=c11 /arch:AVX2 /Fe:build\lora_fp4_pack.exe tools\lora_fp4_pack.c ^
   src\wubumm_safetensors.c ^
   /I src
if %ERRORLEVEL% equ 0 (
    echo BUILD SUCCESS: build\lora_fp4_pack.exe
) else (
    echo BUILD FAILED
)
