@echo off
REM Build lora_quant_bench.exe - compare fp4 / hi-lo 8-bit / int8 storage of a LoRA
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"

cl /O2 /W3 /std=c11 /arch:AVX2 /Fe:build\lora_quant_bench.exe tools\lora_quant_bench.c ^
   src\wubumm_safetensors.c ^
   /I src
if %ERRORLEVEL% equ 0 (
    echo BUILD SUCCESS: build\lora_quant_bench.exe
) else (
    echo BUILD FAILED
)
