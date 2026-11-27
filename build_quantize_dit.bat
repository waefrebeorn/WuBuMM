@echo off
REM Build quantize_dit_weights.exe
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat" x64
cl /O2 /std:c11 /Fe:build\quantize_dit_weights.exe quantize_dit_weights.c src\wubumm_safetensors.c /I src
if %ERRORLEVEL% equ 0 (
    echo BUILD SUCCESS: build\quantize_dit_weights.exe
) else (
    echo BUILD FAILED
)
