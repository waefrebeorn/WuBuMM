@echo off
REM Build vae_decode.exe — unified VAE decoder using PyTorch
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
cl /O2 /std:c11 /Fe:build\vae_decode.exe vae_decode_main.c /I .
if %ERRORLEVEL% equ 0 (
    echo BUILD SUCCESS: build\vae_decode.exe
) else (
    echo BUILD FAILED
)
