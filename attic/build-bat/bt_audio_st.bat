@echo off
REM Build c_h3_audio_st.exe - audio VAE parity harness bound directly to the safetensors
REM Requires MSVC 2022 environment

call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"

cl /O2 /W3 /std=c11 /arch:AVX2 /Fe:build\c_h3_audio_st.exe tools\compare\c_h3_audio_st.c ^
   src\wubumm_h3_audio_dec.c src\wubumm_h3_conv.c src\wubumm_h3_snake.c src\wubumm_safetensors.c src\wubumm_convrot.c ^
   /I src
if %ERRORLEVEL% equ 0 (
    echo BUILD SUCCESS: build\c_h3_audio_st.exe
    echo.
    echo Usage: build\c_h3_audio_st.exe ^<ckpt.safetensors^> ^<latent.bin^> ^<out.f32^> [--no-denorm]
) else (
    echo BUILD FAILED
)
