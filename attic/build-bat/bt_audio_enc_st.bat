@echo off
REM Build c_h3_audio_enc_st.exe - audio VAE ENCODER trunk parity harness
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"

cl /O2 /W3 /std=c11 /arch:AVX2 /Fe:build\c_h3_audio_enc_st.exe tools\compare\c_h3_audio_enc_st.c ^
   src\wubumm_h3_audio_enc.c src\wubumm_h3_audio_enc_pre.c src\wubumm_h3_conv.c src\wubumm_h3_snake.c src\wubumm_safetensors.c src\wubumm_convrot.c ^
   /I src
if %ERRORLEVEL% equ 0 (
    echo BUILD SUCCESS: build\c_h3_audio_enc_st.exe
) else (
    echo BUILD FAILED
)
