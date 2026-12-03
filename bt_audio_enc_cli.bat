@echo off
REM Build h3_audio_enc_cli.exe - encode real audio into H3 audio latents
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"

cl /O2 /W3 /std=c11 /arch:AVX2 /Fe:build\h3_audio_enc_cli.exe tools\h3_audio_enc_cli.c ^
   src\wubumm_h3_audio_enc.c src\wubumm_h3_audio_enc_pre.c src\wubumm_h3_conv.c src\wubumm_h3_snake.c src\wubumm_safetensors.c src\wubumm_convrot.c ^
   /I src
if %ERRORLEVEL% equ 0 (
    echo BUILD SUCCESS: build\h3_audio_enc_cli.exe
) else (
    echo BUILD FAILED
)
