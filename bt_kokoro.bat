@echo off
REM Build c_kokoro_bert_st.exe - Kokoro ALBERT parity harness
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"

cl /O2 /W3 /std=c11 /arch:AVX2 /Fe:build\c_kokoro_bert_st.exe tools\compare\c_kokoro_bert_st.c ^
   src\wubumm_kokoro_bert.c src\wubumm_kokoro_pred.c src\wubumm_kokoro_tenc.c src\wubumm_kokoro_f0n.c src\wubumm_kokoro_dec.c src\wubumm_kokoro_gen.c src\wubumm_kokoro_gen2.c src\wubumm_safetensors.c ^
   /I src
if %ERRORLEVEL% equ 0 (
    echo BUILD SUCCESS: build\c_kokoro_bert_st.exe
) else (
    echo BUILD FAILED
)
