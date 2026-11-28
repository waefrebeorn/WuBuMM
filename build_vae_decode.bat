@echo off
REM Build vae_decode.exe - the C11 VAE decoder (no PyTorch subprocess).
REM Used to link only vae_decode_main.c and call a PyTorch subprocess. The C11 decoder is now
REM measured at cos 1.000000000 / max abs diff 2.7e-05 against that PyTorch output across all
REM 36 blocks, so the subprocess is gone and this executable links the real decoder.
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"

REM Always rebuild the shared core: a stale .obj silently changes the math.
cl /O2 /std=c11 /openmp /arch:AVX2 /c /Fobuild\vae_core.obj vae_core.c

cl /O2 /W3 /std=c11 /openmp /arch:AVX2 /Fe:build\vae_decode.exe vae_decode_main.c wubumm_h3_vae_st.c src\wubumm_safetensors.c src\wubumm_convrot.c build\vae_core.obj /I . /I src
if %ERRORLEVEL% equ 0 (
    echo BUILD SUCCESS: build\vae_decode.exe
) else (
    echo BUILD FAILED
)
