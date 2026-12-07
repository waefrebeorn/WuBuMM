@echo off
REM Build wubumm_h3_vae_st.exe — H3 VAE decoder with direct safetensors loading
REM Requires MSVC 2022 environment

call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"

REM Compile shared core (always rebuild: a stale .obj silently changes the math)
cl /O2 /std=c11 /openmp /arch:AVX2 /c /Fobuild\vae_core.obj vae_core.c

cl /O2 /W3 /std=c11 /openmp /arch:AVX2 /DH3_VAE_ST_STANDALONE /Fe:build\h3_vae_st.exe wubumm_h3_vae_st.c src\wubumm_safetensors.c src\wubumm_convrot.c build\vae_core.obj /I src
if %ERRORLEVEL% equ 0 (
    echo BUILD SUCCESS: build\h3_vae_st.exe
    echo.
    echo Usage: build\h3_vae_st.exe ^<safetensors^> ^<latents_file^> ^<output_raw^> [num_blocks]
    echo   safetensors: path to MiniMax-H3-video_vae_fp16.safetensors
    echo   latents_file: raw f32 binary with 8-byte header ^(rows, cols^)
    echo   output_raw: output file [rows, 3072] raw f32 binary
    echo   num_blocks: number of transformer blocks to run ^(1-36, default=1^)
) else (
    echo BUILD FAILED
)
