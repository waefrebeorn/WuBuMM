@echo off
REM build_engine.bat - the ONE build for the H3 engine that actually ships.
REM
REM Before this file the repo had 109 .bat files and 225 C entry points, so the binary you
REM happened to run decided the numbers you reported (52 s/block on the old entry vs 2.3 s/block
REM on the tiled one). This builds only the targets in the take pipeline, each from its own
REM existing build script so no command line is duplicated here.
REM
REM   h3vk2_pi_tiled.exe     DiT: v2 modular engine + pi-H3 adapters + tiled CUDA attention (PRODUCTION)
REM   h3_vae_st.exe          video VAE decoder (int8 convrot or f16, direct safetensors)
REM   h3_vae_frames_c11.exe  VAE patch -> frame plan (22 frames for T=7)
REM   wubumm_qwen3vl_textenc.exe  prompt -> raw Qwen3-VL embeddings
REM   c_kokoro_bert_st.exe / c_kokoro_voice_st.exe  TTS (voice tracks)
REM
REM Usage: build_engine.bat            build all
REM        build_engine.bat stale      list build/ artefacts NOT produced by this script
setlocal
set FAIL=0

call attic\build-bat\build_tiled.bat || set FAIL=1
call attic\build-bat\build_h3_vae_st.bat || set FAIL=1
call attic\build-bat\bt_frames.bat || set FAIL=1
call attic\build-bat\build_textenc.bat || set FAIL=1
call attic\build-bat\bt_kokoro.bat || set FAIL=1

set CANON=build\h3vk2_pi_tiled.exe build\h3_vae_st.exe build\h3_vae_frames_c11.exe build\wubumm_qwen3vl_textenc.exe build\c_kokoro_bert_st.exe build\c_kokoro_voice_st.exe
echo.
echo == canonical targets
for %%E in (%CANON%) do (
  if exist "%%E" (
    for %%F in ("%%E") do echo   OK   %%E  %%~zF bytes  %%~tF
  ) else (
    echo   MISS %%E
    set FAIL=1
  )
)

if /i "%1"=="stale" (
  echo.
  echo == build\ artefacts not in the canonical set (candidates for deletion)
  dir /b build\*.exe 2>nul | findstr /v /i /c:"h3vk2_pi_tiled.exe" /c:"h3_vae_st.exe" /c:"h3_vae_frames_c11.exe" /c:"wubumm_qwen3vl_textenc.exe" /c:"c_kokoro_bert_st.exe" /c:"c_kokoro_voice_st.exe"
)

if %FAIL% neq 0 (
  echo BUILD FAILED
  exit /b 1
)
echo BUILD OK: engine targets current
endlocal
