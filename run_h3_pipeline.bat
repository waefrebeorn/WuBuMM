@echo off
REM run_h3_pipeline.bat - Full H3 C11 pipeline: DiT -> VAE -> MP4
REM Usage: run_h3_pipeline.bat [num_steps]
setlocal
set STEPS=%1
if "%STEPS%"=="" set STEPS=1

echo === H3 C11 Pipeline ===
echo Steps: %STEPS%

echo [1/3] Running DiT...
cd /c/Users/eman5/WuBuMM
build\h3vk2_safetensors.exe "D:/code/Wan2GP/ckpts/MiniMax-H3-FL2VA-pruned_rank8_int8_convrot.safetensors" %STEPS% build\h3_dit_output.bin
if %ERRORLEVEL% neq 0 (
 echo DiT FAILED
 exit /b 1
)

echo [2/3] Running VAE...
build\h3_vae_st.exe "D:/code/Wan2GP/ckpts/MiniMax-H3-video_vae_fp16.safetensors" build\h3_dit_output.bin build\h3_vae_output.bin 36
if %ERRORLEVEL% neq 0 (
 echo VAE FAILED
 exit /b 1
)

echo [3/3] Encoding video...
\d\code\Wan2GP\.venv_win\scripts\python.exe decode_vae_to_video.py build\h3_vae_output.bin build\h3_output.mp4
if %ERRORLEVEL% neq 0 (
 echo Video encoding FAILED
 exit /b 1
)

echo DONE: build\h3_output.mp4
endlocal
