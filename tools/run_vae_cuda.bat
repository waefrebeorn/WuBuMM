@echo off
setlocal
set PYTHONPATH=
set PYTHONHOME=
set VIRTUAL_ENV=
set PATH=D:\code\Wan2GP\.venv_win\Scripts;C:\Windows\system32;C:\Windows;C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\bin
D:\code\Wan2GP\.venv_win\Scripts\python.exe C:\Users\eman5\WuBuMM\tools\vae_cuda.py D:\code\Wan2GP\ckpts\MiniMax-H3-video_vae_fp16.safetensors C:\Users\eman5\WuBuMM\build\h3_vae_input_from_cfg3.bin C:\Users\eman5\WuBuMM\build\h3_vae_cuda_output.bin
endlocal
