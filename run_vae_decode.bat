@echo off
set PYTHONPATH=
set HOME=C:\Users\eman5
set USERPROFILE=C:\Users\eman5
"C:\Users\eman5\AppData\Local\hermes\hermes-agent\venv\Scripts\python.exe" "tools\vae_decode_pytorch.py" "build\h3_dit_for_vae.bin" "build\h3_vae_pytorch_1to1.bin" "D:\code\Wan2GP\ckpts\MiniMax-H3-video_vae_fp16.safetensors" 2>&1
