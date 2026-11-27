#!/bin/bash
# run_pipeline.sh - Full H3 C11 pipeline
cd /c/Users/eman5/WuBuMM

echo "=== H3 C11 Pipeline ==="

if [ ! -f build/h3_dit_output.bin ]; then
    echo "[1/3] Running DiT (1 step)..."
    timeout 600 build/h3vk2_safetensors.exe "D:/code/Wan2GP/ckpts/MiniMax-H3-FL2VA-pruned_rank8_int8_convrot.safetensors" 1 build/h3_dit_output.bin 2>&1 | grep -E "Block|Step|Output|DONE|FAIL"
    if [ $? -ne 0 ]; then echo "DiT FAILED"; exit 1; fi
fi

echo "[2/3] Running VAE (36 blocks)..."
timeout 600 build/h3_vae_st.exe "D:/code/Wan2GP/ckpts/MiniMax-H3-video_vae_fp16.safetensors" build/h3_dit_output.bin build/h3_vae_output.bin 36 2>&1 | grep -E "block|output|range"
if [ $? -ne 0 ]; then echo "VAE FAILED"; exit 1; fi

echo "[3/3] Encoding video..."
/d/code/Wan2GP/.venv_win/scripts/python.exe decode_vae_to_video_final.py build/h3_vae_output.bin build/video_frames_final build/h3_output_final.mp4 8

echo "DONE"
