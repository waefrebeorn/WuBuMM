#!/bin/bash
# run_full_pipeline.sh - DiT (4 steps, text conditioned) -> VAE -> MP4
cd /c/Users/eman5/WuBuMM

echo "=== Full H3 C11 Pipeline ==="

# Step 1: Text conditioning (if not already done)
if [ ! -f build/text_conditioned_ready.f32 ]; then
    echo "[Prep] Applying text conditioning..."
    /d/code/Wan2GP/.venv_win/scripts/python.exe apply_conditioning.py build/qwen3vl_text_embeds_v5.f32 build/text_conditioned_ready.f32
fi

# Step 2: DiT (4 steps)
echo "[1/3] Running DiT (4 steps, text conditioned)..."
build/h3vk2_safetensors.exe "D:/code/Wan2GP/ckpts/MiniMax-H3-FL2VA-pruned_rank8_int8_convrot.safetensors" 4 build/h3_dit_conditioned.bin build/text_conditioned_ready.f32 2>&1 | grep -E "Step|Block.*done|Output|FAIL|EXIT"
if [ $? -ne 0 ]; then echo "DiT FAILED"; exit 1; fi

# Step 3: Reshape DiT output for VAE
echo "[2/3] Reshaping for VAE..."
/d/code/Wan2GP/.venv_win/scripts/python.exe -c "
import struct, numpy as np
with open('build/h3_dit_conditioned.bin', 'rb') as f:
    dims = struct.unpack('iiii', f.read(16))
    data = np.frombuffer(f.read(), dtype=np.float32).reshape(dims)
print(f'DiT: {dims}')
latents = data.transpose(1,2,3,0).reshape(-1, 24)
with open('build/h3_dit_for_vae.bin', 'wb') as f:
    f.write(struct.pack('ii', 3136, 24))
    f.write(latents.astype(np.float32).tobytes())
print(f'VAE input: {latents.shape}')
"

# Step 4: VAE decode
echo "[3/3] Running VAE (36 blocks)..."
build/h3_vae_st.exe "D:/code/Wan2GP/ckpts/MiniMax-H3-video_vae_fp16.safetensors" build/h3_dit_for_vae.bin build/h3_vae_output_final.bin 36 2>&1 | grep -E "block|output|range"

# Step 5: Encode video
echo "[4/3] Encoding MP4..."
/d/code/Wan2GP/.venv_win/scripts/python.exe decode_vae_to_video_final.py build/h3_vae_output_final.bin build/video_frames_final build/h3_output_conditioned.mp4 8

echo "DONE: build/h3_output_conditioned.mp4"
