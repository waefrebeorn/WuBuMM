# H3 Wan2GP Recipe — Complete Model Manifest

## Source: Wan2GP (deepbeepmeep/Wan2GP)
## Model: MiniMax H3 FL2VA Pruned 20B (4-step turbo)

### Architecture
- Transformer: minimax_h3_fl2va_pruned (50 blocks, pruned)
- Text Encoder: Qwen3-VL-32B-Instruct
- Video VAE: MiniMax-H3-video_vae_fp16.safetensors
- Audio VAE: MiniMax-H3-audio_vae_fp32.safetensors
- Latent Upscaler: minimax_h3_latent_upscaler_3d_bf16.safetensors

### Model Files (from DeepBeepMeep/MiniMax-H3 on HF)
1. **Transformer (choose one):**
   - MiniMax-H3-FL2VA-pruned_rank8_bf16.safetensors (~67 GB)
   - MiniMax-H3-FL2VA-pruned_rank8_int8_convrot.safetensors (~22 GB) ← USE THIS (smaller)

2. **Text Encoder (choose one):**
   - Qwen3-VL-32B-Instruct-layer50_bf16.safetensors (~64 GB)
   - Qwen3-VL-32B-Instruct-layer50_quanto_bf16_int8.safetensors (~18 GB)
   - qwen3vl-32B-MiniMax-H3-Q2_K.gguf (~12 GB)
   - qwen3vl-32B-MiniMax-H3-Q4_K_M.gguf (~18 GB) ← GOOD BALANCE
   - qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors (~10 GB)

3. **Video VAE:**
   - MiniMax-H3-video_vae_fp16.safetensors (~5 GB)
   - minimax_h3_video_vae_fp8mix.safetensors (~2.5 GB) ← USE THIS

4. **Audio VAE:**
   - MiniMax-H3-audio_vae_fp32.safetensors (~600 MB)

5. **Latent Upscaler:**
   - minimax_h3_latent_upscaler_3d_bf16.safetensors (~2 GB)

6. **Turbo LoRA (for 4-step generation):**
   - minimax_h3_lightx2v_fl2v_turbo_4step_alpha16_v0.1.safetensors
   - minimax_h3_lightx2v_fl2v_turbo_4step_alpha128_v1.1_768p_bf16.safetensors (768p optimized)

### Settings (4-step turbo)
```json
{
    "activated_loras": ["minimax_h3_lightx2v_fl2v_turbo_4step_alpha128_v1.1_768p_bf16.safetensors"],
    "loras_multipliers": "1.0",
    "num_inference_steps": 4,
    "guidance_scale": 1,
    "flow_shift": 6
}
```

### Prompt Format (FL2VA)
```
integrated_multimodal_description: [Shot 1] <description>
overall_soundscape: <audio description>
non_diegetic_music: <music description>
```

### Memory Requirements (8GB VRAM - our Turing)
- Profile 4 (8GB): int8 transformer + Q4 text encoder + tiling
- Profile 3 (6GB): int8 transformer + Q2 text encoder + heavy tiling
- Estimated: ~6-7 GB VRAM with int8 + Q4 + fp8 VAE

### Download URLs
Base: https://huggingface.co/DeepBeepMeep/MiniMax-H3/resolve/main/
- Transformer int8: MiniMax-H3-FL2VA-pruned_rank8_int8_convrot.safetensors
- Text encoder Q4: qwen3vl-32B-MiniMax-H3-Q4_K_M.gguf
- Video VAE fp8: minimax_h3_video_vae_fp8mix.safetensors
- Audio VAE: MiniMax-H3-audio_vae_fp32.safetensors
- Upscaler: minimax_h3_latent_upscaler_3d_bf16.safetensors
- Turbo LoRA: loras/minimax_h3_lightx2v_fl2v_turbo_4step_alpha128_v1.1_768p_bf16.safetensors

### Music3 Recipe
- Model: minimax_music3
- Transformer: MiniMax_Music3_transformer_int8_convrot.safetensors
- Duration: up to 300s (5 min)
- Sample rate: 44.1 kHz stereo
- Steps: 30, guidance: 1.7
