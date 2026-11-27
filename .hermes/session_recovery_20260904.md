# Session Recovery: Text-Conditioned H3 Video Generation

## Last State (2026-09-04, ~19:00 EDT)

### Completed
- 4-step conditioned DiT completed (NaN=0, ~5213s)
- DiT output saved: `build/h3_video_latent_v2.bin` [24,7,16,28]
- VAE input prepared: `build/h3_vae_input.bin` [3136,24]
- VAE started but killed at block 26/36 (stream interrupt)

### To Resume
1. **Re-run VAE** (from block 27/36, ~10 min remaining):
   ```
   cd C:\Users\eman5\WuBuMM
   cmd.exe /c "build\h3_vae_omp.exe D:\code\Wan2GP\ckpts build\h3_vae_input.bin build\h3_vae_output_v8.bin 36"
   ```
   Note: VAE doesn't support resume, so it will re-run all 36 blocks (~18 min)

2. **Encode to MP4**:
   ```
   python C:\Users\eman5\WuBuMM\decode_vae_to_video.py build\h3_vae_output_v8.bin build\h3_output_v13.mp4
   ```

### Key Files
- Text embeddings: `build/qwen3vl_text_embeds_v3.f32` [16, 5120]
- Conditioned embeddings: `build/h3_text_conditioned_v2.f32` [16, 5376]
- DiT output: `build/h3_video_latent_v2.bin` [24,7,16,28]
- VAE input: `build/h3_vae_input.bin` [3136,24]

### Performance Notes
- DiT 4 steps: ~87 min total (step 1: ~23 min, steps 2-4: ~3 min each after warmup)
- VAE 36 blocks: ~18 min
- Text encoding: ~15 min (one-time per prompt)
- Conditioning: ~30s

### Known Issues
- Video still blue/unconditional-looking with 4 steps — may need 20-50 steps + CFG for coherent output
- Quanto format incompatible with transformers loader — use Python raw I/O
- VAE too slow for interactive testing (~18 min per run)
