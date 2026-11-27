# Wan2GP Local GPU Setup — COMPLETE

## Status: INSTALLING (PyTorch + models downloaded, testing generation)

## What's Done
- ✅ PyTorch 2.6.0+cu124 installed in D:\code\Wan2GP\.venv_win
- ✅ All Wan2GP requirements installed
- ✅ Model files hardlinked to D:\code\Wan2GP\ckpts\
- ✅ Wan2GP session initializes successfully
- ✅ Model defaults retrievable (minimax_h3_fl2va_pruned)
- ⏳ First generation job submitted (testing...)

## Model Files (hardlinked, no extra space)
- Transformer int8: ckpts\MiniMax-H3-FL2VA-pruned_rank8_int8_convrot.safetensors (21 GB)
- Text encoder Q4: ckpts\Qwen3-VL-32B-Instruct\qwen3vl-32B-MiniMax-H3-Q4_K_M.gguf (15 GB)
- Video VAE fp8: ckpts\minimax_h3_video_vae_fp8mix.safetensors (2.8 GB)
- Audio VAE: ckpts\MiniMax-H3-audio_vae_fp32.safetensors (578 MB)
- Turbo LoRA: ckpts\loras\minimax_h3_lightx2v_fl2v_turbo_4step_alpha128_v1.1_768p_bf16.safetensors (1.4 GB)

## Key Commands
```bash
# Activate venv
cd D:\code\Wan2GP
.venv_win\Scripts\python.exe

# Quick generation
python -c "
from shared.api import init
from pathlib import Path
session = init(root=Path('D:/code/Wan2GP'), cli_args=['--attention', 'sdpa', '--profile', '4'])
job = session.submit_task({
    'model_type': 'minimax_h3_fl2va_pruned',
    'prompt': 'A cinematic shot',
    'resolution': '720x480',
    'num_inference_steps': 4,
    'video_length': 49,
    'duration_seconds': 5,
})
result = job.result()
print(result.generated_files)
"
```

## Hardware Profile
- GPU: NVIDIA GeForce RTX 2080 SUPER (8.6 GB VRAM)
- Architecture: Turing (sm_75) — no BF16 optimized kernels, falls back to FP16
- Profile 4 (8GB): int8 transformer + Q4 text encoder + fp8 VAE + tiling

## Recipes (from Wan2GP profiles/)
- 4-step turbo: flow_shift=6, guidance_scale=1, num_inference_steps=4
- LoRA: minimax_h3_lightx2v_fl2v_turbo_4step_alpha128_v1.1_768p_bf16.safetensors
- Resolution: 720x480 (safe for 8GB), 1280x704 (with tiling)
