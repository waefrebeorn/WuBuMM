# WuBu H3 GPU Generation — Complete Status (2026-08-30)

## ✅ COMPLETE: Local GPU H3 Video Generation
- **Engine**: Wan2GP v12.643 + PyTorch 2.6.0+cu124
- **GPU**: NVIDIA RTX 2080 SUPER (8.1 GB VRAM, Turing sm_75)
- **Model**: MiniMax-H3 FL2VA Pruned int8 (21 GB) + Qwen3-VL Q4_K_M (15 GB) + fp8 VAE
- **LoRA**: LightX2V Turbo 4-step v1.1 768p
- **Output**: 704×480 @ 24fps, 4.5s clips, H264 + AAC stereo

## Benchmark Results
| Metric | Value |
|--------|-------|
| Session init | 45-94s |
| Model pinning (first run) | ~600s |
| Model pinning (subsequent) | ~300s |
| Denoising (4 steps, 100% GPU) | ~370s (92.5s/step) |
| VAE decode | ~80s |
| **Total first run** | **~1050s (17.5 min)** |
| **Total steady state** | **~620s (10.3 min)** |
| GPU VRAM peak | 4830 MiB |
| GPU utilization | 100% during denoising |

## Installed & Verified
- PyTorch 2.6.0+cu124 ✅
- All Wan2GP requirements ✅
- Triton 3.2.0 (Windows) ✅
- SageAttention 1.0.6 ✅ (installed but no speedup — model pinning dominates)
- Sol-Attn ❌ (needs RTX 30xx+/Ampere, we have Turing)
- First Block Cache ❌ (incompatible with 4-step turbo)

## Videos Generated (9 total)
1. neon_city (3.7 MB) ✅
2. robot_dancing (4.5 MB) ✅
3. sunset (1.3 MB) ✅
4. cat_sleeping ✅
5. ocean_waves ✅
6. person_rain ✅
7. bird_flying (6.1 MB) ✅
8. fireworks (2.8 MB) ✅
9. warmup + bird_flying_sage (11.4 MB) ✅

## Key Bottleneck: Model Pinning
The 21 GB int8 transformer must be pinned to RAM before each job. This takes 8 min (first run) or 3-5 min (subsequent with OS cache). The GPU denoising itself is only 6 min.

## Optimization Roadmap
### Done
- ✅ Persistent Python server (h3_gpu_server.py)
- ✅ Pipeline multiple jobs per session
- ✅ Triton + SageAttention installed

### Next (for speed dominance)
1. **Smaller model**: Q4_K_M GGUF (10.6 GB) = 2× faster pinning
2. **Two-phase generation**: half-res + upscale + 3-step refine (Wan2GP v12.643 feature)
3. **Chunked generation**: HR-Endless-Sampler for long videos
4. **Cross-step cache**: First Block Cache (for 20+ step non-turbo)
5. **TE-Speed block cache**: For ComfyUI (not Wan2GP)

### Research Lilypads
- Remotion + Seedance 2.5 motion control (Twitter @kashiko_aiart)
- HR-Endless-Sampler: chunked video/audio with latent continuation
- Sol Engine: 3.95× via kernel fusion + cross-step cache (needs A100+)
- ComfyUI-Spectrum: spectral forecasting (skips transformer evals)

## Files
- Wan2GP root: D:\code\Wan2GP
- Python venv: D:\code\Wan2GP\.venv_win
- Outputs: D:\code\Wan2GP\outputs\
- Models: D:\code\Wan2GP\ckpts\ (hardlinked from models\minimax_h3\)
- Server script: C:\Users\eman5\WuBuMM\tools\h3_gpu_server.py
- Bridge C: C:\Users\eman5\WuBuMM\tools\wubu_h3_gpu_bridge.c (not built — gcc issues)

## Quick Start
```bash
cd D:\code\Wan2GP
.venv_win\Scripts\python.exe -c "
from shared.api import init
from pathlib import Path
session = init(root=Path('D:/code/Wan2GP'), cli_args=['--attention','sdpa','--profile','4'])
job = session.submit_task({
    'model_type': 'minimax_h3_fl2va_pruned',
    'prompt': 'your prompt here',
    'resolution': '720x480',
    'num_inference_steps': 4,
    'video_length': 49,
    'duration_seconds': 5,
    'force_fps': 24,
})
result = job.result()
print(result.generated_files)
"
```
