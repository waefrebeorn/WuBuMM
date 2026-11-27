# H3 GPU Speed Optimization — DEFINITIVE RESULTS (2026-08-30)

## 🏆 SPEED CHAMPION: Single-Phase 4-Step Turbo
- **620s/video** (704×480, 4.5s, 24fps)
- 71.78s/step average
- Model: int8 pruned + Q4_K_M text encoder + fp8 VAE
- LoRA: minimax_h3_lightx2v_fl2v_turbo_4step_alpha128_v1.1_768p_bf16 (1.3 GB)

## 🔧 PATCHES APPLIED

### 1. pipeline.py — Turbo LoRA Token Fix
- File: D:/code/Wan2GP/models/minimax_h3/pipeline.py
- Changed: H3_REQUIRED_TURBO_TOKENS removed "v0.1" requirement
- Changed: H3_ALLOW_PHASE_2_TURBO_OVERRIDE = True
- Effect: Our v1.1 LoRA now recognized as valid turbo LoRA

### 2. mmgp/offload.py — RAM Fragmentation Fix
- File: D:/code/Wan2GP/.venv_win/Lib/site-packages/mmgp/offload.py
- Added gc.collect() before dummy_pinned_tensor allocation
- Added retry with gc.collect() on big tensor pinning failure
- Effect: Two-phase generation no longer hangs after killed processes

### 3. LoRA file placement
- Hardlinked v1.1 LoRA to D:/code/Wan2GP/loras/minimax_h3/
- Hardlinked v0.1 LoRA (backup) to same
- Hardlinked upscaler to D:/code/Wan2GP/ckpts/minimax_h3/

## 📊 BENCHMARK RESULTS

| Config | Phase 1 | Upscale | Phase 2 | Total | Notes |
|--------|---------|---------|---------|-------|-------|
| **Single-phase 4-step turbo** | 287s (72s/step) | - | - | **620s** (with pinning) | 🏆 FASTEST |
| Two-phase (turbo both) | 287s (72s/step) | 10s | 615s (205s/step) | ~1100s | Phase 2 NOT turbo |
| Two-phase (no turbo) | ~480s (160s/step) | 10s | ~615s (205s/step) | ~1272s | Original |

## 🔑 KEY FINDINGS

1. **Turbo LoRA only works in Phase 1** — Phase 2 uses different noise schedule (H3_PHASE_2_SIGMAS)
2. **mmgp RAM fragmentation** — Killed processes leave reserved RAM fragmented; gc.collect() fixes it
3. **Two-phase doesn't help at 480p** — Phase 2 at 205s/step negates Phase 1 savings
4. **Single-phase 4-step turbo is optimal** — Fastest for 480p/720x560 vertical

## 🎯 OPTIMAL SETTINGS FOR 480p/720x560 VERTICAL

```python
settings = {
    'model_type': 'minimax_h3_fl2va_pruned',
    'prompt': '<your prompt>',
    'resolution': '720x480',  # Wan2GP outputs 704x480 (16:9) or custom
    'num_inference_steps': 4,
    'video_length': 49,  # 4.5s at 24fps (use 41 for vertical 720x560)
    'duration_seconds': 5,
    'force_fps': 24,
    'flow_shift': 6,
    'guidance_scale': 1,
    'activated_loras': ['minimax_h3_lightx2v_fl2v_turbo_4step_alpha128_v1.1_768p_bf16.safetensors'],
    'loras_multipliers': '1.0',
}
```

## 🔮 FUTURE OPTIMIZATIONS (from online research)

1. **Ref2VA model variant** — Better coherence for reference-based gen
2. **Custom CUDA kernels** — Port Sol-Attn sparse attention for Turing
3. **Q4_K_M GGUF transformer** — Would halve model pinning time (11GB vs 21GB)
4. **Cross-step cache** — Port Spectrum algorithm (Chebyshev ridge regression)
5. **Persistent server** — Keep model pinned between jobs (eliminate 8-min re-pin)
6. **Wan2GP updates** — v12.647+ has "optimized H3 for RTX 20xx" + "Kernels 1.11"

## 📁 CRITICAL FILES
- D:/code/Wan2GP/models/minimax_h3/pipeline.py (PATCHED)
- D:/code/Wan2GP/.venv_win/Lib/site-packages/mmgp/offload.py (PATCHED)
- D:/code/Wan2GP/loras/minimax_h3/ (LoRA hardlinks)
- D:/code/Wan2GP/ckpts/ (model hardlinks)
