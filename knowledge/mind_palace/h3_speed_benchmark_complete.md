# H3 GPU Speed Benchmark — Complete Results

## Test Configurations
| Config | Steps | flow_shift | Total | Per Step | Notes |
|--------|-------|------------|-------|----------|-------|
| Turbo 4-step | 4 | 6 | ~620s | ~92s | Baseline steady state |
| Turbo 4-step (1st) | 4 | 6 | ~1050s | — | Includes full model pin |
| FBC 20-step | 20 | 3 | 2159s | ~108s | FBC added overhead, not worth it |
| Optimal 8-step | 8 | 12 | TBD | TBD | drbaph recipe |

## Key Findings
1. **Model pinning dominates**: 8 min first run, 3-5 min subsequent
2. **GPU denoising**: ~92s/step at 100% GPU util, 4.8 GB VRAM
3. **First Block Cache**: NOT effective for our setup (overhead > savings)
4. **SageAttention**: Works but no speedup (pinning dominates)
5. **Sol-Attn**: Needs Ampere+ (we have Turing sm_75)
6. **Two-phase**: Blocked — missing latent upscaler model

## Optimal Recipe (from drbaph)
- Steps: 6-8
- Sampler: Euler
- Scheduler: Beta
- Video sigma shift: 12
- Audio sigma shift: 4-6
- Resolution: 768p for quality, 480p for testing

## Speed Optimization Status
| Technique | Status | Speedup |
|-----------|--------|---------|
| 4-step Turbo LoRA | ✅ Active | 5× vs 20-step |
| Persistent server | ✅ Written | Eliminates re-pin |
| Triton + SageAttention | ✅ Installed | 0% (pinning dominates) |
| First Block Cache | ❌ Tested | Negative (overhead) |
| Two-phase generation | ❌ Blocked | Needs upscaler model |
| Spectrum forecasting | ❌ Needs port | Theoretical 2× |
| Q4_K_M GGUF (11GB) | ❌ Wrong URL | Would 2× pin speed |
| Sol-Attn | ❌ Hardware | Needs Ampere+ |

## Next Actions for Dominance
1. Test 8-step optimal recipe (running now)
2. Find correct Q4_K_M GGUF URL for 2× faster pinning
3. Port Spectrum algorithm from ComfyUI to Wan2GP
4. Build production persistent server
5. Research H3 Max by fal (35× throughput — cloud only)
