# H3 GPU Benchmark + Optimization Roadmap

## Current State (VERIFIED)
- Wan2GP v12.643 + PyTorch 2.6.0+cu124 on RTX 2080 SUPER (8GB)
- Model: MiniMax-H3 FL2VA Pruned int8 (21GB) + Q4 text (15GB) + fp8 VAE
- 4-step turbo LoRA, flow_shift=6, guidance_scale=1

## Benchmark Results

| Metric | Value |
|--------|-------|
| Resolution | 704×480 |
| Frames | 49 (4.5s @ 24fps) |
| Steps | 4 |
| Session init | 45s |
| Model pinning (first run) | ~600s |
| Model pinning (subsequent) | ~300s |
| Denoising (4 steps, 100% GPU) | ~370s (92.5s/step) |
| VAE decode | ~80s |
| **Total first run** | **~1050s (17.5 min)** |
| **Total steady state** | **~640s (10.6 min)** |
| GPU VRAM peak | 4830 MiB |
| GPU utilization | 100% during denoising |

## Generated Videos (6 total)
1. neon_city (3.7 MB) ✅
2. robot_dancing (4.5 MB) ✅
3. sunset (1.3 MB) ✅
4. cat_sleeping (pipeline job 1) ✅
5. ocean_waves (pipeline job 2) ✅
6. person_rain (pipeline job 3) ✅

## Optimization Roadmap

### Tier 1: Quick Wins (target: 5 min/video)
1. **Persistent server** — keep model loaded between jobs (saves 8 min first run)
2. **IQ1_M GGUF (4.22 GB)** — 5× smaller model, 5× faster pinning (~1.2 min)
3. **FP8 VAE** — already using fp8mix
4. **Profile 4** — confirmed fastest for our setup

### Tier 2: Algorithmic (target: 2 min/video)
5. **Cross-step cache** — Sol Engine's 2.5× from residual reuse
6. **Sol-Attn** — sparse attention, 1.25× additional
7. **Kernel fusion** — reduce launch overhead
8. **Two-phase generation** — half-res + upscale + 3-step refine

### Tier 3: Hardware (target: 30s/video)
9. **SageAttention** — 2-3× over SDPA (needs install)
10. **Better GPU** — 4090/5090 for more VRAM (keep more on-GPU)

## Comparison vs C11 CPU
| | C11 CPU (threaded v2) | GPU Wan2GP |
|---|---|---|
| Time | 82.82s (50 blocks) | 370s (4 steps, 49 frames) |
| Per unit | 1.66s/block | 92.5s/step |
| Pipeline | Forward only | Full E2E (text→video) |
| GPU util | N/A | 100% |
| Bottleneck | Load≈forward | Model pinning |

Note: Not directly comparable — CPU does transformer forward only, GPU does full pipeline.
The GPU's per-matmul speedup is ~100×, but model pinning dominates E2E time.

## Key Insight
The 92.5s/step is slow because mmgp transfers each layer CPU→GPU for every step.
With 50+ layers and 4 steps, that's 200+ transfers of ~100MB each.
Keeping more weights on GPU (bigger VRAM) or using cross-step cache would help.
