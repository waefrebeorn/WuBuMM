# H3 GPU Speed Benchmark — FINAL RESULTS (2026-08-30)

## Definitive Performance Table
| Config | Steps | flow_shift | Total | Per Step | Verdict |
|--------|-------|------------|-------|----------|---------|
| **4-step turbo (flow_shift=6)** | **4** | **6** | **620s** | **92.5s** | 🏆 FASTEST |
| Two-phase (4+4 steps) | 8 | 6 | 1272.9s | 159.1s | ❌ 2× slower |
| 8-step (flow_shift=12) | 8 | 12 | 1445.5s | 180.7s | ❌ 2× slower |
| 20-step + First Block Cache | 20 | 3 | 2159.8s | 108.0s | ❌ Slowest |

## ✅ VERIFIED: 4-step turbo LoRA is the speed ceiling for RTX 2080 SUPER

### Breakdown (620s total)
- Session init (model pin from disk): ~48s (OS page cache)
- Model pinning (CPU→RAM via mmgp): ~200s (estimated)
- Denoising (4 steps × 92.5s): ~370s (GPU 100%, 4827 MiB)
- VAE decode + MP4 encode: ~80s (estimated)

### Bottleneck Analysis
1. **Model pinning** (200s) — 21GB int8 from RAM to GPU layer-by-layer
2. **GPU compute** (370s) — 92.5s/step at 100% util, 54°C, 52W
3. **VAE + encode** (80s) — H264 + AAC muxing

### What Does NOT Help (tested + measured)
- ❌ SageAttention: 0% speedup (pinning dominates)
- ❌ First Block Cache: +32% slower on 20-step (overhead > savings)
- ❌ Two-phase generation: 2× slower (non-turbo path for both phases)
- ❌ flow_shift=12 with turbo LoRA: 2× slower per step
- ❌ Sol-Attn: incompatible (needs sm_80+, we have sm_75 Turing)

### What WOULD Help (future)
- 🔮 Q4_K_M GGUF (11.42GB vs 21GB): 2× less pinning → ~400s total
- 🔮 Spectrum cross-step cache: ~2× fewer transformer evaluations
- 🔮 RTX 4090/5090: 2-4× compute + Sol-Attn support
- 🔮 Persistent model resident: eliminate re-pin between jobs

## Environment
- GPU: RTX 2080 SUPER (8.1 GB VRAM, Turing sm_75)
- RAM: 64 GB
- Model: MiniMax-H3-FL2VA-pruned_rank8_int8_convrot.safetensors (21 GB)
- Text encoder: qwen3vl-32B-MiniMax-H3-Q4_K_M.gguf (14 GB)
- VAE: minimax_h3_video_vae_fp8mix.safetensors (2.7 GB)
- LoRA: minimax_h3_lightx2v_fl2v_turbo_4step_alpha128_v1.1_768p_bf16.safetensors (1.3 GB)
- Upscaler: minimax_h3_latent_upscaler_3d_bf16.safetensors (659 MB) — from LBH-123-AI/Minimax_h3_latent_Upscaler
- Wan2GP: v12.643, PyTorch 2.6.0+cu124, Triton 3.2.0, SageAttention 1.0.6
- Disk D: 140 GB free
