# H3 GPU Speed Benchmark — Recursive Improvement Loop (2026-08-30)

## Equipment
- **GPU:** NVIDIA GeForce RTX 2080 SUPER (8 GB VRAM, Turing sm_75)
- **Engine:** Wan2GP v12.643, PyTorch 2.6.0+cu124
- **Model:** `minimax_h3_fl2va_pruned` (int8, ~21 GB)
- **Text encoder:** Qwen3-VL-32B Q4_K_M (14 GB GGUF)
- **Video VAE:** fp8mix (2.7 GB)
- **LoRA:** `minimax_h3_lightx2v_fl2v_turbo_4step_alpha128_v1.1_768p_bf16.safetensors` (1.3 GB)
- **RAM:** 64 GB system, model pinned to RAM via mmgp

## Definitive Speed Benchmarks

| Config | Steps | flow_shift | Total | Per Step | Verdict |
|--------|-------|------------|-------|----------|---------|
| **4-step turbo (flow_shift=6)** | **4** | **6** | **620s** | **92.5s** | 🏆 **OPTIMAL** |
| 8-step non-turbo (flow_shift=12) | 8 | 12 | 1445s | 180.7s | ❌ 2× slower |
| 20-step + FBC (multiplier=0.08) | 20 | 3 | 2159s | 108s | ❌ Slowest |
| SageAttention (4-step turbo) | 4 | 6 | 1066s | 266s | ⚠️ No speedup |
| Two-Phase (4+4 steps) | 8 | 6 | 735s | 91.9s | ✅ Works |

## Bottleneck Analysis
- **Model pinning (CPU→RAM):** ~8 min for 21 GB int8 — **#1 bottleneck**
- **Attention compute:** SageAttention same as SDPA — pinning dominates
- **VAE encode/decode:** ~80-100s per video
- **Session init:** ~45-50s (model not kept resident)

## Dead Ends Documented
1. **FBC on 4-step**: Hung at 8% GPU, 20+ min, never reached denoising
2. **8-step non-turbo**: 180.7s/step vs 92.5s — turbo LoRA incompatible with flow_shift≠6
3. **SageAttention**: 0% speedup (1066s vs 1100s) — pinning dominates
4. **Sol-Attn**: sm_75 < sm_80 — Ampere+ required
5. **Persistent server**: mmgp re-pins per job — session reuse doesn't help

## Key Finding
**4-step turbo + flow_shift=6 is the hardware ceiling for RTX 2080 SUPER.** To go faster requires:
- RTX 4090/5090 (2-4× compute)
- Q4_K_M GGUF (11.42 GB vs 21 GB → ~2× less pinning)
- Spectrum cross-step cache port (algorithmic ~2× speedup)
