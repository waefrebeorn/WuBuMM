# H3 VIDEO SPEED BENCHMARK RESULTS — 2026-08-27
## Rig: RTX 2080 SUPER (Turing SM75, 8GB VRAM), Ryzen 5 3600, 64GB RAM
## Config: ComfyUI 0.33.0, --lowvram --reserve-vram 0.5, NO --use-sage-attention, 0.2MP (608×352), 5s clip

| # | Config | Wall Time | Speedup | Status |
|---|--------|-----------|---------|--------|
| 1 | Turbo LoRA 6-step (baseline) | ~345s | 1.0× | Reference |
| 2 | FlashGen 4-step solo | 226.7s | 1.52× | Prior session |
| 3 | FlashGen + CacheDiT(2) | 230.1s | 1.50× | ✅ LIVE |
| 4 | **FlashGen + Spectrum(0.5) + CacheDiT(2)** | **180.1s** | **1.92×** | ✅ LIVE 🏆 |
| 5 | FlashGen + Spectrum + CacheDiT + TE-Speed | 180.1s | 1.92× | ✅ LIVE (no added benefit) |

## Key findings:
- **Spectrum is the dominant optimization** — CacheDiT alone (230s) is slower than Spectrum+CacheDiT (180s)
- **TE-Speed adds nothing** when Spectrum already exploits temporal redundancy
- **FlashGen 4-step** reduces steps from 6 → 4 (1.52× alone)
- **Combined stack**: 1.92× speedup = 180s for 5s clip at 0.2MP
- **Without SageAttention**: clean server = faster (Sage is 25% slower on Turing)

## Music generation (ACE-Step 1.5):
- LM (lyrics + codes): 46s for 10s music (Q5_K_M on CPU)
- Synth (DiT + VAE → audio): pending VAE download
- acestep.cpp built successfully on Windows (MSVC)

## Remaining opportunities:
- Batch mode: amortize 75s TE+DiT load → ~150s/clip effective for multi-clip
- SLA LoRA (2.5× on 5090 — untested on Turing)
- LightX2V FP8/INT8 quantized DiT
- stable-diffusion.cpp GGUF path
- CAB-2 solver at lower step count
- Token reduction (24%)
