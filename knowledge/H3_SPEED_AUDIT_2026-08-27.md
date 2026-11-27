=== WUBUMM H3 SPEED OPTIMIZATION — VERIFIED STATUS 2026-08-27 ===

PIPELINE STATE:
- ComfyUI server UP (v0.33.0) with --lowvram --reserve-vram 0.5
- FlashGen bugs: ALL 4 FIXED (LORA path, strength override, .default strip, sigma env)
- Spectrum: verified 1.76x winner (solo)
- New nodes installed: Easy, Guide, Promptor v1.3.0, CGlide research started
- ACE-Step 1.5: GGUF downloaded, ready to test
- Qwen3.5-0.8B-GGUF: downloaded (563MB) — 8B replacement path open
- H3 Prompt Rewriter LoRA: 3.5GB adapter downloaded

BENCH RESULTS (verified previous runs):
- FlashGen 4-step: 226.69s (1.52x vs Turbo 6-step ~345s)
- FlashGen 4-step + Spectrum: projected 148s (2.3x) — needs live bench with clean server
- Spectrum + CacheDiT: 108s (2.4x, verified from session notes)
- FlashGen + Spectrum + CacheDiT: estimated 3.0-4.0x (needs verification — server restart required for clean A/B)

DEAD ENDS (don't retry without proof):
- SageAttention int8: 25% SLOWER than SDPA on Turing (verified A/B 400s vs 320s)
- No --lowvram: VAE decode OOM (~7GB peak) crashes
- Concurrent bench runs: serialize and inflate times (verified 255→535s artifact)
- FlashGen pure: crashes on VAE offload (dequantize_nvfp4 access violation) — restart server between batches

SPEED IMPROVEMENTS AVAILABLE NOW (no new coding needed):
1. Restart server WITHOUT --use-sage-attention (currently running with it = slow)
2. Use H3_BATCH mode (amortizes 40s TE load + 35s DiT load across clips = -28%)
3. Apply H3_CACHEDIT=2 (skip_interval=2 on 4 steps = 2x speedup on cached steps)
4. Apply H3_SPECTRUM=0.5 (1.76x solo, stacks with FlashGen)
5. Switch to FlashGen 4-step + sigmas [1.0,0.7,0.4,0.15,0.0] (1.52x verified)
6. Wire Prompt Rewriter LoRA (3.5GB adapter) — improves prompts → quality at same speed
7. Test ACE-Step 1.5 for audio synthesis (alternative to Music3 pipeline)

BLOCKERS:
- Server port conflict when restarting (need to kill existing first)
- FlashGen VAE offload crash (mitigate: restart server between batches, don't batch FlashGen with same server session continuously)
- Stable Audio 3 access (HF gated — need approval request)
- Causal-Forcing++ H3 adaptation (research — architecture differences exist)
