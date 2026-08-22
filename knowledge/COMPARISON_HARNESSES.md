# MiniMax Music3 / H3 — Reference Inference Harnesses (for differential testing)

> Goal: have REAL reference implementations to validate the WuBuMM C11/Vulkan ports
> against. Each harness below can produce tensor-level or audio/video output we can
> compare (CPU vs GPU, C11 vs PyTorch/MLX/Comfy).
> Compiled 2026-08-16 from official repos + community ports.

## MUSIC3 (text→song) harnesses

1. **MiniMax-AI/MiniMax-Music3** (official GitHub) — the source of truth.
   - Ships `MiniMaxMusic3Transformer1DModel` (flow transformer), condition encoder,
     RVQ depth decoder, Flow-VAE (dav) decoder. Reference Python forward.
   - Best for: exact layer math (AdaLN vs time-token, partial-rotary dims).

2. **huggingface/diffusers `ModularPipeline`** (PR #14456) — `MiniMaxAI/MiniMax-Music3`.
   - `from diffusers import ModularPipeline; pipe = ModularPipeline.from_pretrained(...)`.
   - Best for: a clean, installable Python reference that runs end-to-end on CUDA.
   - Note: requires `diffusers@dafe373` + transformers + accelerate + soundfile.

3. **elishabjm/MiniMax-Music3-MLX** — pure MLX port (Apple Silicon).
   - Measured timings: flow-matching transformer 74.6%, RVQ depth decoder 16%,
     vocoder 2.6%, cond encoder 0.1% (30s audio, 30 steps, 2 CFG passes/step).
   - Best for: numeric cross-check of the flow transformer + RVQ decoder math on CPU.

4. **ComfyUI official "MiniMax Music 3 Text to Music"** workflow (docs.comfy.org).
   - Nodes: text encoder → diffusion (dit_fp16/int8) → dav VAE → 32 kHz MP3.
   - Model files: `minimax_music3_dit_fp16.safetensors`, `minimax_music3_text_encoder_*.safetensors`,
     `minimax_music3_dav.safetensors`. These .safetensors are the GROUND-TRUTH weights
     (our D:/1aivoice/... are the same, but Comfy's dit_fp16 is the flow transformer).
   - Best for: confirming weight tensor names/shapes and the exact 32 kHz output.

5. **mlx-serve** (ddalcu) — wraps MiniMax Music 3 8-bit as a served endpoint.
   - Best for: a quick local HTTP harness to generate reference audio for A/B listening.

6. **SamurAIGPT/minimax-music-3-api** — clean standalone Python SDK (muapi.ai).
   - Best for: API-level comparison if we expose WuBuMM as a service later.

## H3 (text→video+audio) harnesses

7. **MiniMax-AI/MiniMax-H3** (official GitHub) — omni-modal system reference.
   - Transformer block = AdaLN-modulated DiT (confirmed in `transformer_minimax_h3.py`).
   - Best for: exact H3 block math (AdaLN γ/β/α, patchembed, mmrope).

8. **modelscope/DiffSynth-Studio** — `MiniMaxH3Pipeline` in
   `diffsynth.pipelines.minimax_h3_audio_video`; NF4 quantized, 8 GB VRAM floor.
   - Best for: a full local H3 video+audio pipeline reference (low-VRAM path).

9. **ModelTC/Minimax-H3-Turbo** + **ModelTC/LightX2V** — Turbo 4-step / 768p LoRAs,
   Diffusers batch inference, ComfyUI workflows, feature caching, quantized DiT.
   - Best for: accelerated-reference comparison (4-step turbo) and LoRA structure.

10. **appautomaton/mlx-h3** — pure MLX MiniMax-H3 text-to-video-and-audio (Apple Silicon,
    no PyTorch at runtime).
    - Best for: numeric cross-check of the H3 transformer forward in MLX.

11. **NVIDIA Sol Engine (nvlabs.github.io/Sana/Sol-Engine/H3)** — 3.95× accelerated H3
    via agent-native full-stack optimization (Sol-Attn sparsification).
    - Best for: confirming the H3 attention structure (streamed Sol attention, compressed KV).

12. **vizart-vj/ComfyUI-MiniMax-H3-LongMedia** — long single-pass video/audio with
    streamed Sol attention, compressed KV, adaptive VRAM guards, chunked MLP.
    - Best for: long-sequence H3 (our H3 port's target use case).

## How to use these as comparison code
- **Tensor-level**: load the same .safetensors into (a) the official PyTorch forward and
  (b) our C11 forward; compare the flow-transformer / H3 block outputs elementwise. This
  is the authoritative fix for the "GPU vs CPU 0.024/layer" drift — run PyTorch as the
  reference, not our own CPU path.
- **Audio-level**: generate with ComfyUI/diffusers (seed 7) and with WuBuMM; diff the WAVs.
- **Architecture-level**: DiffSynth-Studio + LightX2V give the H3 transformer block shape,
  AdaLN, and patchembed exactness we must match in `wubumm_patchembed` / `wubumm_h3norm`.

## Key architecture facts confirmed by these harnesses
- Music3 output = **32 kHz** (official). Our on-disk weights are a **44.1 kHz variant**
  (cond_enc sr=44100, vocoder sr=44100) — port targets on-disk weights.
- H3 block = **AdaLN-modulated** (NOT time-token). Music3 flow transformer = **time-token
  prepended** (verified: temb prepended as token 0 in wubumm_flowmodel.c). These are
  DIFFERENT modulation schemes — do not port H3's AdaLN into Music3.
- Flow transformer: in_ch=128, cond=2048, d=2048, layers=36, heads=32, head_dim=64,
  ff=8192, rotary=32, fourier=256.
