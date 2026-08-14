# WuBuMM ARCHITECTURE REFERENCE

> Precise map of both MiniMax models for the native C11/Vulkan port.
> Sources: model cards, modular_model_index.json, config.json, safetensors shapes.
> Status: 2026-08-14.

## MiniMax-Music3 (song generator, 32 kHz stereo, up to 5 min)

**Repo path:** `D:\1aivoice\WuBuMM\models\MiniMax-Music3`

Pipeline (`modular_model_index.json`, `MiniMaxMusic3ModularPipeline`):

| Component | Class | Weights | Role |
|-----------|-------|---------|------|
| `condition_encoder` | `MiniMaxMusic3ConditionEncoder` | 1 safetensors | text/lyrics → conditioning |
| `language_model` | `Qwen3ForCausalLM` | 4 shards (~17GB) | the 8B Global LLM + 0.6B Local (fused into one Qwen3 arch) |
| `rvq_depth_decoder` | `MiniMaxMusic3RVQDepthDecoder` | 1 safetensors (1.29GB) | 8-codebook RVQ + depth |
| `transformer` | `MiniMaxMusic3Transformer1DModel` | 2 shards (9.7GB) | the 2.4B Flow-Matching denoiser |
| `vocoder` | `MiniMaxMusic3Vocoder` | 1 safetensors (0.22GB) | the 123M Flow-VAE decoder → 32kHz audio |
| `scheduler` | `FlowMatchEulerDiscreteScheduler` | config | Euler flow-matching steps |
| `tokenizer` | `Qwen2Tokenizer` | tokenizer.json | lyrics/prompt → tokens |

**Generation path:**
1. condition_encoder encodes lyrics + prompt (text → conditioning tokens)
2. Global LLM (8B) predicts the FIRST RVQ codebook frame-by-frame
3. Local LLM (0.6B) predicts the remaining acoustic codebooks within each frame
4. Fused Global+Local hidden states → Flow-Matching (2.4B) → Flow-VAE latent
5. Flow-VAE Decoder (123M vocoder) → 32kHz 16-bit stereo WAV

**Tokenizer:** Qwen2Tokenizer, 5000-token text cap, 9000-frame audio cap, 25 fps.

**C11/Vulkan kernel targets (in priority order):**
- Qwen3 GQA attention (8B LLM = bottleneck) — mine from wubuwizard
- SiLU/tanh (have in h3norm), RMSNorm (have), GEMM (have)
- flow-matching transformer block (attention + FFN + norm), the denoise loop
- RVQ depth decoder (8 codebooks, 16,384 sem + 1,024 × 7 acoustic)
- Flow-VAE vocoder convs (conv1d/convT1d — WuBuRVC Vulkan pattern)

## MiniMax-H3 (omni-modal video + audio, 24 fps)

**Repo paths:** `D:\1aivoice\WuBuMM\models\MiniMax-H3` (GGUF)

| File | Size | Role |
|------|------|------|
| `minimax_h3_fl2va_pruned-UD-Q2_K_XL.gguf` | 8.06 GB | the 20B diffusion denoiser (fl2va = first/last-frame) |
| `qwen3vl_32b_minimax_h3-Q2_K_M.gguf` | 13.1 GB | Qwen3-VL 32B text encoder (50 language layers, no final LN) |
| `ComfyVAE/vae/minimax_h3_video_vae_fp16.safetensors` | 5.2 GB | video VAE |
| `ComfyVAE/vae/minimax_h3_audio_vae_fp32.safetensors` | 0.6 GB | audio VAE |

**Runtime:** stable-diffusion.cpp `sd-cli -M vid_gen` (Vulkan build, Day-1 H3 support).
- Jointly generates video + native 32kHz stereo audio (audio is model output, not added).
- Text-to-AV (T2VA), first-frame (I2VA), first/last-frame (FL2VA — this model),
  reference (Ref2VA) conditioning modes.
- 24 fps fixed; frames aligned to 17k+5 grid; W/H aligned to 32; flow shift 12
  (audio mapped to shift 3).

**C11/Vulkan kernel targets:**
- 3D MM-RoPE (have), H3 hyperbolic act (have), ViT patch embed (have), NF4 (have)
- attention (Qwen3-VL), diffusion denoise loop (packed AV latent)
- video VAE convs + audio VAE convs (WuBuRVC conv1d/convT1d pattern)

## Backend strategy (matches boss's "Vulkan + CPU, maximize performance")
- **C11 CPU (AVX2+FMA)** for the linear/norm/act kernels — portable, verified.
- **Vulkan compute** for the conv/convT and any heavy GEMM — vendor-neutral,
  85-100% of CUDA on this NVIDIA card.
- One math, A/B verified (isolate-then-compare) — never trust a backend without
  a content correlation check against the reference.
