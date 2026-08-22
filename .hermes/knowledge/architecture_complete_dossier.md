# MiniMax Music3 + H3 — Definitive Architecture Dossier
## Compiled 2026-08-14 from official docs + exhaustive weight inspection

---

## DEGREE 1: What dav.pth Actually Contains (548 keys, 123M params)

### Encoder (119 keys)
  - block.0: Conv gated [64, 1, 7] → Snake → initial feature extraction (mono audio in)
  - block.1: 4 residual units [64ch, conv7+conv1] with Snake activation
  - block.2: Strided conv up [128, 64, 4] + 4 residual units [128ch]
  - block.3: Strided conv up [256, 128, 8] + 4 residual units [256ch]
  - block.4: Strided conv up [512, 256, 16] + 4 residual units [512ch]
  - block.5: Snake activation
  - block.6: Conv gated [1024, 1024, 3] → final encoding

  Channel progression: 1 → 64 → 128 → 256 → 512 → 1024
  Temporal downsampling: 4×8×16 = 512× total (at 32kHz → ~62.5 Hz)

### Flow (304 keys) — 4 flow steps [0, 2, 4, 6]
  Each flow step:
    - pre: Conv [256, 32, 1] (project 64-dim latent → 256 for processing)
    - post: Conv [32, 256, 1] (project back to 64-dim latent)
    - 4 attention layers (256ch, conv1d q/k/v/o, rotary emb emb_rel_k/v)
    - 4 FFN layers (256→1024→256, conv5)
    - 4 norm_layers_1 (LayerNorm gamma/beta for attention)
    - 4 norm_layers_2 (LayerNorm gamma/beta for FFN)

  Flow input: 32-dim latent (half of 64? or compressed representation)
  The flow converts between Gaussian noise and Flow-VAE latent space.

### Decoder (119 keys) — mirrors encoder
  - model.0: Conv gated [1536, 1024, 7] → Snake
  - model.1: Strided conv_t [1536, 768, 16] + 3 residual units [768ch]
  - model.2: Strided conv_t [768, 384, 16] + 3 residual units [384ch]
  - model.3: Strided conv_t [384, 192, 8] + 3 residual units [192ch]
  - model.4: Strided conv_t [192, 96, 4] + 3 residual units [96ch]
  - model.5: Snake
  - model.6: Conv [1, 96, 7] → mono audio out

  Channel progression: 1024 → 768 → 384 → 192 → 96 → 1
  Temporal upsampling: 16×16×8×4 = 8192×

### Projection heads (4 keys)
  - mean_proj: [64, 1024, 1] — predict mean of latent
  - logs_proj: [64, 1024, 1] — predict log-std of latent
  - dec_in_proj: [1024, 64, 1] — project 64-dim latent → 1024-dim for decoder

### ⚠️ CONFIRMED: dav.pth has ZERO RVQ/quantizer/codebook keys.
### It is PURE Flow-VAE: encoder + flow + decoder + projections.

---

## DEGREE 2: What flowmatching_vae.pth Contains (374 keys, 2.46B params)

This is NOT a "bigger Flow-VAE". It's the **Flow Matching Diffusion Transformer**!

### Diffusion Transformer (370 keys, 2.43B params)
  - preprocess_conv: [2304, 2304, 1] — patchify / input projection
  - project_in: [2048, 2304] — project to hidden dim
  - project_out: [128, 2048] — output projection
  - postprocess_conv: [128, 128, 1] — depatchify
  - rotary_pos_emb: inv_freq [16] — RoPE
  - to_timestep_embed: Linear(256→2048) + Linear(2048→2048) — timestep conditioning
  - timestep_features: [128] — sinusoidal features
  - transformer.layers: **36 layers**, each with:
    - self_attn.to_qkv: [6144, 2048] — fused Q/K/V projection
    - self_attn.to_out: [2048, 2048] — output projection
    - ff.ff.0.proj: [16384, 2048] — FFN up (4× expansion with gating)
    - ff.ff.2: [2048, 8192] — FFN down
    - pre_norm: LayerNorm [2048]
    - ff_norm: LayerNorm [2048]

  Hidden dim: 2048, FFN: 8192 (gated → 16384 intermediate), Heads: inferred from 6144/2048=3 → likely 16 heads × 128 = 2048

### Latent Conditioners (2 keys, 25M params)
  - latent_conditioners.0: Conv [2048, 4096, 3] — conditions on LLM hidden states (4096 = 2×2048?)

### cond_layer_* (metadata)
  - cond_layer_logits: [8] — 8 RVQ layers
  - cond_layer_scale: [1] — scaling factor

---

## DEGREE 3: The RVQ Depth Decoder (646M params)

### Architecture
  - audio_embeddings: [7168, 4096] — token embeddings for layers 1-7 (7×1024)
  - audio_heads.0-6: [1024, 4096] each — predict logits for each of 7 codebooks
  - pos_embedding: [16, 4096] — positional encoding (16 positions for 8 codebooks + special)
  - projection: [4096, 4096] — project LLM hidden state
  - norm: [4096] — final LayerNorm
  - layers.0-3: 4 Qwen2-style transformer layers:
    - attn: to_q/k/v/o [4096, 4096] each
    - ff: gate_proj/up_proj [6144, 4096], down_proj [4096, 6144]
    - 2× LayerNorm [4096]

### Function
  Input: Global LLM hidden state (4096-dim) + layer 0 token embedding
  Output: Logits for RVQ layers 1-7 (1024 classes each)
  Used during TRAINING to predict discrete acoustic tokens.
  NOT used during inference (inference uses continuous hidden states → flow matching).

---

## DEGREE 4: The Vocoder (54M params)

### Architecture
  - dec_in_proj: [1024, 64, 1] — project Flow-VAE latent (64ch) → 1024-dim
  - conv_in: gated conv [1536, 1024, 7]
  - 4 upsampling blocks with Snake activation:
    Block 0: 1536→768, stride 16 (conv_t [1536, 768, 16])
    Block 1: 768→384, stride 16 (conv_t [768, 384, 16])
    Block 2: 384→192, stride 8 (conv_t [384, 192, 8])
    Block 3: 192→96, stride 4 (conv_t [192, 96, 4])
    Each block: 3 res_units (conv7 + conv1 with Snake)
  - conv_out: [1, 96, 7] → waveform

  Total upsampling: 16×16×8×4 = 8192×
  At 32kHz: 8192× → if input is ~3.9 Hz → output 32kHz
  (Likely operates at a different temporal rate than Flow-VAE decoder)

---

## DEGREE 5: The Complete Music3 Inference Pipeline

### During Training:
  Audio (32kHz) → Flow-VAE Encoder → latent [64, T']
  Latent → RVQ Quantizer → 8 codes per frame [8, T']
  Codes → Hybrid-LLM (8B Global + 0.6B Local) → predicted codes
  Predicted codes → RVQ Depth Decoder → logits for layers 1-7
  Loss: cross-entropy on codes + flow matching loss on latent

### During Inference (what we need to build):
  Lyrics + Description → Condition Encoder
  → Global LLM (8B, autoregressive over frames) → hidden states [4096, T']
  → Local LLM (0.6B, per frame) → hidden states [4096, T']
  → Hidden-state fusion → Flow Matching Transformer (2.4B, 36 layers)
  → Flow-VAE latent [64, T']
  → Flow-VAE Decoder → Audio (32kHz)

  OR (alternative path):
  → Vocoder → Audio (32kHz)

### Key insight: The RVQ tokenizer is NOT needed for inference!
### It's only needed for:
###   1. Training the Hybrid-LLM (we'd need it to fine-tune)
###   2. Encoding existing audio into tokens (for conditioning/continuation)
###   3. Converting the Cleveland album into discrete tokens

---

## DEGREE 6: What We Must Build (the RVQ Tokenizer)

### The Missing Piece: RVQ Quantizer Codebooks
  - Layer 0 codebook: [16384, 64] — semantic tokens
  - Layers 1-7 codebooks: [1024, 64] each — acoustic residual tokens
  - Total: 16384 + 7×1024 = 23,552 codebook entries × 64-dim = 1.5M params (tiny!)

### Training the codebooks:
  Option A: K-means on Flow-VAE latents (from Cleveland album + other audio)
  Option B: VQ-VAE style EMA training with commitment loss
  Option C: Product quantization / residual k-means

### The full quantizer algorithm:
  For each time frame t:
    z = latent[:, t]  # [64-dim vector from Flow-VAE encoder]
    residual = z
    for layer in range(8):
      codebook = codebooks[layer]  # [N, 64]
      idx = argmin_i ||residual - codebook[i]||^2  # nearest neighbor (L2)
      codes[layer, t] = idx
      residual -= codebook[idx]  # subtract matched codeword
    # Final residual should be near-zero if codebooks are well-trained

  For decoding:
    z_recon = sum(codebooks[layer][codes[layer, t]] for layer in range(8))

### C11 Implementation Plan:
  1. wubumm_rvq_quantizer.c — codebooks + k-means training + quantize/dequantize
  2. Train on Cleveland album latents (run through Flow-VAE encoder in C11)
  3. Validate: quantize → dequantize → Flow-VAE decoder → listen to reconstruction

---

## DEGREE 7: MiniMax H3 Video Model — Architecture Summary

### System: 33B dense single-stream Transformer
  - H3-Encoder: Qwen3-VL-32B (hidden states from layer 50)
  - H3-VisualVAE: f16t4d24 (16× spatial, 4× temporal, 24ch), patch 1×2×2
  - H3-AudioVAE: 32kHz → 40Hz, L/R independent, stereo
  - H3-Omni-Transformer: 33B, ~13B in AdaLN (cached at inference), 3D MM-RoPE
  - In-Context Regeneration: model regenerates own 768p→2K (NOT open-sourced)
  - H3-Context-IR: hosted preprocessing (NOT open-sourced)

### Generation Modes:
  - Text-to-Video-Audio (t2va)
  - First/Last-Frame-to-Video-Audio (fl2va)
  - Reference-to-Video-Audio (ref2va): ≤9 images, ≤3 videos, ≤3 audio

### Output: 4-15 seconds, 24 FPS, 768p or 2K, 32kHz stereo audio

### Connection to Music3:
  - Both use Flow-VAE / Qwen LLMs / Flow Matching / 32kHz audio
  - H3 AudioVAE is likely a variant of Music3 Flow-VAE
  - Music3's flow matching transformer architecture is reusable for H3 audio generation
  - Building Music3 inference = building the audio half of H3

---

## PRIORITY ORDER FOR BUILDING

1. ✅ Flow-VAE encoder/decoder — HAVE (dav.pth, 123M params)
2. ✅ Flow Matching Transformer — HAVE (flowmatching_vae.pth, 2.4B params)
3. ✅ Hybrid-LLM — HAVE (Qwen3-8B music-adapted, 16GB)
4. ✅ RVQ Depth Decoder — HAVE (646M params)
5. ❌ RVQ Quantizer Codebooks — MUST BUILD (23,552 × 64 = 1.5M params)
6. ❌ Vocoder C11 port — HAVE weights (54M), need C11 implementation
7. ❌ Flow-VAE C11 inference — HAVE weights, need C11 port
8. ❌ Flow Matching C11 inference — HAVE weights, need C11 port (hardest: 2.4B, 36 layers)
