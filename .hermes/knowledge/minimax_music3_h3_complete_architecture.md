#!/usr/bin/env python3
"""
Complete Research Dossier: MiniMax Music3 + MiniMax H3 Architecture
====================================================================
Date: 2026-08-14
Compiled by: WuBuDesk from official docs + on-disk weight inspection

================================================================================
PART 1: MINIMAX MUSIC3 - FULL ARCHITECTURE
================================================================================

Overview:
  Text/Lyrics + Music Description → Complete songs up to 5 minutes
  32 kHz, 16-bit stereo WAV output
  25 frames per second acoustic frame rate

Pipeline:
  Lyrics ──────────┐
                   ├──→ Hybrid-LLM ──→ Hidden-state fusion ──→ Flow Matching ──→ Flow-VAE Dec ──→ Audio
  Description ─────┘                         ↑
                                            │
                              RVQ Depth Decoder (during training only)

Modules (from modular_model_index.json):
  1. condition_encoder  - encodes text/lyrics conditioning (0.09 GB)
  2. language_model     - Qwen3-8B Global LLM (16.0 GB total, 4 safetensor shards)
  3. transformer        - Flow Matching 2.4B diffusion model (9.06 GB, 2 shards)
  4. tokenizer          - Qwen2Tokenizer (LLM text tokenizer, NOT audio RVQ)
  5. rvq_depth_decoder  - MiniMaxMusic3RVQDepthDecoder (646M params, 2.46 GB)
  6. vocoder            - MiniMaxMusic3Vocoder (54M params, 207 MB)
  7. scheduler          - FlowMatchEulerDiscreteScheduler
  8. dav.pth            - Flow-VAE (123M params, 492 MB) - encoder + flow + decoder
  9. flowmatching_vae.pth - 9.8 GB (full Flow-VAE, possibly extended version)

================================================================================
PART 2: MUSIC3 RVQ TOKENIZER - THE KEY INSIGHT
================================================================================

CRITICAL DISCOVERY (2026-08-14):
  The rvq_depth_decoder IS the RVQ tokenizer decoder. It's NOT a separate model.
  It was downloaded from HuggingFace as part of the modular pipeline.

Architecture (from config.json):
  _class_name: "MiniMaxMusic3RVQDepthDecoder"
  audio_vocab_size: 1024
  hidden_size: 4096
  intermediate_size: 6144
  max_position_embeddings: 16
  num_attention_heads: 16
  num_codebooks: 8
  num_layers: 4

Weight structure (from safetensors inspection):
  audio_embeddings.weight: [7168, 4096]  ← 7 * 1024 = 7168 (layers 1-7 ONLY)
  audio_heads.0-6.weight: [1024, 4096] each ← 7 heads for 7 residual codebooks
  pos_embedding.weight: [16, 4096]
  projection.weight: [4096, 4096]
  layers.0-3.*: 4 transformer layers (Qwen2-style: gate_proj/up_proj/down_proj, attn q/k/v/o)
  norm.weight: [4096]

KEY INSIGHT about RVQ structure:
  - Layer 0 (semantic codebook, 16384 entries) is handled by the LLM directly
    via the embedding/output layers (Qwen3-8B adapted to music tokens)
  - Layers 1-7 (acoustic codebooks, 1024 entries each) are handled by the
    RVQ Depth Decoder (7168 = 7 × 1024)
  - The depth decoder takes the LLM's hidden states + layer 0 token and
    predicts tokens for layers 1-7 autoregressively or in one pass

RVQ Quantization (training tokenizer):
  8 layers of RVQ:
    Layer 0: 16,384 entries (core semantics + structure)
    Layers 1-7: 1,024 entries each (residual acoustic detail)
  Codebook vector dimension: 64 (matching Flow-VAE latent channels)

  For each time frame t:
    z = latent[:, t]  # [64]
    residual = z
    for layer in range(8):
      codebook = codebooks[layer]  # [N, 64]
      idx = argmin ||residual - codebook[i]||^2  # nearest neighbor
      codes[layer, t] = idx
      residual -= codebook[idx]  # subtract codeword

  For decoding:
    z_recon = sum(codebooks[layer][codes[layer, t]] for layer in range(8))

================================================================================
PART 3: MUSIC3 HYBRID-LM ARCHITECTURE
================================================================================

Global LLM (8B, initialized from Qwen3-8B):
  - Predicts the first RVQ codebook (layer 0, 16384 entries) frame by frame
  - Models long-range semantic and structural progression
  - Embedding and output layers adapted to semantic music tokens

Local LLM (0.6B):
  - Predicts the remaining 7 acoustic codebooks (layers 1-7) within each frame
  - Restores fine-grained acoustic information

Training: First optimize semantic codebook, then jointly train all eight.
Inference: Uses fused LLM hidden states → Flow Matching → audio
           (does NOT require the discrete RVQ decoder at inference time!)

================================================================================
PART 4: MUSIC3 VOCODER
================================================================================

MiniMaxMusic3Vocoder (54M params):
  decoder_hidden_dim: 1536
  decoder_input_dim: 1024
  latent_channels: 128
  sampling_rate: 44100
  upsampling_ratios: [8, 8, 4, 2]

Architecture (from weights):
  - conv_in: [1536, 1024, 7] gated conv (weight_g + weight_v)
  - 4 blocks with halving channels: 1536 → 768 → 384 → 192 → 96
  - Each block: conv_t1 (transposed conv for upsampling) + 3 res_units
  - res_units: conv1x7 + conv1x1 with Snake activation
  - conv_out: [1, 96, 7] → mono waveform
  - dec_in_proj: [1024, 64, 1] ← projects Flow-VAE latent (64ch) to 1024-dim
  - Uses Snake activation (not SiLU/ReLU)

NOTE: The vocoder seems to be a separate high-quality decoder path.
      At inference, the main path is: LLM hidden → Flow Matching → Flow-VAE Dec → audio
      The vocoder may be an alternative/enhancement decoder.

================================================================================
PART 5: MINIMAX H3 VIDEO+AUDIO GENERATION MODEL
================================================================================

Overview:
  33B parameter dense single-stream Transformer
  Omni-modal: text + image + video + audio → video + native stereo audio
  Output: up to 15 seconds, 2K resolution, 24 FPS, 32 kHz stereo audio

Core Technologies:
  1. Contextual Omni Representation (CIR)
  2. H3-VAE (visual + audio)
  3. H3-Omni Transformer (33B)
  4. In-Context Regeneration (2K super-resolution)

System Modules:
  - H3-Context-IR: hosted preprocessing (NOT open-sourced)
  - H3-Base: generates 768p video + audio (open-sourced)
  - H3-Regenerate-2K: upscales to 2K in-context (NOT yet open-sourced)

H3-Encoder:
  - Uses full pretrained Qwen3-VL-32B
  - Provides hidden states from layer 50
  - Adds special tokens like <d> to tokenizer

H3-VisualVAE:
  - Temporally causal video autoencoder
  - Spatial compression: 16×, Temporal compression: 4×, 24 latent channels (f16t4d24)
  - Patchified 1×2×2 → effective spatial 32×, temporal 4× for Transformer
  - ViT-based decoder for reduced decoding cost

H3-AudioVAE:
  - Same encoder/decoder for L and R channels (processed independently)
  - 32 kHz audio → 40 Hz temporal rate
  - Inspired by VA-VAE (optimized latent space)

H3-Omni-Transformer (33B):
  - Dense, single-stream (NOT MoE)
  - ~13B params in AdaLN branches (precomputable, not needed for inference)
  - No modality-specific structures in attention/FFN
  - Modality-specific params: input/output layers + AdaLN branches
  - 3D Multimodal RoPE (t, h, w)
  - Native sparse attention (not in initial release)
  - CFG-distilled weights released

H3 Generation Modes:
  - Text-to-Video-Audio (t2va)
  - First/Last-Frame-to-Video-Audio (fl2va)
  - Reference-to-Video-Audio (ref2va): up to 9 images, 3 videos, 3 audio clips

H3 Variants:
  - H3-Base-FL2VA: first-and-last-frame mode
  - H3-Base-Ref2VA: omni-reference mode
  - Both need BF16, 24GB+ VRAM (or CPU offloading for 8GB)

================================================================================
PART 6: ON-DISK INVENTORY (D:/1aivoice/WuBuMM/models/MiniMax-Music3/)
================================================================================

Files present:
  dav.pth                           492 MB   (Flow-VAE: encoder+flow+decoder, 123M params)
  flowmatching_vae.pth             9.8 GB   (extended Flow-VAE)
  config.json                       (model_type: minimax_music3)
  modular_model_index.json          (pipeline index)

  transformer/
    diffusion_pytorch_model-00001   4.62 GB
    diffusion_pytorch_model-00002   4.44 GB
    config.json, index.json

  language_model/
    model-00001 through 00004       16.0 GB total
    config.json, generation_config.json

  condition_encoder/
    diffusion_pytorch_model.safetensors  90 MB
    config.json

  rvq_depth_decoder/
    diffusion_pytorch_model.safetensors  2.46 GB
    config.json

  vocoder/
    diffusion_pytorch_model.safetensors  207 MB
    config.json

  tokenizer/   (LLM text tokenizer - NOT audio)
    tokenizer.json, tokenizer_config.json, chat_template.jinja

  qwen_7B/   (additional Qwen weights)

Total on-disk: ~33 GB

================================================================================
PART 7: WHAT WE NEED TO BUILD (RVQ Tokenizer for C11)
================================================================================

The missing piece is NOT the depth decoder (we have it!).
The missing piece is the RVQ QUANTIZER itself:
  - The codebooks (16384 + 7×1024 entries of dimension 64)
  - The quantization algorithm (nearest-neighbor search + residual subtraction)

These codebooks are PART OF THE TRAINING TOKENIZER, which is separate from
the depth decoder. The depth decoder predicts tokens; the quantizer
produces tokens from continuous Flow-VAE latents.

Options:
  A) Train codebooks on Flow-VAE latents from real audio
  B) Port existing RVQ implementation (EnCodec/DAC) and adapt dimensions
  C) Extract codebooks if they exist somewhere in the model weights

The audio_embeddings in the depth decoder [7168, 4096] are PROJECTION weights,
not codebook entries. They map from token index to hidden state for the
transformer layers.

For the full inference pipeline, we DON'T need the quantizer at all!
The pipeline is: LLM hidden states → Flow Matching → Flow-VAE Dec → Audio
The quantizer is only needed for TRAINING or for encoding existing audio.

================================================================================
PART 8: CONNECTIONS BETWEEN MUSIC3 AND H3
================================================================================

Shared technologies:
  - Both use Flow-VAE (Music3 adapted from MiniMax Speech, H3 has its own)
  - Both use 32 kHz audio
  - Both use Qwen-based LLMs (Music3: Qwen3-8B, H3: Qwen3-VL-32B)
  - Both use flow matching for diffusion
  - H3's AudioVAE is likely related to Music3's Flow-VAE

H3 generates audio jointly with video (one forward pass).
Music3 generates audio only (conditioned on lyrics + description).
H3's audio is simpler (sound effects, dialogue, music).
Music3's audio is complex (full songs with vocals, instruments, structure).

================================================================================
"""
