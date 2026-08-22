#!/usr/bin/env python3
"""
Research notes: MiniMax Music3 RVQ Tokenizer Architecture

From official MiniMax Music3 documentation:
- 8 layers of Residual Vector Quantization (RVQ)
- Layer 1: 16,384-entry codebook (core semantics + structure)
- Layers 2-8: 1,024-entry codebook each (residual acoustic detail)
- Codebook vector dimension: 64 (matching Flow-VAE latent channels)

Full pipeline:
  Audio (32kHz) -> Flow-VAE Encoder -> latent [64, T]
  Latent -> RVQ Quantizer -> 8 codes per frame [8, T]
  Codes -> Hybrid-LLM -> predicted codes
  Predicted codes -> RVQ Decoder -> latent [64, T]
  Latent -> Flow-VAE Decoder -> Audio

RVQ Algorithm:
  For each time frame t:
    z = latent[:, t]  # [64]
    residual = z
    for layer in range(8):
      codebook = codebooks[layer]  # [N, 64]
      idx = argmin ||residual - codebook[i]||^2  # nearest neighbor
      codes[layer, t] = idx
      residual -= codebook[idx]  # subtract codeword
    # Final residual should be small

  For decoding:
    z_recon = sum(codebooks[layer][codes[layer, t]] for layer in range(8))

Key insight: The codebooks must be TRAINED on the latents produced by the
Flow-VAE encoder. Without training, random codebooks won't produce meaningful
discrete tokens.

Training approach:
  1. Run Flow-VAE encoder on audio dataset -> collect latents
  2. Train RVQ codebooks using k-means or VQ-VAE style training
  3. Use EMA (Exponential Moving Average) for codebook updates
  4. Commitment loss to encourage encoder to produce latent near codebooks

Alternative: Use existing open-source RVQ implementations as reference:
  - EnCodec (Meta): https://github.com/facebookresearch/encodec
  - DAC (Descript): https://github.com/descriptinc/descript-audio-codec
  - dac-pth contains a full DAV tokenizer per earlier research

UPDATE (2026-08-14, later session): The rvq_depth_decoder IS present on disk!
  - D:/1aivoice/WuBuMM/models/MiniMax-Music3/rvq_depth_decoder/
  - 646M params, audio_embeddings [7168, 4096], 7 audio_heads, 4 transformer layers
  - This is the RVQ DEPTH DECODER (predicts layers 1-7 tokens from LLM hidden states)
  - Layer 0 (16384 codes) is handled by LLM embedding/output layers directly

CRITICAL DISTINCTION:
  - RVQ Depth Decoder: PRESENT (predicts discrete tokens from hidden states)
  - RVQ Quantizer Codebooks: MISSING (these convert continuous latents → discrete codes)
    - Layer 0: 16384 codebook entries × 64 dim
    - Layers 1-7: 1024 codebook entries × 64 dim each
    - These are ONLY needed for training or encoding existing audio
    - NOT needed for inference (inference uses LLM hidden states → Flow Matching → audio)

See minimax_music3_h3_complete_architecture.md for full details.
"""
