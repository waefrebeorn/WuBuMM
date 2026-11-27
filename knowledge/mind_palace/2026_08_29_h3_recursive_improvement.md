# 2026-08-29 H3 Full Pipeline — Recursive Improvement Loop

## Status: ALL PIPELINES PASS ✅

## What Works (verified)
1. **BF16 full model** (66 GB, 14 shards, 50 blocks) — PASS, 140 sec total
2. **Int8 VSA model** (22 GB, Kijai, 50 blocks) — PASS, ~140 sec total
3. **GGUF loader** (type-30 norms fixed, Q2_K/Q4_K/K-quants)
4. **Safetensors loader** (F32/F16/BF16/I8/U8 + per-row scale dequant)
5. **VSA bridge** (wubumm_h3block_vsa, dense fallback for short seq)
6. **RAM streaming** (load → forward → free, peak ~3 GB/block)

## Benchmark Results (seq_len=4, CPU C11)
- Load time: 1511 ms/block (78% — disk I/O + dequant)
- Forward time: 1203 ms/block (22% — compute)
- Total: 2700 ms/block → 140 sec for 50 blocks

## Key Research Findings

### LMSYS H200 Benchmark (8×H200, 1344×768, 24fps, 50 steps)
- Diffusers baseline: 74s (5s clip)
- SGLang lossless: 40s (1.87×)
- **SubBlock 0.80 + Cache-DiT stride: 14.68s (5.06×)** ← target
- **Best FL2VA: 13.73s (5.86×)**

### Three Acceleration Layers (compose)
1. **Fused kernels** (2-12× on individual ops)
2. **Cache-DiT** (step reuse — skip redundant denoising steps)
3. **SubBlock sparse attention** (NVIDIA block-sparse forward)

### kijai's Sol-Attn (comfy-kitchen PR #117)
- Training-free block-sparse attention (arXiv 2607.24027)
- All-INT8 with Sage-style smoothed-K INT8 QK + INT8 PV
- VSA mode: tail=False runs softmax over routed blocks only
- coarse_gate adds VSA's gated coarse branch
- 1.80× speedup at T=80k tokens, cos ≈ 0.97 vs dense

### kijai's ComfyUI PR #15958
- gate_compress flag for VSA-trained checkpoints
- to_gate_compress layer: Linear(hidden, inner, bias=False)
- Auto-detected by checking for blocks.0.attn.to_gate_compress.weight

## Architecture Differences Discovered
- **GGUF** (molbal): `blocks.N.attn.qkv_proj.weight` [5376, 21504] FUSED QKV
- **Safetensors diffusers**: `transformer_blocks.N.attn.to_q.weight` [7168, 5376] SEPARATE Q/K/V
- **Safetensors ComfyUI/Kijai**: `blocks.N.attn.qkv_proj.weight` [21504, 5376] FUSED QKV + I8
- **te_dim**: 2688 (full) vs 8 (pruned GGUF)
- **Block spanning**: tensors for same block can be in different shards!

## Speed Optimization Opportunities (Priority Order)
1. **Parallel loading** — load next block while current is computing
2. **Int8 compute** — keep weights in int8, dequant on-the-fly during GEMM
3. **AVX2 microkernels** — vectorize the dense attention + GEMM hot paths
4. **Cache-DiT** — skip redundant denoising steps (needs diffusion loop)
5. **VSA at long seq** — our kernel works but needs seq_len > 64 to activate
6. **Memory-mapped weights** — avoid loading entire block, page on demand
7. **Quantized attention** — int8 QK dot product (like kijai's Sol-Attn)

## Files Created Today
- `src/wubumm_safetensors.h/.c` — safetensors loader with I8/U8/scale support
- `src/attention/wubumm_h3block_vsa.h/.c` — VSA block engine (optimized)
- `tools/h3_safetensors_pipeline.c` — BF16 full model pipeline
- `tools/h3_int8_pipeline.c` — Int8 VSA model pipeline
- `tests/test_seq_scaling.c` — benchmark harness
- `tests/test_h3_timing.c` — timing harness

## Next Mission: End-to-End Video Generation
1. Download Kijai int8 VAE (3.2 GB) → latent decode
2. Implement diffusion loop (50 denoising steps)
3. Add text encoder (Qwen3-VL GGUFFrom our existing 19 GB file)
4. Wire VAE decode → video output
5. Apply Cache-DiT for 2-3× step reduction
6. Target: generate first real video

## Models Available
- `/d/1aivoice/WuBuMM/models/MiniMax-H3/transformer/` — 14 BF16 shards (66 GB) ✅
- `/d/1aivoice/WuBuMM/models/Kijai-H3/` — int8 VSA model (22 GB) ✅
- `/d/1aivoice/WuBuMM/models/MiniMax-H3/ComfyVAE/vae/` — video VAE (4.9 GB) + audio VAE (578 MB)
- `/d/1aivoice/WuBuMM/models/MiniMax-H3/minimax_h3_fl2va_pruned-UD-Q2_K_XL.gguf` — pruned GGUF (7.6 GB)
