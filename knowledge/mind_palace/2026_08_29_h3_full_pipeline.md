# 2026-08-29 H3 Full Pipeline — Safetensors Lilypad

## Status: DOWNLOAD IN PROGRESS (30-60 min remaining)

## What's Done (verified working)
1. **GGUF loader**: type-30 norm weights fixed (case 30 added, line 285)
2. **VSA C11 kernel**: builds, parity 1.38x vs dense, <10% rel error
3. **VSA bridge** (`wubumm_h3block_vsa.h/.c`): drop-in replacement for dense block engine
4. **Dense video gen** (`h3_video_gen.exe`): PASS — 2-block forward, x sum 0.17→1788→2290
5. **VSA video gen** (`h3_video_gen_vsa.exe`): PASS — 2-block, dense fallback for short seq
6. **Safetensors loader** (`wubumm_safetensors.c`): PASS — 856 tensors, BF16 verified
7. **Full pipeline** (`h3_safetensors_pipeline.c`): BUILT, waiting for download

## Active Download
- **Target**: MiniMaxAI/MiniMax-H3 transformer, 14 shards, ~66 GB BF16
- **Progress**: ~30% (shards at 250-290 MB / 1.5-3.5 GB each)
- **Rate**: ~200-300 KB/s per shard, 14 shards parallel
- **ETA**: 30-60 minutes
- **Path**: `/d/1aivoice/WuBuMM/models/MiniMax-H3/transformer/`
- **Background proc**: proc_60c346804ccb

## Key Discovery: Tensor Naming
- **GGUF** (molbal): `blocks.N.attn.qkv_proj.weight` [5376, 21504] (FUSED QKV)
- **Safetensors** (diffusers): `transformer_blocks.N.attn.to_q.weight` [7168, 5376] (SEPARATE Q/K/V)
- **Safetensors** adaln: [96768, 2688] (te_dim=2688, NOT 8)
- **Safetensors** shard 1: blocks 0-3 + input layers (audio_proj, time_embedder, proj_in/out)
- **Safetensors** shard 14: token_refiner blocks

## Architecture (from real files)
- hidden=5376, heads=56, head_dim=128, inner=7168, ffn=14336
- te_dim=2688 (full model), 8 (pruned GGUF)
- 50 transformer_blocks + 2 token_refiner_blocks = 52 total
- BF16 weights (not Q4_0 as in GGUF)

## Next Steps After Download
1. Run `h3_safetensors_pipeline.exe` on complete shards
2. Verify all 50 blocks load correctly
3. Run full forward pass
4. Compare output vs 2-block GGUF demo

## Files
- `src/wubumm_safetensors.c` — safetensors loader (F32/F16/BF16)
- `src/attention/wubumm_h3block_vsa.c` — VSA block engine
- `tools/h3_safetensors_pipeline.c` — full pipeline entry point
- `build/h3_safetensors_pipeline.exe` — compiled binary (344 KB)
