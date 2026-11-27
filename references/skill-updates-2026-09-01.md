# Skill Updates — 2026-09-01 (INT8 GEMM + H3 Pipeline)

## What was updated
- **wubu-h3-turing-speed-v2** (references/sources.md) — Added 2026-09-01 section: INT8 fused-dequant GEMM shader 25, verified timing 109s/step (1.65× over FP32), 4-step pipeline completion, MAX_SHADERS pitfall.

## Protected skill
- **wubumm-engine** (user-owned) — NOT edited per protection rules. Recommendation: `hermes curator adopt wubumm-engine` so future INT8 GPU engine updates can be captured there.

## New session reference
- `C:/Users/eman5/WuBuMM/references/int8-gemm-fused-dequant.md` — Full INT8 shader spec, build commands, verification method, pitfalls.

## Key durable findings
1. Shader 25 (gemm_i8.slang) verified: max_diff ~0.0157 (within INT8 quantization error)
2. MAX_SHADERS must be ≥26 (default 24 causes silent registration failure)
3. 4-step denoise: 8m36s total (109s/step vs 180s/step = 1.65× speedup)
4. 7 shader 25 dispatches in h3vk2_v2.c (Q/K/V/Out/FFN weight matrices)
5. Telegram delivery blocked: TELEGRAM_BOT_TOKEN commented out in .env
