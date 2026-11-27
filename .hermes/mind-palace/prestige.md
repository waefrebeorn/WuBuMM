# WuBuMM — Multimedia Engine Prestige (2026-08-27)

## Purpose
WuBuMM is the C11 native multimedia engine that runs both MiniMax models (H3 video + Music3 audio) at maximum speed on this rig. It is NOT a training pipeline — it is the inference engine that replaces ComfyUI with pure C11 kernels + Vulkan compute.

## Architecture
- **92 C11 source files** in `src/` — opaque structs, minimal includes, self-contained modules
- **Vulkan GPU accelerator** (`wubumm_vk.c`, `wubumm_vk2.c`) — compute shaders for matmul, RMSNorm, attention
- **GGUF loader** (`wubumm_gguf.c`) — loads quantized weights directly
- **H3 video path**: DiT transformer + video VAE + audio VAE + flow matching
- **Music3 path**: 8B Qwen3 Global LLM + 0.6B Local LLM + 2.4B Flow Matching + 123M Flow-VAE + RVQ decoder
- **Shared kernels**: GQA attention, RoPE, RMSNorm, Snake activation, RVQ quantization, flow blocks

## Current State (2026-08-27)
- **Music3**: Full 8B Qwen3 runs end-to-end (36 layers, real logits, autoregressive generation). Flow-matching transformer block runs at 14.5 ms/step on real weights. ~5× faster with BF16 + OpenMP.
- **H3 Video**: ComfyUI parity path working (4-step Turbo LoRA, ~164s for 5s clip at 0.2MP). C11 engine in progress.
- **Training**: WuBu-TAEH3 tiny decoder at 28% (2800/10000 steps, l1=0.038) with Turbo-VAED loss recipe.

## The Shift
Previous work focused on ComfyUI-based generation + Python training loops. The shift is to **WuBuMM expansion** — moving ALL inference into the C11 engine for both models, eliminating Python/ComfyUI overhead entirely. Target: realtime H3 video decode + Music3 synthesis on 8GB Turing.

## Priority Queue
| Priority | Task | Impact |
|----------|------|--------|
| P0 | Wire SLA LoRA into ComfyUI runner (2.5× speedup) | Immediate |
| P0 | Wire TE-Speed block-cache node | Immediate |
| P0 | Wire CAB-2 low-step sampler (12-step = 40% faster) | Immediate |
| P1 | WuBuMM C11 Music3 inference path | Core engine |
| P1 | WuBuMM C11 H3 video inference path | Core engine |
| P1 | WuBu-TAEH3 v2 training completion | Better decoder |
| P2 | Token reduction (24% speedup) | Research |
| P2 | 2-step distillation training | Research |

## Verification
- Music3 Qwen3: ✅ real logits verified vs reference
- Flow matching: ✅ 14.5 ms/step on real weights
- H3 ComfyUI parity: ✅ 4-step Turbo LoRA working
- WuBu-TAEH3: 🔄 training 28% complete
