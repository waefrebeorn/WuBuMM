# RAVEN Streaming LoRA — lily-pad for the 7-hop Kevin-Bacon traversal

> Source node: https://huggingface.co/mvp-lab/MiniMax-H3-RAVEN-Streaming-LoRA (user-supplied).
> Saved referenced per "save everything referenced" mandate. 2026-08-19.

## What RAVEN is
- **RAVEN: Real-time Autoregressive Video Extrapolation with Consistency-model GRPO**
  (Lu, Zuo, Deng — Imperial College London). arXiv 2605.15190 (May 14, 2026).
  [ref: https://arxiv.org/abs/2605.15190, project https://yanzuo.lu/raven]
- A **LoRA adapter (r=128, lora_alpha=128)** that turns `MiniMaxAI/MiniMax-H3` into a
  **causal streaming generator**: video produced chunk-by-chunk, each chunk extrapolated
  from previously generated content (NOT denoised as one bidirectional clip).
- **4-NFE sampling** (video + audio grids) vs the base model's bidirectional denoise —
  a 4x+ sampling-speed improvement. Frames=192, 768x1376, 24fps, causal chunking
  `sink=2, window=2`. [ref: model card https://huggingface.co/mvp-lab/MiniMax-H3-RAVEN-Streaming-LoRA]
- Training/inference/eval CODE: **https://github.com/mvp-ai-lab/RAVEN** — training
  implementations in `projects/minimax_h3/meta_models/`. [ref: https://github.com/mvp-ai-lab/RAVEN]
- HF collection (other artifacts): https://huggingface.co/collections/mvp-lab/raven
- License: MiniMax-H3 Community License Agreement (base model + code + deps compliance).

## Why it matters for WuBuMM (Lego-swap candidate)
- This is a SUPERIOR H3 component: causal streaming + 4-NFE. Our H3 engine (wubumm_h3model)
  currently does bidirectional DiT denoising. Swapping in RAVEN's causal/consistency-GRPO
  scheme is a cosine-gated Lego: port the LoRA + the 4-NFE sampler, gate by cosine vs the
  bidirectional anchor. This is the "improvement" the user wants gathered.
- GRPO + consistency-model training recipe is itself reusable for training the 0.8B student
  (our end-goal of replacing the 8B) — RL-style distillation, complementing OPD+CKA.

## Traversal edges from this node (for the 7-hop delegate)
- hop1: github.com/mvp-ai-lab/RAVEN (training code, meta_models)
- hop1: MiniMaxAI/MiniMax-H3 (base, 19 adapters under it)
- hop1: arXiv 2605.15190 (follow its references → consistency models, GRPO, streaming DiT)
- hop2: other MiniMax-H3 adapters (19) — streaming/distillation variants
- hop2: MiniMax-Music3 equivalents — flow-matching streaming, RVQ, cond-enc, LLM speedups
- hopN: EAGLE-3, LayerSkip, Flex-KD, OPD trainers, llama.cpp/ggml (C/C++ Legos)
