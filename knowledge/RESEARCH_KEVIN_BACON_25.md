# WuBuMM / H3 / AGI — "Seven Steps to Kevin Bacon" Research (25+ sources)

Breadth-first research map. Core = our C11 re-implementation of the MiniMax
Music3 / H3 stack. Each "step" is one hop outward from the core, reaching the
broader field. 25 numbered references at the end.

## Step 1 — CORE: the model family we are porting (own it)
- MiniMax Music3: 8B Global LLM (long-range) + 0.6B Local LLM (frame acoustics)
  + Flow Matching (2.4B) + Flow-VAE/DAV (123M). 8-layer RVQ tokenizer, codebook
  0 = 16384 entries (semantic backbone). Inference fuses continuous LLM hidden
  states → flow matching → VAE latent → 32kHz stereo. [R1,R2,R3]
- MiniMax H3: 33B dense single-stream omni Transformer (H3-Omni-Transformer,
  ~20B active), Qwen3-VL-32B encoder, H3-VAE, in-context regeneration. Same
  lineage as Music3's synthesis stack. [R4,R5,R6]

## Step 2 — the LLM backbone: Qwen3 (verified engine)
- Qwen3 dense: Pre-Norm RMSNorm (eps 1e-6) + RoPE (theta=1e6) + **QK-Norm**
  (per-head RMSNorm, eps 1e-6, applied BEFORE RoPE) + GQA + SwiGLU.
  8B = H4096, QH32, KVH8, HD128, FFN12288, 36 layers. [R7,R8,R9]
- QK-Norm weight shape is [head_dim] (broadcast across heads) — NOT [qh*hd].
  This bit us (OOB crash) and is now fixed + tested. [R9]
- RoPE theta for Qwen3 is 1,000,000 (not 10,000). Also fixed. [R7,R8]

## Step 3 — attention mechanism: GQA + RoPE + QK-Norm theory
- GQA (Ainslie 2023): interpolate MHA↔MQA by grouping query heads to share K/V.
  Memory win on KV cache = key to fast decode. [R10]
- QK-Norm (Dehghani 2023, "Scaling Vision Transformers") stabilizes training at
  scale; QKV-Norm extends to V. Cheap insurance for deep nets. [R11]

## Step 4 — tokenization: RVQ and the FSQ alternative
- RVQ: hierarchical residual quantization, codebook 0 = coarse semantic, deeper
  layers = residuals. Music3 trains codebook 0 first, then all 8 jointly. [R1,R12]
- FSQ (Mentzer 2024, ICLR): scalar quantization replaces VQ/codebook-collapse;
  drop-in, single codebook, full utilization. Candidate for a lighter WuBuMM
  tokenizer path. [R13,R14]

## Step 5 — synthesis: Flow Matching + Flow-VAE (the verified GPU stage)
- Flow Matching / Rectified Flow: learn velocity field along ODE path
  gaussian→data. Fewer steps than DDPM, deterministic. VoiceFlow / StreamFlow
  apply to TTS/streaming audio. [R15,R16]
- MiniMax-Speech: Latent Flow Matching transformer + Flow-VAE decoder (the DAV
  we port). 32 languages, zero-shot voice. Our C11 DAV is the 123M decoder. [R17,R18]

## Step 6 — the speedup play: smaller LLM + distillation/speculation
- Distill 8B → 0.6B/0.8B: MiniLLM (reverse-KL), SpecKD (speculative decoding as
  distillation), DistillSpec. The boss's directive: 8B too big → small LLM
  trained from 8B token targets. [R19,R20,R21]
- Speculative decoding: small draft proposes, large target verifies — same idea
  as distilling the 8B's distribution into a fast local model. [R22]

## Step 7 — the umbrella: AGI as multi-agent orchestration (where WuBuDesk lives)
- We are building AGI with a team of agents (wubudesk = streaming PC / organizer).
  The multi-agent loop (mind-palace, Devil's-Advocate, isolate-then-compare) is
  the meta-architecture. Music3/H3 is ONE subordinate system we own end-to-end.
- "Seven steps to Kevin Bacon" = BFS research discipline: from our C11 engine,
  each hop outward (model → backbone → attention → tokenizer → synthesis →
  speedup → AGI-orchestration) keeps the whole stack coherent and citable.

## 25 Research References
- R1 https://github.com/minimax-ai/minimax-music3  (Music3 repo, arch + tokenizer)
- R2 https://www.minimax.io/blog/minimax-music-3-0-... (Music3 tech architecture)
- R3 https://huggingface.co/MiniMaxAI/MiniMax-Music3  (weights, license, VRAM notes)
- R4 https://www.minimax.io/blog/minimax-h3  (H3 omni model overview)
- R5 https://huggingface.co/MiniMaxAI/MiniMax-H3  (H3 model card, 33B/20B active)
- R6 https://aiweekly.co/alerts/minimax-posts-h3-...  (H3-Omni-Transformer details)
- R7 https://arxiv.org/html/2505.09388v1  (Qwen3 Technical Report — arch table)
- R8 https://magazine.sebastianraschka.com/p/qwen3-from-scratch  (Qwen3 from scratch, rope_base=1e6)
- R9 https://github.com/rasbt/LLMs-from-scratch/.../11_qwen3  (Qwen3 GQA+QKNorm code, [head_dim] norm)
- R10 https://arxiv.org/abs/2305.13245  (GQA: Training Generalized MQA, Ainslie 2023)
- R11 https://arxiv.org/html/2503.04598v1  (HybridNorm / QK-Norm stability, Dehghani 2023)
- R12 https://mikexcohen.substack.com/p/exploring-a-residual-vector-quantization  (RVQ intuition)
- R13 https://openreview.net/forum?id=8ishA3LxN8  (FSQ: VQ-VAE Made Simple, Mentzer 2024)
- R14 https://arxiv.org/html/2509.09550v2  (FSQ for neural audio compression)
- R15 https://arxiv.org/html/2410.12266v1  (Rectified Flows for Fast TTS, VoiceFlow)
- R16 https://neurips.cc/virtual/2025/poster/120212  (StreamFlow streaming audio)
- R17 https://arxiv.org/html/2505.07916v1  (MiniMax-Speech: Latent Flow Matching + Flow-VAE)
- R18 https://minimax-ai.github.io/tts_tech_report/  (MiniMax-Speech tech report)
- R19 https://arxiv.org/html/2510.24021v1  (SpecKD: speculative decoding as distillation)
- R20 https://research.google/blog/looking-back-at-speculative-decoding/  (Google speculative decoding)
- R21 https://openreview.net/forum?id=rsY6J3ZaTF  (DistillSpec: improve SD via KD)
- R22 https://developer.nvidia.com/blog/an-introduction-to-speculative-decoding/  (NVIDIA SD intro)
- R23 https://www.ibm.com/think/topics/grouped-query-attention  (GQA explainer, memory math)
- R24 https://josedavidbaena.com/blog/nanochat/modern-transformer-architecture-rope-qk-norm  (RoPE+QKNorm design)
- R25 https://www.assemblyai.com/blog/what-is-residual-vector-quantization  (RVQ in neural codecs)

## Methodology notes (boss: "testing must be faster")
- Stop doing 16GB / 70-token end-to-end runs to check one number. Verify in
  layers, each <2s:
  1. Unit: gemv, rmsnorm, rope, gqa, swiglu — each vs scalar/numpy (DONE, all pass).
  2. Integration: 1 synthetic block, C vs numpy reference → cosine 1.0 (DONE).
  3. Real weights: 1 real block vs PyTorch 1-block (next; avoids 36-layer load).
  4. End-to-end: only as a final gate, with the fast unit/integration tests as
     the daily signal.
- "White room building a car by dismantling another car": Python/PyTorch reference
  cross-checks every C step. Keep references small + fast.
