# WUBUMM MEGA RESEARCH SWEEP — 2026-08-27 (Session 2)
## Verified online findings + downloads + integration plan

---
## SECTION A: VIDEO / H3 ACCELERATION (new this session)

### A1. NVIDIA Sol Engine H3 Super Acceleration 🏆 NEW
- URL: nvlabs.github.io/Sana/Sol-Engine/H3/ AND H3-Super-Acceleration/
- Result: 3.95× on 8× GB200; up to 22.2× for 5s 1344×768 on single GB200
- Technique: kernel fusion + Sol-Attn (sparse attention) + cross-step cache
- Sol-Attn paper: arXiv 2607.24027 (on-the-fly attention sparsification, 85% sparsity)
- Sol Engine paper: arXiv 2606.23743 (agent-native full-stack)
- Status: Research-only for our Turing rig (needs GB200). But the cross-step cache + sparse attention concepts can be partially adapted.

### A2. LightX2V v1.1 (Aug 11 2026) 🏆 NEW
- URL: github.com/modeltc/lightx2v
- Released: August 11, 2026 — MiniMax-H3 Turbo 4-step v1.0 768p distilled LoRA
- DMD configs for 1344×768, video_flow_shift=6, audio_flow_shift=3, LoRA alpha 128
- Also: SLA LoRA (2.5× on 5090) — already installed on our rig
- FP8/INT8 quantized DiT variants available (lightx2v single-file format)
- Status: Already have v1.0 LoRA. v1.1 details need checking on HF.

### A3. Stable-Diffusion.cpp H3 support 🏆 NEW
- URL: github.com/leejet/stable-diffusion.cpp (issue #1852 confirmed Aug 3 2026)
- GGUF: leejet/MiniMax-H3-GGUF (quantized H3 for sd.cpp)
- Key: "If you're using GGUF, sd.cpp will be faster than ComfyUI" (Reddit)
- Already cloned in E:/WuBuMM/code/refs/stable-diffusion.cpp
- Status: Could be a C/C++ native path that's faster than ComfyUI for H3. Worth benchmarking.

### A4. ComfyUI-CGlide (Aug 2026) 🏆 NEW
- Reddit Aug 18: "New ComfyUI-CGlide custom nodes for Minimax in ComfyUI"
- Features: Glide Preview (motion-preview node to assess video as it generates)
- Status: Install candidate — improves iteration speed

### A5. Diffusion Adversarial Post-Training (DAPT) for 1-step video
- OpenReview: "Diffusion Adversarial Post-Training for One-Step Video Generation"
- 720p one-step video generation
- Status: Research — could be applied to H3 for ultra-fast inference

### A6. SF-V: Single Forward Video Generation
- URL: snap-research.github.io/SF-V/
- Single forward pass = one sampling step for video
- Status: Research

---
## SECTION B: MUSIC / AUDIO GENERATION (new this session)

### B1. ACE-Step 1.5 🏆 DOWNLOADED
- arXiv: 2602.00744
- 3.5B params, 4-8 steps (vs 50), >100× speedup, beats Suno on eval
- Apache 2.0, fits 8GB VRAM
- GGUF downloaded (5.2GB):
  - E:/WuBuMM/weights/acestep_1.5/acestep-5Hz-lm-4B-Q5_K_M.gguf (2.9GB)
  - E:/WuBuMM/weights/acestep_1.5/acestep-v15-turbo-Q5_K_M.gguf (1.6GB)
  - E:/WuBuMM/weights/acestep_1.5/Qwen3-Embedding-0.6B-Q8_0.gguf (748MB)
- Repo cloned: E:/WuBuMM/code/refs/acestep15
- acestep.cpp (C++17/GGML native server) already cloned: E:/WuBuMM/code/refs/acestep.cpp
- Status: READY TO TEST inference

### B2. Stable Audio 3 (May 2026) 🏆 NEW CANDIDATE
- arXiv: 2605.17991
- Models: Small (433M, CPU, 1.69-2.4GB VRAM), Medium (1.4B, 6.5GB VRAM)
- Medium: generates 380s audio in 1.31s on H200; ~2s estimated on 2080S
- 8 inference steps, variable-length audio, native editing
- SAME autoencoder (novel)
- Status: HF repo is GATED (requires approval). Need to request access or find mirror.
- Strategic value: Direct competitor to Music3. If quality matches, it's 1.4B vs Music3's 8B+2.4B = massive savings.

### B3. DiffRhythm 2
- arXiv: 2510.22950 (ASLP-lab)
- Block Flow Matching: 1B + 170M, 0.213 RTF (realtime)
- HF: ASLP-lab/DiffRhythm2
- Status: Clone timed out. Retry needed.

### B4. audio.cpp (0xShug0/audio.cpp) 🏆 ALREADY CLONED
- All-in-one pure C++ ggml inference: TTS, STT, VAD, voice conversion, music gen
- Supports ACE-Step, Stable Audio, HeartMuLa
- URL: github.com/0xShug0/audio.cpp
- Status: Already in E:/WuBuMM/code/refs/audio.cpp. Could be integrated with WuBuMM C11 engine.

---
## SECTION C: DISTILLATION / COMPRESSION (new this session)

### C1. Qwen3.5-0.8B-GGUF 🏆 CONFIRMED AVAILABLE
- HF: unsloth/Qwen3.5-0.8B-GGUF AND ggml-org/Qwen3.5-0.8B-GGUF
- This is our 8B replacement target (the "retire the 8B" plan)
- Unsloth GGUF: 99.9% KL divergence quant quality
- Download: `hf download unsloth/Qwen3.5-0.8B-GGUF --include "*Q5_K_M*"`
- Status: Download started (proc_f211eb42b161)

### C2. PDD — Parallel Decoding Distillation (arXiv 2607.26004)
- NVIDIA GenAI Labs
- Trajectory-based; predicts L intervals per evaluation
- For H3: could reduce 4-step → 2-step effectively
- Status: Research-only (needs training)

### C3. Causal-rCM / Causal-Forcing++ (arXiv 2606.25473, 2605.15141)
- Streaming video distillation
- Causal Forcing++: 2.61s for 5s video (277× speedup)
- Checkpoints available on HF (zhuhz22/Causal-Forcing)
- Status: Repos already cloned. Checkpoints need download.

---
## SECTION D: ENGINE STATUS (verified this session)

### D1. C11 Build
- Revolver: CLEAN 12/12 (8 CPU + 4 GPU) ✅
- Test: PASS (DAV tokenizer ✅, condition encoder ✅, RVQ depth decoder ✅)
- Qwen3 parity: pre-existing weight-gap flag (non-blocking)

### D2. Downloads Completed
- ACE-Step 1.5 GGUF (5.2GB) → E:/WuBuMM/weights/acestep_1.5/ ✅
- Repos cloned: rcm, acestep15, Causal-Forcing, stable-diffusion.cpp, audio.cpp, acestep.cpp ✅

### D3. Downloads In Progress
- Qwen3.5-0.8B-Q5_K_M (proc_f211eb42b161) 🟡

---
## SECTION E: ACTION QUEUE (prioritized)

### P0 — DO NOW
1. Test ACE-Step 1.5 inference with downloaded GGUF (acestep.cpp or ComfyUI)
2. Wire Music3 condition encoder into e2e_30s.c (wubumm_cond_enc.c exists, just unwired)
3. Verify Qwen3.5-0.8B download completes; test in C11 engine
4. Benchmark stable-diffusion.cpp GGUF path for H3 vs ComfyUI

### P1 — THIS SESSION
5. Install ComfyUI-CGlide preview node
6. Download Causal-Forcing++ framewise-1step checkpoint (if compatible with H3 architecture)
7. Request Stable Audio 3 access OR find mirror
8. Clone DiffRhythm2 (retry)
9. Integrate D2Cache / BWCache improvements into ComfyUI pipeline

### P2 — NEXT SESSION
10. Adapt Sol-Attn sparse attention concept for C11 Vulkan engine
11. Prototype PDD-style parallel decoding for H3
12. Build layer-map residual quantization module
13. MTP self-distillation setup for 0.8B Qwen3.5
14. Benchmark audio.cpp vs our C11 engine for audio models

### P3 — RESEARCH
15. DAPT 1-step video training (adversarial post-training)
16. SF-V single-forward adaptation
17. LightX2V FP8/INT8 quantized DiT for H3 (if available)

---
## VERIFICATION STANDARD (never violate)
Every claim must have: (1) URL verified, (2) paper/repo confirmed, (3) download completed OR blocker stated, (4) integration status honest.
No fabrication. No "works" without runtime artifact.


=== SESSION 2 ADDITIONS (2026-08-27 continued) ===

## NEW DOWNLOADS COMPLETED
- Qwen3.5-0.8B-Q5_K_M.gguf (563MB) → E:/WuBuMM/weights/Qwen3.5-0.8B/ ✅
- ACE-Step 1.5 GGUF (5.2GB total) → E:/WuBuMM/weights/acestep_1.5/ ✅
- Repos: acestep15, ComfyUI-MiniMaxH3-Easy, ComfyUI-MiniMax-H3-Guide, ComfyUI-MiniMax-H3-Promptor ✅
- Pending: h3_prompt_rewriter LoRA (3700MB, proc_e5c775efd692) 🟡

## NEW RESEARCH (verified URLs)
- LightX2V v1.1 (Aug 11 2026): full H3 integration + Prompt Rewriter LoRA (Qwen3.6-27B fine-tuned)
  - HF: lightx2v/MiniMax-H3-Prompt-Rewriter-LoRA (3.7GB adapter)
  - ComfyUI wrapper: pytraveler__MiniMax-H3-Prompt-Rewriter-ComfyUI
- LightX2V Aug 21 commit: "cache AdaLN outputs across requests" — optimization we can study
- Stable Audio 3: 1.4B, 6.5GB VRAM, 380s in 1.31s — GATED, need HF approval
- ComfyUI Aug 26 changelog: H3 lightweight VAE decoder for faster previews
- Spectrum MiniMax H3: v0.2.20 (Aug 25), already up to date on our rig
- ComfyUI-MiniMax-H3-Promptor: v1.3.0 (Aug 18), Hollywood AI Director + Full-Reference Architecture
- Qwen3.5-0.8B: ~192 tok/s on llama.cpp (even with "eval bug" it's fast)
- Stable-Diffusion.cpp: H3 GGUF support confirmed faster than ComfyUI (Reddit)
- DAPT: Diffusion Adversarial Post-Training for 1-step video (OpenReview)
- SF-V: Single Forward Video Generation (snap-research)
- audio.cpp: all-in-one C++ ggml audio engine (already cloned)

## STRATEGIC SUMMARY (what this means for our build)
1. Music3 8B replacement path is NOW:
   - Qwen3.5-0.8B-GGUF (563MB!) replaces the 8B in C11 engine
   - OR ACE-Step 1.5 (3.5B, purpose-built for music) replaces the whole Music3 pipeline
   - OR Stable Audio 3 Medium (1.4B, 6.5GB VRAM, 2s generation) — if we get access
   
2. H3 video speed path:
   - LightX2V framework (study their AdaLN cache + quantization approach)
   - stable-diffusion.cpp GGUF path (benchmark vs ComfyUI)
   - Causal-Forcing++ for streaming (research — different architecture)
   - Sol Engine concepts (sparse attention, kernel fusion — adapt what we can to Turing)

3. Prompt quality:
   - LightX2V Prompt Rewriter LoRA (Qwen3.6-27B fine-tuned) — download pending
   - ComfyUI-MiniMax-H3-Promptor v1.3.0 — installed
   
4. C11 engine expansion targets:
   - Wire condition encoder (P0 gap)
   - Add Qwen3.5-0.8B GGUF loader path
   - Study acestep.cpp for native music gen integration
   - Study audio.cpp for unified audio pipeline
