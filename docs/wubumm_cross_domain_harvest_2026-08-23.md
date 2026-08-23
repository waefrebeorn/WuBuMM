# WuBuMM Cross-Domain Technique Harvest (Wing 3)
Date: 2026-08-23 · Rig: RTX 2080 Super 8GB (Turing, no bf16 tensor fast path beyond FP16) · Targets: Music3 audio engine + H3 video engine (C11 ports)

Ranked by **adoptability-on-our-rig**: training-free or CPU/GGUF-friendly first; anything requiring multi-GPU distillation runs last.

---

## Tier 1 — Adopt now (training-free / inference-only, fits 8GB)

### 1. TeaCache — Timestep-Embedding-Aware Caching
- **URLs:** https://github.com/ali-vilab/TeaCache · https://arxiv.org/abs/2411.19108 · ComfyUI node: https://github.com/welltop-cn/ComfyUI-TeaCache
- **Summary:** Training-free caching: modulates noisy inputs with the timestep embedding so their inter-step deltas approximate output deltas, then skips recomputing blocks whose outputs changed below a threshold. ~1.5–2× speedup on video DiTs (CogVideoX, Wan, Open-Sora) with near-parity metrics. CVPR 2025 Highlight.
- **C11 applicability:** Direct port. The cache logic is just per-block output-delta thresholds on tensors we already compute — pure memory + FLOP skipping, no new weights. Biggest single win for H3 video on our rig.
- **DA risk: LOW.** Zero training, zero extra VRAM beyond cached block outputs. Calibrated on A100-class cards but the mechanism is hardware-agnostic; threshold tables may need one local calibration sweep.

### 2. GGUF quantization practice for video DiTs (city96 line + Q4/Q6 quality studies)
- **URLs:** https://huggingface.co/city96/Wan2.1-I2V-14B-720P-gguf · https://github.com/city96/ComfyUI-GGUF · ViDiT-Q: https://arxiv.org/abs/2406.02540 · S²Q-VDiT: https://arxiv.org/html/2508.04016v3 · Q-DiT: https://arxiv.org/abs/2406.17343
- **Summary:** Community-standard k-quant GGUF (Q4_K_M/Q5_K_M/Q8_0) conversions of Wan2.x DiTs run on consumer cards; papers confirm attention-heavy DiTs need special handling (outlier channels in attention/qkv, timestep-dependent activations). ViDiT-Q shows W8A8 with timestep-aware mixed precision holds quality; S²Q-VDiT keeps salient tokens at higher precision.
- **C11 applicability:** We already do Q4_0 GGUF (per wubu-h3-video-realtime recipe). Upgrades available: (a) keep attention/qkv projections at Q6/Q8 while MLPs go Q4 (channel-wise mixed precision), (b) per-channel scales for qkv vs groupwise elsewhere. Small kernel work in existing C11 ggml path.
- **DA risk: LOW.** All PTQ — no training compute. Papers benchmark on A100 but community GGUF results are literally consumer-card validated.

### 3. Token merging / token caching for DiTs (ToMe-style, post-training)
- **URLs:** Structure-then-Detail ToMe: https://arxiv.org/html/2505.11707v1 · ToMA: https://arxiv.org/html/2509.10918v1 · TokenCache: https://arxiv.org/pdf/2409.18523 · OmniCache: https://arxiv.org/html/2607.23844v1
- **Summary:** Post-training acceleration family: merge/prune redundant spatial-temporal tokens per block (StD-ToMe), reuse merged pairings across steps (CA-ToMe), or cache whole token subsets (TokenCache). 1.3–2× additional speedup composable with step-distillation and caching.
- **C11 applicability:** Composes with #1 — merge tokens early in denoising where detail doesn't matter, restore late. Reduces the dominant attention GEMM cost, which is exactly our bottleneck on 8GB. Moderate kernel complexity (gather/scatter ops).
- **DA risk: LOW-MED.** Training-free variants only. Quality curves published mostly at high res/A100; expect a small local quality-vs-speed calibration pass.

### 4. Diffusion warm-init audio-to-audio editing (inference-time style transfer)
- **URLs:** Audio-to-Audio via Diffusion Warm Initialization: https://arxiv.org/html/2606.18968 · Timbre transfer as inpainting: https://arxiv.org/html/2601.01294v1
- **Summary:** Instead of training an audio-editing model, encode a source track's latents and start diffusion from a noised version of them ("warm start"/SDEdit-style), optionally masking latent regions to inpaint timbre/stems while keeping structure. Zero new training.
- **C11 applicability:** Very high value-to-cost for Music3: gives track restyling, stem-swap, and remix-from-prompt using the existing Music3 sampler plus our VAE/tokenizer latents. Purely orchestration code around the engine we already have.
- **DA risk: NONE.** Inference-only.

---

## Tier 2 — Adopt with modest engineering or small-scale training

### 5. Frame interpolation as cheap frame-rate upsampling (SPEED one-step pixel diffusion VFI)
- **URLs:** SPEED: https://arxiv.org/html/2607.15585v1 · Awesome-VFI list: https://github.com/CMLab-Korea/Awesome-Video-Frame-Interpolation · Semantic FI: https://arxiv.org/html/2507.05173v1
- **Summary:** One-step pixel-space diffusion for video frame interpolation — generates intermediate frames at a fraction of full-video-DiT cost. Lets H3 render fewer keyframes then interpolate to smooth 24fps+.
- **C11 applicability:** Render H3 at low effective frame budget → interpolate. A small dedicated VFI net (even non-diffusion RIFE-class as fallback) is far cheaper than doubling DiT frames. One-step variant is the interesting port target.
- **DA risk: MED.** Using pretrained VFI models = fine locally (small nets, consumer-friendly). Training our own = needs GPU days we'd rather spend elsewhere; recommend pretrained + light finetune.

### 6. Keyframe-conditioned video inpainting/editing (dual-branch context control)
- **URLs:** VideoPainter: https://arxiv.org/html/2503.05639v2 · LoRA-Edit: https://arxiv.org/html/2506.10082v5 · VidSplice: https://arxiv.org/html/2510.21461v1 · Keyframe-guided inpainting (CVPR'25): https://cvpr.thecvf.com/virtual/2025/poster/33806
- **Summary:** Dual-branch DiT inpainting: a frozen backbone provides context, a lightweight branch injects masked-region edits — plug-and-play, any length. LoRA-Edit propagates first-frame edits via masks. Pattern: edit keyframes with a cheap image model, propagate through video with masks.
- **C11 applicability:** Gives H3 "edit one frame / region of a generated clip" without retraining H3 — matches FLUX3-keyframe workflow we already use externally. The branch is small enough to consider even on 8GB if base model is quantized (stacks with #2).
- **DA risk: MED-HIGH.** VideoPainter's branch was trained on multi-GPU nodes; but *using* a released checkpoint is PTQ-compatible. Training our own branch on our rig is unrealistic — plan around released weights.

### 7. Camera-control adapters (CameraCtrl II / AC3D / VD3D lineage)
- **URLs:** CameraCtrl: https://arxiv.org/abs/2404.02101 · CameraCtrl II: https://arxiv.org/abs/2503.10592 · AC3D: https://arxiv.org/html/2411.18673v4 · VD3D: arXiv:2407.12781
- **Summary:** Plug-in adapters injecting Plücker-embedded camera poses into DiT cross-attention/KV layers for precise camera trajectory control, decoupling camera from content motion. VD3D targets large DiTs specifically (KV-injection rather than feature-concat).
- **C11 applicability:** Would give H3 shot-direction control (dolly/orbit) — big product value. Adapter itself is small; the question is whether a released adapter matches H3's architecture (unlikely — MiniMax-specific adapters probably don't exist publicly).
- **DA risk: HIGH if training ourselves** (needs pose-annotated video corpus + multi-GPU). Only viable if we find an adapter for an open DiT whose architecture we've mirrored, then transfer the technique.

---

## Tier 3 — High-value but compute-gated (distillation & realtime)

### 8. Self-Forcing / Self-Forcing++ / Causal Forcing (realtime AR video diffusion)
- **URLs:** Self Forcing: https://arxiv.org/html/2506.08009v1 (+ https://self-forcing.github.io/) · Self-Forcing++ (minute-scale): https://arxiv.org/abs/2510.02283 · Causal Forcing (ICML'26): https://icml.cc/virtual/2026/poster/65646 · MotionStream (follow-up): https://joonghyuk.com/motionstream-web/
- **Summary:** The post-2025 realtime breakthrough line: train autoregressive frame-chunk generation by forcing the model on its own rollout during training, then distill to few-step causal generation — sub-second latency streaming video on a single GPU. HN threads treat this as the "interactive video" unlock. Causal Forcing distills bidirectional multi-step video DiTs into few-step AR models.
- **C11 applicability:** This is exactly what H3 would need for the cohost/streaming use case (frame streams generated faster than playback). Architecture-wise it slots onto any AR-capable DiT.
- **DA risk: HIGH.** Distillation training needs teacher rollouts + adversarial/few-step finetuning — realistically 8×A100 territory for the paper results. Single-GPU distillation of a small model may be feasible but unproven at our scale. Watch for released distilled checkpoints instead.

### 9. DMD/TMD/consistency/adversarial distillation for DiTs (beyond step-LoRA)
- **URLs:** DMD: https://arxiv.org/abs/2311.18828 · Trajectory Distribution Matching (TDM): https://arxiv.org/html/2503.06674v1 · Scale-wise Distillation (SwD): https://arxiv.org/html/2503.16397v2 · Continuous-time consistency models: https://arxiv.org/abs/2410.11081 · DMD+RL: https://arxiv.org/abs/2511.13649 · AAAI'26 phased adversarial equilibrium: https://ojs.aaai.org/index.php/AAAI/article/view/37318
- **Summary:** Distribution-matching distillation (teacher score vs student fake-score) and its 2025–26 successors: trajectory-level matching (TDM), scale-progressive distillation (SwD, good for cascaded/resolution-staged generators like ours), continuous-time consistency models, and adversarial post-training for one-step video (e.g., NVIDIA's APT lineage). These are how 20–50 step samplers become 1–4 step.
- **C11 applicability:** For Music3 especially: a DMD-style few-step music sampler would transform realtime voice/music latency. SwD's scale-wise framing maps neatly onto any multi-resolution audio cascade.
- **DA risk: HIGH.** Requires teacher+student simultaneously resident (two model copies) and stable adversarial training — paper benchmarks are A100/multi-GPU. Feasible follow-on: distill a *small* student with LoRA rank tricks on our rig, accept longer wall-clock. Do not attempt before Tier-1 wins land.

### 10. Data-free streaming consistency distillation for realtime music (direct audio-domain hit)
- **URLs:** Real-Time Interactive Music Generation via Data-Free Streaming Consistency Distillation: https://arxiv.org/pdf/2606.24307 · One-step text-to-audio energy head: https://arxiv.org/html/2605.00329v1
- **Summary:** 2026 audio-domain work: single-step autoregressive music generation via streaming consistency distillation that needs no real training data (data-free — uses only the teacher), enabling interactive/loopable music at realtime. Companion work replaces iterative sampling with a one-step energy-scoring head.
- **C11 applicability:** The closest thing to a recipe for making Music3 realtime-interactive. Data-free property matters because it sidesteps our licensed-corpus constraints.
- **DA risk: MED-HIGH.** Still a distillation run (teacher forward passes dominate); smaller than video counterparts though. Best candidate for our first distillation experiment once Tier 1 frees up VRAM headroom.

---

## Tier 4 — Data-side enablers (cheap, unglamorous, worth queueing)

### 11. Lyric alignment / song-understanding tooling
- **URLs:** STARS (transcription+alignment+style annotation): https://arxiv.org/html/2507.06670v1 · Song understanding/alignment survey-line paper: https://arxiv.org/html/2504.12796v2 · ACE-Step (data pipeline reference): https://arxiv.org/html/2506.00045v1
- **Summary:** Unified singing transcription/alignment frameworks produce word-level lyric timestamps + style annotations — exactly the supervision format Music3-style song generators consume. ACE-Step documents an open data pipeline worth mining.
- **C11 applicability:** Improves our training/eval corpora for lyric-conditioned generation; alignment tools also enable karaoke-style timed captions in cohost output.
- **DA risk: LOW-MED.** Released checkpoints are CPU/small-GPU friendly; running them over our corpus is batch jobs, not training.

---

## Bottom line / recommended order
1. **TeaCache port (#1)** + **mixed-precision GGUF qkv upgrade (#2)** — biggest H3 speedup per engineering hour.
2. **Warm-init audio editing (#4)** — free Music3 feature surface.
3. **Token merging (#3)** stacked on TeaCache.
4. **STARS alignment pass (#11)** over our corpus.
5. **Pretrained VFI (#5)** for frame-budget reduction.
6. Defer: self-forcing/DMD distillation (#8–10) until a released few-step checkpoint or after Tier-1 lands; camera adapters (#7) only if an arch-matching public adapter appears.

**Files created:** `C:\Users\eman5\wubumm_cross_domain_harvest_2026-08-23.md` (this report).
