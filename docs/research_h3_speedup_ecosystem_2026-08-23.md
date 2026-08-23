# MiniMax H3 Video Speedup Ecosystem — Research Report (Wing 1)

**Date:** 2026-08-23 · **Target rig:** RTX 2080 Super 8GB (Turing sm_75, FP16 tensor cores only — no BF16, no FP8), Ryzen 5 3600
**Method:** web research (HF model/discussion pages, GitHub repos/issues, Reddit r/StableDiffusion & r/comfyui via search snippets, ComfyUI docs/wiki/blog, YouTube descriptions). Reddit full threads could not be scraped (blocked); Reddit findings below rest on search-index snippets + corroborating sources.
**Standard:** Claim → Verify → Risk → Mitigate, with **verified / claimed-unverified** split.

---

## TL;DR for WuBuMM on 2080 Super

The stack that the ecosystem converges on, in stacking order:

1. **Turbo LoRA at 6–8 steps** (larryvrh `v4_step600_ema` is the community-recommended default; lightx2v v1.0 is the official-lineage one) → ~5× sampling speedup vs 20 steps.
2. **SageAttention v1 (Triton QK-int8/PV-fp16)** — SageAttention2's fast CUDA path needs fp16 accumulation unsupported on sm_75; v1 Triton still gives ~1.7–2× attention speedup on Turing.
3. **EasyCache** (~25% over ~100 frames) or Spectrum node (~45–50% claimed) — pick one; they don't combine well.
4. **Q4_K GGUF DiT** (10.6 GiB, offloaded) + Q2_K text encoder + fp8mix video VAE.
5. **Sweet spot: 480p–576p, ≤10 s, 20 steps→4–8.**

Realistic outcome: minutes-per-clip drops to roughly 1–3 min/5s clip at 480p — **near-realtime (≤1×) is NOT credibly reported by anyone on an 8GB Turing card**; all sub-minute claims come from ≥16GB Ada/Blackwell cards.

---

## A. VERIFIED findings

(Verified = multiple independent sources, published numbers, or first-party repo/docs statements.)

### A1. Turbo LoRAs — the primary lever (~5×)
| Item | Detail | Source | Date |
|---|---|---|---|
| lightx2v/Minimax-h3-Turbo v0.1/v1.0 | Official-lineage DMD-distilled 4-step (768p) and 8-step LoRAs, bf16, Apache-2.0; ComfyUI-repacked variants; alpha=128, video_flow_shift=6/audio_flow_shift=3 in LightX2V pipeline | https://huggingface.co/lightx2v/Minimax-h3-Turbo ; https://github.com/modeltc/lightx2v ; docs.comfy.org tutorial | Aug 2026 |
| larryvrh/MiniMax-H3-Turbo-Lora | First speed LoRA (Aug 5). ckpt200 initial; ckpt500; **ckpt850 "best 4-step under motion"**; **v4_step600_ema = recommended default**. Needs custom Turbo sampler: H3 runs separate video/audio flow schedules, stock samplers over-step audio at 4 steps | HF larryvrh/MiniMax-H3-Turbo-Lora; comfyui-wiki news 2026-08-06; awesome-minimax-h3-integration | Aug 2026 |
| drbaph pruned conversions | Pruned-base-compatible key conversions (592 MiB) incl. v4_step600 ema pruned; also rank-21-resized small variants (298 MiB) | https://huggingface.co/drbaph/MiniMax-H3-Turbo-Lora-ComfyUI | Aug 2026 |
| tutu NFE LoRA | `tutututututu/Tutu-MiniMax-H3-AudioVideo-20to8-NFE-LoRA` (steps 100/200/300) — 20 NFE→8 NFE, audio+video | HF repo (via awesome index) | Aug 2026 |
| Kijai rank-21 resize | 300 MiB avg-rank-21 resize of lightx2v v0.1 | Kijai/MiniMax-H3_comfy | Aug 2026 |

- **Quality regression (verified, consistent across sources):** at 4 steps, output is noticeably softer AND **the audio track degrades/breaks**; fast motion smears. Community comfort zone is **6–8 steps**. Sources: comfyui-wiki 2026-08-06 ("4 steps… noticeably softer, 6-8 steps comfort zone"), awesome index ("At 4 steps the audio track can degrade along with fast motion; 6–8 helps both"), note.com kongo_jun ("audio breaks when using this LoRA anyway").
- **Compatibility trap (verified):** larryvrh original LoRA requires a NON-pruned base checkpoint; ComfyUI ships pruned checkpoints, hence drbaph/QrusherZA conversions. Also INT8-ConvRot LoRA repacks exist (rzgar, t8star) needing ComfyUI-LoraInt8Loader; t8star warns its int8 4-step LoRA needs a dual-clock sampler or 8–10 steps.
- **Risk notes:** "5×" is a sampling-time ratio (20→4 steps), not end-to-end; YouTubers repeat it loosely. The 10-scene Reddit comparison exists but thread content unverified. EMA checkpoints can ghost at early checkpoints (wiki).

### A2. Cache/skip nodes
| Node | Mechanism | Claimed numbers | Source | Status |
|---|---|---|---|---|
| EasyCache (native ComfyUI) | Timestep feature cache built into ComfyUI | "~25% speedup >100 frames" per user benchmark; Medium (xhinker) claims Sage+EasyCache ">100% combined" | HF Comfy-Org discussion #26; xhinker.medium.com | Verified magnitude (25%) from user bench; >100% combined = claimed-unverified |
| ComfyUI-Spectrum-MiniMax-H3 (xmarre, 558★, active through Aug 22) | Chebyshev ridge-regression forecasting of post-transformer features; skips selected transformer evals; explicit non-bit-identical disclaimer; adaptive scheduling + native fallback | Author-side benchmarks; users report "almost halves generation time"; one 5090 user found it no faster than EasyCache >100 frames | github.com/xmarre/ComfyUI-Spectrum-MiniMax-H3; HF discussion #26 | Verified existence/mechanism; magnitude partially self-reported → treat as claimed-unverified until you measure |
| ComfyUI-MiniMaxH3-TeaCache (Icyoung) | TeaCache timestep caching ported to H3 | "66% speedup at default threshold" vs TE-Speed's 45% claim; "~3x" in About line; hardware = CMP 170HX (GA100) | github.com/Icyoung/ComfyUI-MiniMaxH3-TeaCache | Repo numbers self-reported on a non-Turing card → claimed-unverified |
| TE-Speed-MiniMaxH3 (tl2012tl) | Block-cache accelerator, v3.2 adapts to block prefetch, 4/8-step LoRA mode auto strategy, long-video cache strategy | Marketed 45% | github.com/tl2012tl/TE-Speed-MiniMaxH3 | ⚠️ compiled `.pyd`, no license stated — supply-chain/trust risk; avoid in WuBuMM |
| comfyui-minimax-h3-blockcache-T8 | Block cache node from T8mars | No public numbers found | github.com/T8mars/comfyui-minimax-h3-blockcache-T8 | Unverified |

### A3. Attention kernels on Turing (critical for the 2080 Super)
- **Verified:** SageAttention2's fastest path requires FP16 PV accumulation, which is only correct/fast on Ampere+ (sm_80+). On sm_75 the fp16-accum CUDA kernel produces wrong results ("static image output on SM_75" bug, thu-ml/SageAttention issue #162) or falls back. Issue #197 (RTX 2060) shows the working config: **SageAttention 1 Triton kernel (`qk_int8_pv_fp16_triton`) ≈ 2× xformers baseline FLOPs on Turing**; the fp16-accum CUDA kernel there was explicitly "fast but WRONG."
- Mitigation for us: use sageattention==1.0.6 (Triton) or `--use-sage-attention` with the Triton backend; never force fp16 accumulation flags on this card.
- Sol-Attn (kijai) is SM89–SM121 only → **not available on Turing**; a 5090 datapoint showed Kitchen/Sol attention gave zero gain for H3 anyway (HF discussion #26).

### A4. Quantization levels that keep quality
- **Unsloth GGUF set (Aug 10, verified lineup):** FL2VA pruned Q2_K 6.26 → Q3_K 8.16 → UD-Q3_K_XL 8.90 → Q4_K 10.64 → Q5_0 12.97 → Q6_K 15.45 GiB (+ Ref2VA mirror). Plus Qwen3-VL TE GGUFs Q2_K_M 12.2 / Q4_K_M 17.0 GiB. Sources: unsloth/MiniMax-H3-GGUF; comfyui-wiki 2026-08-10; awesome index.
- **Community guidance (awesome index, maintained by MiniMax-AI):** 12–16GB tier = pruned Q4_K_M GGUF (10.64) or nvfp4 (11.67) + TE Q2_K (7.91) + fp8mix VAE pair; "IQ1_S noticeably drops quality." For our 8GB: Q4_K (or UD-Q3_K_XL) with aggressive offload; Q2_K only if desperate.
- molbal/MiniMax-H3-GGUF: hand-tuned mixed "U16G" layout (INT8+Q4_0) tuned for 16GB cards — faster than Q4_0 *there*; not obviously applicable at 8GB.
- **Note:** GGUF dequant happens on the fly; quant level mostly saves VRAM/offload traffic, not compute. On an 8GB PCIe-bound card, smaller quants can actually help wall-clock by cutting offload volume.

### A5. Resolution/frame sweet spots (8GB class)
- Verified data points: 4070 Ti Super (16GB) = 5s clips in ~5–6 min base (Reddit r/comfyui 1vflhue). 8GB tutorial (ng6QSeqN8dE): 5s 720p I2V, Turbo LoRA 4 steps + low-VRAM mode ≈ **19 minutes**. Another 8GB workflow demos **864×480, 10 s** as the result envelope (UM5-YZDXBxQ).
- Sweet spot consensus: 480p-class (e.g., 832×480 / 864×480), 5–10 s, multiples of 16, Turbo at 6 steps, then RIFE interpolation to 48fps for smoothness (YouTube 5b3Z1i1qB8A demonstrates 4-step + RIFE on 8GB).

---

## B. CLAIMED-UNVERIFIED findings

| Claim | Source | Risk note |
|---|---|---|
| SageAttention + EasyCache ">100% total inference speedup" | xhinker Medium article | Single-author anecdote; no seed/hardware control stated; likely measured vs a badly-configured baseline |
| Spectrum "almost halves generation time, very little quality loss" | larryvrh HF discussion comment | Enthusiast comment, no numbers; author himself disclaims bit-identity; approximation errors may concentrate in audio stream |
| TeaCache-for-H3 "66% / ~3×" | Icyoung README | Measured on GA100 64GB, not representative; "higher than closed-source competitor" framing is marketing |
| "Better than int8" GGUF claims in YouTube titles (AI Late to Class) | YouTube VsYm9EYe560 | Cherry-picked-clip risk high; creator monetization incentive |
| Turbo LoRA "better than LTX 2.3 / Wan 2.2 speed with great quality" | same video | Cross-model comparison without fixed seeds/steps; survivorship bias (failed gens not shown) |
| Tutu NFE 20→8 LoRA quality parity | HF repo, no published metrics | Checkpoint choice (step100/200/300) matters; no third-party comparison found yet |
| Reddit 10-scene Turbo LoRA comparison (1vica3w) | Reddit snippet only | Thread unscrapable; ranking methodology unknown |
| DynTime-sQKV runtime patch (DmitryDB) | awesome index entry | Runtime core patching; fine-tune provenance unclear; verify before use |
| "Near-realtime on 8GB" implied by some thumbnails | various YouTube | No credible source achieves realtime on 8GB Turing; all fast numbers are ≥24GB modern cards |

---

## C. Known regressions / gotchas (cross-cutting)

1. **Audio breaks at 4 steps** with every Turbo LoRA family — separate video/audio flow schedules are the root cause; fix is 6–8 steps or a sampler that schedules audio separately (Larryvrh Turbo sampler; T8 audio node).
2. **Pruned vs full checkpoint mismatch** silently produces garbage/wrong time-conditioning — always match LoRA variant to checkpoint family.
3. **sm_75 fp16 accumulation** = wrong outputs, not errors. Any "fast" flag assuming Ampere must be avoided.
4. **ComfyUI execution cache poisons benchmarks** — identical graph re-submits return instantly; vary seed (tip verified from HF discussion #26).
5. IQ1_S/IQ2-tier quants visibly degrade; Q3_K_XL is the practical floor.

## D. Recommended experiment plan for WuBuMM (Claim→Verify→Risk→Mitigate)

- Baseline: current ComfyUI path, fixed seed set of 5 prompts, log s/step.
- Test matrix: {Q4_K GGUF} × {larryvrh v4_step600_ema @6 steps, lightx2v v1.0 @4/8} × {SageAttention v1 Triton on/off} × {EasyCache on/off}. One variable at a time; vary seeds per run.
- Acceptance: SSIM/VQA-style spot check + manual listen-test of audio per setting before adopting.
- Expectation-setting: target ~60–180 s per 5 s 480p clip initially; realtime likely requires the native C11 engine (block-cache + int8/fp16 kernels + possibly distillation in-engine), not ComfyUI.

## Key sources
- https://github.com/MiniMax-AI/awesome-minimax-h3-integration (updated Aug 21, 2026 — canonical index; VRAM table, Speed section)
- https://comfyui-wiki.com/en/news/2026-08-06-minimax-h3-turbo-lora ; .../2026-08-10-unsloth-minimax-h3-gguf
- https://docs.comfy.org/tutorials/video/minimax/minimax-h3 (official turbo_mode, 8step/4step LoRAs)
- https://github.com/modeltc/lightx2v · https://huggingface.co/lightx2v/Minimax-h3-Turbo
- https://huggingface.co/larryvrh/MiniMax-H3-Turbo-Lora (+ discussions) · draph/... · tutututututu/... · unsloth/MiniMax-H3-GGUF · molbal/MiniMax-H3-GGUF
- https://github.com/thu-ml/SageAttention/issues/162 , /issues/197 (Turing behavior, measured FLOPs)
- https://github.com/xmarre/ComfyUI-Spectrum-MiniMax-H3 · https://github.com/Icyoung/ComfyUI-MiniMaxH3-TeaCache · tl2012tl/TE-Speed-MiniMaxH3
- https://huggingface.co/Comfy-Org/MiniMax-H3/discussions/26 (community benchmarks incl. 5090 datapoints, benchmark-hygiene tip)
