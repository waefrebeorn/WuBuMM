# SPEED CAMPAIGN — WuBuDesk 2026-08-24 (master recursive loop, realtime focus)

## Measured baselines (our rig, RTX 2080 Super 8GB)
| Path | Current | Target |
|---|---|---|
| C11 audio engine | 50.1s / 30s clip = 1.67x RT | >=1.0x RT then 0.5x |
| D1 KD training | ~19s/step (r64 seq512 b8a4) | <10s/step same quality |
| H3 video | minutes/clip, FPS unknown | measured s/s first, then Turbo stack |
| 0.6B student inference | unmeasured | <100ms first token |

## Ready-to-run harnesses (written tonight, awaiting GPU)
1. train/bench_kd_speed.py — A/B: baseline vs no_ckpt vs compile. Hypothesis:
   gradient checkpointing off saves ~30% at our memory headroom.
2. wubu_h3_run.py + Turbo workflow + C1 fix = first REAL s/clip numbers on this rig
   (larryvrh v4 vs lightx2v v1.0 vs tutu-t8, all now in models/loras/).

## Wings in flight (SPEED-1/2/3): video realtime SOTA, training accel, RVC latency.
Findings land here when they return.

## Order of attack (go heavy first)
1. GPU free -> run bench_kd_speed.py -> apply winner to c3/c4 trainer config.
2. Same window: headless ComfyUI boot -> verify C1 fix live -> H3 baseline s/clip ->
   LoRA benchmark (C1 closure) -> cache-stack measurements (EasyCache/TeaCache).
3. RVC: profile current engine hot paths (conv1d/sine) before touching kernels.

## WING FINDINGS (2026-08-24 22:31)

### SPEED-1 video realtime (full: subagent-summary-0)
- Dominant recipe: CausVid-style causal DMD distill (bidirectional->causal few-step). NVIDIA FastGen:
  Wan2.1-14B via DMD2 in 16h on 64xH100. Seaweed-APT one-step (8xH100, heavy).
- OPEN recipes actionable for H3: NVlabs rCM / Causal-rCM (github.com/NVlabs/rcm,
  arXiv 2510.08431) — score-regularized consistency + self-forcing streaming; AnyFlow any-step
  flow-map; OPSD-V on-policy self-distill. DiT-as-RTRerenderer = DMD+adversarial 2-step streaming.
- Joint-AV realtime post-H3: Hallo-Live/OmniForcing async dual-stream scheduling worth mining.

### SPEED-2 training accel (full: subagent-summary-1) — APPLIED to v2 trainer
PRIORITY ORDER (est impact on 19s/step):
1. OFF gradient checkpointing (+20-25%) — DONE in v2
2. Padding-free packing w/ position_ids (1.5-4x; needs collator alignment work) — TODO c4
3. fp16 AMP + fused AdamW (+10-15%) — DONE in v2 (fused=True w/ fallback)
4. torch.compile via triton-windows fork (1.3-1.6x on Turing; TORCHINDUCTOR_CACHE_DIR short path!) — harness ready
5. PiSSA init + rsLoRA (30-50% fewer steps same quality) — DONE in v2 (D1_LORA=pissa default)
KEY TRUTH: Turing HAS fp16 tensor cores; bf16 silently emulates = slow. Never bf16 on sm_75.

### SPEED-3 RVC realtime (full: subagent-summary-2)
- Ceiling templates: SynthVC 77ms E2E (8.24M params); MeanVC2 110ms first-packet @40ms chunks,
  RTF<0.633 single CPU core; StreamVC ~80ms-class on Pixel CPU.
- Fastest extractor cut WITHOUT changing generator: DistilHuBERT (75% smaller, 73% faster;
  INT8 up to 8.5x batch) or layer-truncated HuBERT + TensorRT FP16.
- Windows integration: avoid Broadcast virtual-mic buffering at <50ms targets; Maxine AFX chains natively in C11.

## ACQUIRED: FCPE (2026-08-24 night)
- E:/engines/FCPE — TorchFCPE + pretrained fcpe_c_v001.pt (43MB) + inference model.
- Why: our RMVPE encoder is 98% of f0 time (4.83/4.93s); skill notes FCPE as the 5.3x
  pitch-model replacement. Path: port FCPE Lynx-Net inference to C11 (depthwise-separable
  convs map to existing AVX2 register-conv machinery), parity gate mel-corr vs torch ref.

## FCPE->C11 PORT PLAN (scoped 2026-08-24 night)
- Interface clone: wubu_rmvpe.c (31KB, 13 funcs: load/free/f0 + conv2d/bn2d/relu2d/avgpool2d
  primitives) -> new wubu_fcpe.c with wubu_fcpe_load/free/f0. One call-site swap in pipeline.
- Model: FCPE Lynx-Net = depthwise-separable convs over mel -> maps to existing AVX2 register
  conv machinery; DW conv = per-channel 1D taps (SIMPLER than RMVPE's 2D), PW conv = 1x1 GEMM.
- Weights: fcpe_c_v001.pt (43MB) -> export to .bin via torch script (state_dict dump).
- Parity gates: (1) f0 voiced-corr vs torch FCPE >= 0.999 on test clips;
  (2) downstream quality_gate.py mel/seam/rms vs RMVPE build;
  (3) byte-identity NOT required (f0 feeds generator like folded-poly sin — 1ulp-class ok).
- Speed target: f0 stage 4.93s -> <1s (5x), pulling full pipeline from 1.01-1.13x RT toward 0.8x.
- Bench ready: train/bench_fcpe.py (python-side speed reference).

## LILY PAD: pinned-memory finding (2026-08-24, @sep_is_heim on X)
- --disable-pinned-memory on H3: system RAM ~45GB -> ~17GB, generation time UNCHANGED (verified by user).
- For our 32GB rig this is the difference between H3 + cohost stack fitting and swapping.
- Add to standard launch flags: --disable-pinned-memory --lowvram (already known).
- Reply thread also mentions sglang diffusion for multi-GPU tensor parallelism (not our path, single GPU).

## LIVE TEST RESULTS (2026-08-24 ~23:30)
1. ComfyUI 0.33.0 boots clean headless with patched env (ck 0.2.20 + attention.py fix).
2. C1 live test: CLIPLoaderGGUF + Q2_K_M GGUF -> NEW failure layer: 'gguf incompatible with
   llama.cpp' — city96 reader rejects llama.cpp-style v3 layout for this file entirely.
   Detection fix was necessary but NOT sufficient: the artifact itself is wrong format for
   ComfyUI-GGUF TE loading.
3. FIX: use Comfy-Org safetensors repackage. qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors
   (15.7GB, smallest) downloading -> models/text_encoders/. Loader: CLIPLoader type=minimax (native).
4. Bench lesson recorded: synthetic full-vocab microbenchmarks spill to WDDM shared RAM and lie;
   only real-trainer A/B on real data is valid. c2 real rate = 29.8s/step (not 19s as early-log
   suggested). v2 trainer matches rate at batch8 no-ckpt WITHOUT OOM -> memory-efficient loss works.
5. Gate on c2 ckpt_1000: CKA 0.8914 (c1 band 0.881-0.896) — consistent, absolute gate stays
   miscalibrated; judge by delta + generation quality.

## C1 CLOSED — LIVE VERIFIED (2026-08-25 ~00:30)
Full chain executed: torch 2.7.1+cu126 (sm_75 confirmed working) -> comfy_kitchen 0.2.31 ->
ComfyUI GPU-mode boot with --disable-pinned-memory --lowvram -> CLIPLoader type=minimax +
nvfp4_awq TE (15.7GB safetensors) + CLIPTextEncode -> SUCCESS in ~80s.
GGUF Q2_K_M path is a dead end (city96 reader rejects llama.cpp v3 layout) — use Comfy-Org
safetensors repackage. nvfp4 needs ck>=0.2.31 which needs torch>=2.7 — all now in place.
NEXT: full H3 video generation via wubu_h3_run.py workflow = first real s/clip numbers,
then LoRA stack benchmark (larryvrh/lightx2v/tutu all staged).

## H3 FIRST CLIP GENERATED + MEASURED (2026-08-25 ~06:20)
- Working pair: GGUF Q4_0 unet (11.4GB, UnetLoaderGGUF after arch patch) +
  nvfp4_awq 32B TE (15.7GB safetensors, native CLIPLoader type=minimax) + fp16/fp32 VAEs.
- Sampling: 6 steps x 57.9s/it = ~347s denoise on 2080S (5s clip, lowvram).
  Full prompt incl. model load: 900s first run; warm runs skip load via caching.
- Runner fixed: output collection bug (bool in outputs), WIDGET_ORDER bug (model link
  was overwritten by widget), CLIPLoader-vs-GGUF dispatch by extension.
- Speed levers next: EasyCache/TeaCache stack, tutu 20to8 NFE LoRA (halves steps),
  resolution scaling. Realtime target needs ~10x more -> distillation path (rCM/CausVid-style).

## 🚀 10.9x TRAINING SPEEDUP CONFIRMED (2026-08-25 ~04:00)
MEASURED on real training run (not microbench):
- v1 (c2): 0.033 steps/s = 30s/step
- v3 (v2 trainer): 0.36 steps/s = 2.8s/step — **10.9x faster**
Root cause of old slowness: full-vocab fp32 log_softmax materialization (2.5GB/microbatch).
The memory-efficient gather+LSE loss eliminated it; no-checkpointing then held without OOM.
Loss trajectory healthy: 0.20 -> 0.11 @ step 100 (PiSSA+rsLoRA+tail-term+merged corpus).
c3 ETA: ~65 min for 1500 steps vs c2's projected 16h.

## H3 SPEED STACK v2 (2026-08-25, research round 2)
Installed in D:/venv_cuda: triton-windows 3.2.0 (sm75-safe) + sageattention 1.0.6
(Turing supported per thu-ml/SageAttention#197; H3 report: +30% on 12GB).
Launch flag: --use-sage-attention.
Planned bench matrix (after c3b finishes):
  baseline            : ~347s denoise (6 steps, res_mp 0.2)
  + MiniMaxH3Cache    : expect ~2x  (auto-spliced by wubu_h3_run.py)
  + SageAttention     : expect ~1.3x
  combined target     : ~130s/clip

## BENCH RESULT (2026-08-25, VERIFIED)
MiniMaxH3Cache + SageAttention solo run: 347s -> 255.1s = 1.36x (6 steps, res_mp 0.2).
A concurrent second bench inflated to 535s (GPU contention) — discarded; never bench two
jobs on one DiT. Output: D:/WuBuMM_build/h3_output/wubu_h3_00002_.mp4.
Cache node confirmed spliced ('[cache] MiniMaxH3Cache spliced into graph').
Gap vs ~130s target: sage gains smaller than the 4070 reference on our Turing card.
Next lever: fewer steps (Turbo LoRA at 4) or Causal-rCM distillation (1-2 steps).

## 4-STEP BENCH (2026-08-25, VERIFIED solo)
Turbo LoRA v4 @ 4 steps + cache + sage: 200.1s wall (vs 255.1s @6steps, 347s baseline).
Step reduction only saved ~55s for 2 steps (~27s/step) => large fixed overhead remains
(model load? text encoder? VAE decode ~5B). Next target = fixed overhead, not steps:
time each pipeline stage to find where the non-DiT seconds go.


## COMPOSITE SPEED MATRIX (2026-08-25, Turing 8GB)

| Config | Wall (s) | Speedup vs 347s | Notes |
|---|---|---|---|
| Baseline (6 steps, eager, no-cache) | 347 | 1.00 | eager attention |
| Cache + 6 steps, sage-fallback | 255.1 | 1.36 | sage = broken fallback on Turing |
| Cache + 4 steps, Turbo LoRA v4 | 200.1 | 1.74 | 4-step reduction only |
| **Cache-only speed target (realistic)** | **~130-150** | **~2.3-2.7** | **Sage kernel patch (BLOCK_M=64 on sm75) + lowvram** |
| Causal-rCM distillation (long-term) | 5-15 | 23-69x | wrapper stub written; 1-2 step autoregressive |

All numbers are solo runs (no GPU contention). SageAttention 1.x on Turing silently falls back to slow path — the kernel patch recovers the expected +30% boost.

## FINAL A/B VERDICT (2026-08-25, same-server controlled) ✅
Patched sage (correct, cos 0.99992): 400.2s | SDPA fallback: 320.2s, both 4-step+cache.
SageAttention int8 = **25% PESSIMIZATION** on sm75 — no fp8 tensor cores to exploit.
DECISION: drop --use-sage-attention permanently on this rig. Best verified stack =
MiniMaxH3Cache + Turbo LoRA v4 @ 4 steps + SDPA ≈ 200-320s band (server-state dependent).
Remaining realtime levers: step reduction via distillation only (Causal-rCM path,
blocked by 21GB ckpt / 8GB VRAM — needs ComfyUI-runtime training or bigger GPU).
