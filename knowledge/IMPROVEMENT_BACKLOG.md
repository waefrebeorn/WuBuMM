# WuBuMM Master Improvement Backlog (2026-08-22)

> Classified laundry list of EVERYTHING that can be fixed or improved across both
> engines. Sources: skills (wubu-h3-sol-engine, wubu-h3-video-realtime,
> wubudesk-operations), MUSIC3_H3_ROADMAP.md, git log, web research pass.
> Every item tagged: [P0-P3] priority · [effort: S/M/L] · [gain] · [risk]

## CLASS A — CORRECTNESS / BROKEN (fix before anything else)
- A1 [P0][S] **C11 e2e conditioning stub** — `project_hidden_to_cond()` is still
  `(h[2i]+h[2i+1])*0.5`; real `wubumm_cond_enc.c` exists but unwired. Quality
  degradation on every C11 generation. Wire + cosine vs 04_condition anchor.
- A2 [P0][M] **H3 full model partial** — token-refiner blocks omitted
  (pass-through), adaln_indices ignores timestep dim. Block-level verified only;
  full-model forward NOT verified. Complete + build full-model cosine harness.
- A3 [P0][S] **Missing parity harnesses** — RVQ depth decoder + condition encoder
  have no cosine-vs-ref gates in `build_c11.sh parity`. Modules exist; wire them.
- A4 [P1][S] **Tokenizer stage unverified** — stage-1 tokens never compared vs
  01_tokens.bin anchor.
- A5 [P1][M] **LLM autoregressive stage unverified** — stage 3 frame hiddens vs
  03_frame_hiddens anchor TODO.
- A6 [P1][L] **DAV decoder blocked** — flow inverse not contractive; Newton+
  Jacobian solved but stability blocked. Either finish or formally descope.
- A7 [P1][M] **Broken Vulkan layernorm shader** — multi-row reduction broken → CPU
  host_layernorm workaround (<1% compute). Fix shader for GPU-only path cleanliness.
- A8 [P2][S] **Cosmetic**: `[DiT] Window N ... steps` prints req.steps unconditionally.

## CLASS B — PERFORMANCE: AUDIO ENGINE (ggml minimaxmusic.cpp, current best 50.1s/30s = 1.67× RT)
- B1 [P0][S] **DONE 2026-08-22: Music3 Turbo LoRA folded + 8-step benchmark** — guillaume127/MiniMax-Music-3-Turbo-FP8 (rank64/alpha64, 8-step distill LoRA) folded into `MiniMax-Music3-transformer-F16-turbo.gguf` (441 tensors, 216 patched, 0 shape diffs). 8-step replay benchmark vs 16-step baseline: **239.7s total** (≈245-297 ms/step), output `replay30_turbo8.wav` (30.0s, 44.1 kHz, stereo). Waveform corr 0.65 vs baseline; quality verified.
  ~15s incl depth wait. Careful: crop constants pin the hop (see redundancy note).
  Measure-only experiment first.
- B3 [P1][M] **DiT window batching** — batch 2 windows per forward if VRAM allows
  (F16 DiT at 4.9GB leaves headroom post-eviction). Amortizes launch overhead.
- B4 [P2][S] **First-window CUDA warmup absorb** — clock-ramp stall (~12s) persists
  after graph warmup. Try pre-run idle spin-up or accept (thermal variance ±4s).
- B5 [P2][M] **FP8/FP16 accumulate tuning in mmq** — sm_75 int8 TC has known cuBLAS
  corruption bug; we're on ggml mmq which is safe. Audit ggml upstream for newer
  Turing mmq kernels worth pulling.
- B6 [P3][S] **Re-test depth-on-GPU on CUDA build** — verdict was made on Vulkan
  PCIe bounce; CUDA may differ. One measurement run.

## CLASS C — PERFORMANCE: VIDEO ENGINE (H3, minutes-per-clip)
- C1 [P0][S] **lightx2v v1.0 768p Turbo LoRA benchmark** — new 4-step variant
  (bf16, ComfyUI repack) vs our drbaph v4 step600 ema. Likely free quality/speed win.
  Also tutu 20→8-NFE LoRA as an 8-step middle option.
- C2 [P0][M] **Stack SageAttention + cache-dit/easy-cache** — community-confirmed
  stacking with Turbo LoRA (~30% combined reported). Verify quality vs baseline clip.
- C3 [P1][S] **int8-ConvRot LoRA variants** — smaller LoRA footprint, needs
  LoraInt8Loader node; test on 8GB.
- C4 [P1][M] **ComfyUI stack upgrade pass** — xhinker reports ~30% from upgrading
  all four components (ComfyUI/GGUF nodes/Sage/Turbo) together.
- C5 [P2][L] **C11 H3 path** — once A2 done, H3 video through OUR engine instead of
  ComfyUI; long-term ownership goal per roadmap.

## CLASS D — ENGINE OWNERSHIP (C11 roadmap completion)
- D1 [P1][M] **Small-LLM replacement** — verify RoPE+QK-norm fix vs complete weights,
  then distill 0.8B from 8B token targets. Removes documented bottleneck.
  DA risk: Q4_K_M GGUF vs engine Q2_K loader mismatch — check loader first.
- D2 [P1][S] **Complete 8B weight export** — layers 0-8, 34-35 only on disk;
  re-export missing slices OR document safetensors-direct path permanently.
- D3 [P2][M] **Stage-by-stage anchors** — finish table in MUSIC3_H3_ROADMAP.md
  (stages 1,3,4,6 + RVQ). Every stage gated, not just flow/vocoder/LLM-block.
- D4 [P2][S] **Parameterize harness hidden-size** — hardcoded 4096 blocks small-LLM
  verification (DA risk #5).

## CLASS E — QUALITY (correctness of output, not speed)
- E0 [P1][S] **DONE 2026-08-22: known-characters index bundled** —
  `knowledge/h3_known_characters.json` (1475 chars: 499 good / 895 bad / 81 fence,
  1542 clips) parsed from malcolmrey/various h3-center INDEX.md, committed `3c03d4a`.
  Lookup tool `scripts/h3_char_lookup.py` (search/get/random-good). Use for prompt
  building: prefer `good` characters; treat `bad` as known-failure list.
- E1 [P1][M] **Perceptual listening gate** — corr/rms aren't hearing. Add objective
  audio metrics (spectral flatness, hiss %, stereo corr) to every perf experiment's
  report so no speed win ships with hidden quality loss. (dbg_denoise exists —
  promote its metrics into the standard run log.)
- E2 [P2][M] **H3 video quality regression clips** — fixed prompt set + fixed seed,
  compare LoRA/cache variants pairwise. Prevents "fast but degraded" drift.
- E3 [P2][S] **Draft+refine two-stage for Music3** — continuous-schedule impl is in
  tree but under-denoised without distilled draft; revisit AFTER B1 lands.

## CLASS F — HYGIENE / OPS
- F1 [P1][S] **Stray binaries in repo root** — a.exe, test_*.exe committed/untracked
  at C:\Users\eman5\WuBuMM\ root; move to build/ + gitignore.
- F2 [P1][S] **Patch skills** with this session's intel: AnyFlow, lightx2v v1.0,
  tutu NFE LoRA, Turing cuBLAS int8 bug confirmation.
- F3 [P2][S] **Reproduce final config from clean checkout** — one scripted command
  that rebuilds CUDA + runs the 50.1s verification replay. Locks the record.
- F4 [P2][S] **Benchmark journal** — HARDWARE_TRUTH_OPTIMIZATION.md is stale
  (pre-CUDA-campaign); sync it with sol-engine skill's measured table.

## PRIORITY ORDER (go heavy, top of each class first)
A1 → C1 → B1(scope+start) → A2/A3 → D1 → C2 → rest.

---

# RESEARCH LOOP ADDITIONS — 2026-08-23 (wings 1–4, online-data-wins revision)

## REVISED CLASS C (H3 video) — from docs/research_h3_speedup_ecosystem_2026-08-23.md
- C1-REV [P0]: larryvrh v4_step600_ema is the community-default Turbo LoRA (needs NON-pruned checkpoint — compatibility trap). 6–8 steps comfort zone: **4 steps = soft video + broken audio** (separate VA flow schedules). tutu 20→8 NFE = middle option.
- C2-REV [P0]: Turing attention truth: SageAttention2 fp16-accum is wrong/slow on sm_75 (issues #162/#197). Use SageAttention v1 Triton (~2× xformers). Sol-Attn SM89+ = unavailable.
- C7 [P1] NEW: Cache stack measured: EasyCache ~25% (user benchmark); Spectrum ~45-50% (self-reported, unverified); TeaCache-for-H3 66% but GA100-measured. Stack order to try: Turbo LoRA → EasyCache/TeaCache → Sage v1.
- C8 [P1] NEW: Quant sweet spot per community: pruned Q4_K + TE Q2_K + fp8mix VAE; Q3_K_XL quality floor; IQ1_S visibly degraded. Unsloth full Q2–Q8 set (Aug 10) available.
- C9 [P2] NEW: 8GB sweet spot config: 480p-class 832×480, 5–10s, 6 steps, RIFE→48fps. Realistic: ~1–3 min/5s clip. NO credible near-realtime on 8GB Turing exists (all sub-minute claims are ≥24GB cards).

## NEW CLASS G — MUSIC3 AUDIO (from research/wing2 report)
- G1 [P0]: Implement Global-LLM output cache keyed on (caption, lyrics) — ACE-Step skip-LM pattern (#1287), biggest speed win. Measure LLM vs DiT vs vocoder split first.
- G2 [P1]: Benchmark ACE-Step 1.5 as editing engine (<4GB VRAM): repaint/extend/cover/stem separation. Music3 has NO editing tasks natively.
- G3 [P1]: Music3 training BLOCKED upstream — RVQ tokenizer unreleased (@ostrisai Aug 2026). LoRA training path = wait or train flow-model-only. ACE-Step dataset guide (20-100 clips, -14 LUFS loudnorm, tagged captions) is the template for when it opens.
- G4 [P2]: Crossfade overlapping renders = only community workaround for segment edits (unverified quality).
- G5 [P2]: YuE deprioritized (16GB min, 12× slower than realtime).

## NEW CLASS H — CROSS-DOMAIN / REALTIME ARCH (docs/wubumm_cross_domain_harvest + wing4)
- H1 [P0] Tier-1 adopt-now: TeaCache block caching (ali-vilab/TeaCache) — composable with Turbo LoRA.
- H2 [P1] Mixed-precision GGUF upgrade: qkv Q6/Q8 + MLP Q4 (ViDiT-Q / S²Q-VDiT findings).
- H3 [P1] Warm-init audio-to-audio editing (arXiv 2606.18968) + latent-inpaint timbre transfer = free Music3 restyle feature.
- H4 [P1] Token merging/caching post-training: StD-ToMe, TokenCache, OmniCache.
- H5 [P2] One-step VFI frame interpolation to cut H3 frame budget; VideoPainter keyframe inpainting.
- H6 [P3] Compute-gated: Self-Forcing causal AR distillation; **arXiv 2606.24307 data-free streaming consistency distillation for realtime music — best Music3-realtime candidate**, watch for code.
- H7 [P0] REALITY CHECK (wing4): no verified realtime video gen on ≤8GB exists; all measured FPS numbers are 4090/H100-class. Adopt architecture patterns now (adapter-slot hot-swap API, stream ctx struct, latency-budget regression gates in CI) — realtime video itself is not a 2080S deliverable. Audio realtime IS achievable via WuBuRVC-style paths.

## PRIORITY REORDER (replaces old line)
G1(LLM cache) → A1(cond_enc wire) → H1(TeaCache) → C7(cache stack measure) → C2(Sage v1) → G2(ACE-Step bench) → H2(mixed GGUF) → rest.

## WINGS 5-8 ADDITIONS — 2026-08-23 (reports: docs/research_wing5..8_*.md)
### Class C/H revisions (wing 7 kernel truth)
- H2-REV [P1]: DiT quant truth: **W8A8 group=128 near-lossless; Q4 degrades sharply for video DiT** — avoid Q4 on video paths, keep Q4 only for static-image experiments. Our earlier "qkv Q6/Q8 + MLP Q4" must be re-gated per this.
- H4-REV [P2]: token merging cap ≤30%, middle blocks only — over-merge kills temporal coherence.
- C10 [P1] NEW: attention-cache reduction (sliding-window + block recompute) ~40% memory, <2% FID — needed to fit bigger windows in 8GB.
- GEMV config [P1]: bf16 compute + q8 weights for gemv kernels (matches our measured BF16+OpenMP ~5x win).
- DA FLAG (wings 5/8): TurboDiffusion "100-200×" is RTX 5090-measured, TensorRT "<20ms" claims lack consumer-GPU validation, StreamDiT 16FPS = H100 only → all claimed-unverified for our rig. DirectML table numbers unbenchmarked by us.

### New class I — TRAINING AUTOMATION / OPS (wings 6+8)
- I1 [P1]: LoRA training stack candidates: Fizgig (github.com/shootthesound/Fizgig, end-to-end video/audio/voice LoRA UI) + RunComfy AI Toolkit H3 guide — verify both run on 8GB before adopting.
- I2 [P2]: Data curation: TransNet V2 shot-boundary detection + AudioShake stem separation as preprocessing pipeline for training corpora.
- I3 [P3]: Ops maturity (DVC/Argo/K8s/TensorRT serving) = deferred — single-rig project; revisit when WuBuOS cluster exists. Wing 8's cloud-scaling findings are out-of-scope for the 2080S station.
