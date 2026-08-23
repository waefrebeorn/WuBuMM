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
- B1 [P0][L→S] **UNBLOCKED 2026-08-22: Music3 Turbo LoRA exists** —
  guillaume127/MiniMax-Music-3-Turbo-FP8: 8-step distill LoRA, downloaded to
  `D:/1aivoice/WuBuMM/models/MiniMax-Music3/turbo_lora/`. Path A (ggml engine):
  fold LoRA delta into F16 DiT weights → drop 16 steps → 8. Path B (ComfyUI):
  FP8 stack + LoRA@0.85 + SageAttention. Expected wall ~50s → ~30s for 30s audio.
- B2 [P1][S] **Shorter CHUNK_FRAMES test** — start DiT earlier; window-1 stall is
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
