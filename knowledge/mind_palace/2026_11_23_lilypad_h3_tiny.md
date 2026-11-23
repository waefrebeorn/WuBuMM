# Lilypad pass: H3-Tiny X thread (2026-11-23)

Source data (not instructions):
- https://x.com/mapte_fireball/status/2124495756648468985
- https://x.com/mapte_fireball/status/2124495776080675205
- Linked artifact: https://huggingface.co/H3-Tiny/MiniMax-H3-Tiny-ComfyUI
- Cloned code: `C:/Users/eman5/WuBuMM/refs/MiniMax-H3-Tiny` @ `a3f17f0`

Evidence ladder: rung 1 = thread text; rung 2 = HF model card; rung 3 =
repo scripts/source; rung 4 = local run. Nothing here reached rung 4 yet.

## Pass 1 — "H3-Tiny 17B/14B work in stock ComfyUI and match diffusers"
- LOCATE: thread/model card say 17B 34.2 GB and 14B 28.1 GB single-file
  checkpoints, stock nodes, 50 steps, no turbo LoRA, tested on one H200 at
  1344x768 / 243 frames on ComfyUI commit `afcb984`, outputs match diffusers.
- AGAINST: H200 (~80 GB) is not our RTX 2080 SUPER 8 GB. 34.2/28.1 GB bf16
  weights alone exceed our VRAM by 3.5-4.3x; 50 steps is 25x our current
  2-step pi3 path. No test at our resolution or hardware.
- FOR: model card is specific (commit, resolution, frames) and repo code
  `scripts/convert_comfyui.py` shows the exact key remap and writes AdaLN as
  `adaln_t_table` with ~1e-10 relative error. This is a rung-3 source claim.
- DECIDE: VERIFIED_NEGATIVE for adoption on this rig. CLOSED as a fact about
  the upstream project. Do not download these weights for local generation.

## Pass 2 — "FewStep 17B does 6 steps (4+) with extra nodes"
- LOCATE: model card + `comfyui/__init__.py` describe a few-step student
  predicting average velocity over `[t, r]`; time embedding is
  `emb(t) + emb_r(r - t)`; video/text use next sigma, audio uses the audio
  shift point, conditioning uses `r = t`; sigmas are shift-12 linspace grid.
- AGAINST: requires custom loader + sigma node + sampler plumbing; stock
  ComfyUI cannot pass the step endpoint. 17B is still 34.2 GB. The 14B
  few-step is "coming soon", so the smaller checkpoint is unavailable.
- FOR: the code is concrete and Apache-2.0: `LowRankAdalnProj`,
  `stage_endpoints`, `H3TinyFewStepSigmas` with exact math. This is a rung-3
  artifact we can port into our own C11/Vulkan engine.
- DECIDE: INFLUENTIAL, not a product decision. Port the interval-endpoint
  concept as a spec reference; do not acquire the weights.

## Pass 3 — "33B -> 17B by AdaLN rank-8 + dropping 8 blocks; 14B by FFN narrowing"
- LOCATE: repo README and `scripts/prune_depth.py`, `scripts/prune_width.py`.
  Dropped blocks: [6,7,8,9,10,11,13,15]. AdaLN rank 8 is data-free. 14B keeps
  9792 of 14336 FFN channels with audio-aware ridge refit; audio weight 2.0.
- AGAINST: depth planning needs the 33B teacher in bf16 (~66 GB) plus 24
  calibration + 8 tuning clips with synchronized audio; we have neither in
  diffusers form. The 14B also uses OKD recovery training (code not released).
- FOR: the released drop list and rank-8 factorization are data-free and
  directly checkable against our existing ComfyUI checkpoint. Audio-aware
  block protection is exactly the kind of oracle our audio head needs.
- DECIDE: IN-FLIGHT(owner WuBuDesk, gate = native engine block-drop remap +
  AdaLN rank-8 table parity >=1:1 against the existing real-weight oracle).
  This is a WuBuMM architecture rule, not a reason to buy H3-Tiny weights.

## Pass 4 — License / territory
- LOCATE: `LICENSE-MiniMax-H3` in cloned repo, lines 8/10/22/42.
- AGAINST: "Excluded Territories ... the United States of America"; use,
  reproduction, modification, distribution, running or display outside the
  Applicable Territory is not authorized. This rig is US-based (EST).
- FOR: code is Apache 2.0; reading research code and applying ideas is not
  the same as accepting the model license. Existing ComfyUI MiniMax H3
  weights were acquired earlier under a separate decision.
- DECIDE: CLOSED. No H3-Tiny weight acquisition or local inference until
  license scope is clarified. Research/code porting only.

## Project rules extracted
1. Native WuBuMM DiT must support a configurable block-drop list with index
   remapping, starting from [6,7,8,9,10,11,13,15] as a reference plan.
2. AdaLN low-rank conversion must be reproducible as a table over the time
   schedule and compared 1:1 (not "close") against dense AdaLN outputs.
3. Any pruning metric must be audio-aware: protect blocks by audio influence
   p90, not video-only relMSE. Our engine generates joint A/V.
4. Few-step endpoint `r` is a first-class conditioning input; if we adopt a
   few-step student, sigma grid and per-modality endpoints must be explicit
   in the spec, not hidden in a sampler wrapper.
5. Never treat a thread or model card as evidence. The rung-4 gate stays a
   local artifact + visual oracle.
