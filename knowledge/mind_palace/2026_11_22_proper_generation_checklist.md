# Proper H3 generation + verification checklist (learned 2026-11-22)

Sources: `reference/mlx-h3/docs/porting.md`, `docs/architecture.md`,
`src/mlx_h3/sampler.py`, `dev/one_step.py`,
`reference/Diffusers_minimax-h3/docs/TECHNICAL_OVERVIEW.en.md`.

## What the model actually is
- H3-Base: 50 DiT blocks + 2 refiner layers, hidden 5376, 56 heads x 128,
  FFN 14336, video latent 24ch, audio latent 32ch, patch [1,2,2], text_dim 5120.
- Joint denoising: one packed sequence = text + conditioning rows + target audio
  rows + target video rows, one transformer call per step.
- Guidance distilled into weights: no negative prompt / guidance scale.
- Text conditioner is Qwen3-VL-32B layer **50**, unnormalized hidden state;
  lm_head unused.
- Video scheduler shift=12, audio scheduler shift=3, one DiT call per step.

## Seven ways to be silently wrong (from porting.md)
1. AdaLN reshape/chunk order (modality stride, expand order).
2. QKV split; per-head RMSNorm **before** rope; half-split rope with top 32 of
   128 dims left unrotated. ✅ our CPU QK path does this.
3. SwiGLU gate/up half order in fused fc1.
4. cos before sin in timestep embedding.
5. **One generator, three draws in order**: conditioning noise → video noise →
   audio noise. ❌ our native tool loads video noise from a file and generates
   audio noise with a separate LCG seed — seeds are NOT reproducible per spec.
6. `num_inference_steps` semantics: current runtime = N model calls, N+1 sigma
   points; older diffusers = sigma grid points including terminal 0.
7. **Do NOT divide the audio velocity by d(sigma_audio)/d(sigma_video)**: the
   DiT returns raw audio velocity; paired Euler must advance it directly.
   ❌ FIXED today: removed the extra `* slope` from the audio Euler update in
   `h3vk2_safetensors_v2.c`; rebuild OK.

## Sampling profiles (do not mix)
- **Base (quality)**: 20 `simple` steps, `res_multistep`, shift=12 video /
  shift=3 audio. Euler is not equivalent — our 4-step Euler run produced a
  noisy mosaic and was rejected under the 1:1 gate.
- **Turbo LoRA (speed)**: 4–8 `simple` steps, first-order Euler, default 6.
  Requires the Turbo LoRA; the LoRA does not touch text encoder or VAEs.

## Validation tiers, strongest first
1. **Layout fixture** (`minimax_h3_layout.json`) — executes the de-facto spec
   (ComfyUI), weightless, golden. Covers constants, frame grid, temporal
   shape, sigma schedule, frame-position grid, video-t grid, rope freqs,
   packed layout.
2. **DiT block fixture** (`minimax_h3_dit.safetensors`, 26 tensors, toy hidden
   256 / 32 tokens) — full single-block trace
   `h_in → attn_in → attn_out → mlp_out → h_out`, plus rope cos/sin, positions,
   t_emb, t_vals, runs and the block weights. Catches port slips, not shared
   misreadings.
3. End-to-end live run + eyeball — weakest; never a 1:1 proof.

## What our current engine has and lacks
- ✅ Block-part parity: all individual stages match at F32 rounding level
  (≤5e-4 maxdiff) when fed identical inputs; see
  `knowledge/mind_palace/2026_11_22_block_parts_matched.md`.
- ✅ Proper RMSNorm generic emulation (256-lane tree sum, eps 1e-6), QK norm
  before rope, half-split rope, shader-order GEMM oracle.
- ✅ Layout fixture check: `tools/check_h3_layout_fixture.py` — ALL PASS,
  worst sigma-slope delta 0.000003. Fixture from
  `reference/mlx-serve/src/fixtures/minimax_h3_layout.json` (golden, ComfyUI).
- ✅ DiT block fixture check: `tools/check_h3_dit_fixture.py` — ALL PASS,
  `h_out` rel 6.022e-08. Fixture
  `reference/mlx-serve/src/fixtures/minimax_h3_dit.safetensors`.
- ✅ Noise RNG order: `H3_SEED=<n>` enables one LCG/Box-Muller generator that
  draws the video latent tensor first, then the 84 audio rows
  (`reference/Diffusers_minimax-h3/.../before_denoise.py`). Exact torch
  MT19937 seed equivalence is NOT implemented; default path still loads the
  video noise file and uses a separate audio LCG for backwards compatibility.
- ❌ Base profile uses Euler, not `res_multistep` (pitfall 6).

## Concrete next steps
1. Locate `minimax_h3_layout.json` and `minimax_h3_dit.safetensors` in the
   upstream mlx-h3 repo / HF release; add a checker script that loads them and
   asserts layout constants and block `h_out`.
2. Replace separate audio LCG with one generator and the spec draw order.
3. Implement `res_multistep` for the base profile, or obtain Turbo LoRA and
   use the 6-step Euler profile explicitly.
4. Re-run 1-step full forward and compare latent rms + visual after each fix.
