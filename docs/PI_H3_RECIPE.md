# pi-H3 recipe in C11 — what is now implemented and verified

Two pieces of the pi-H3 few-step recipe were Python-only until now. Both are C11 modules with
reference gates; nothing here is a stub, and no constant was chosen by taste.

## 1. Flow-matching Euler sampler — `src/h3vk2_sched.{h,c}`

Reference: `lakonlab/models/diffusions/schedulers/flow_euler_ode.py` (pulled from
`Lakonik/LakonLab@main`, 197 lines). The earlier 404 was a wrong path prefix (`src/`); the real
package is `lakonlab/models/diffusions/schedulers/`.

Exact behaviour ported:
- `set_timesteps`: `np.linspace(max_raw_t, tail, nsteps, dtype=np.float32)` where
  `tail = (max_raw_t - min_raw_t) * fss / (nsteps - 1 + fss) + min_raw_t`, then
  `sigmas = shift * s / (1 + (shift - 1) * s)` in float32, then `sigmas = cat([sigmas, 0])`.
- `step`: `prediction_type='u'` → `derivative = model_output`; `dt = sigma[i+1] - sigma[i]`;
  `prev = sample + derivative * dt`, float32 (`use_fp64=False` in the released configs).
- `terminal_sigma` is unset in the pi-H3 configs, so the stretch branch is deliberately not
  implemented — it would be dead code, not coverage.

Released pi-H3 schedule values (from `Lakonik/pi-H3` model card):
`num_train_timesteps=1`, video `shift=12.0`, audio `shift=3.0`,
`max_raw_t = 0.93 (2 steps) / 0.96 (4 steps)`, `final_step_size_scale=0.6`.

Gate `build/sched_parity.exe` vs `code/Sana/gen_sched_ref.py` (torch, same expressions):

| case | sigma ladder rel_L2 | cos | trajectory rel_L2 (4096 elems, full N steps) |
|---|---|---|---|
| pi4_video (4 steps, shift 12, max_raw_t 0.96) | 3.324e-08 | 1.000000000 | 1.062e-07 |
| pi2_video (2 steps, shift 12, max_raw_t 0.93) | 4.523e-08 | 1.000000000 | 9.803e-08 |
| pi4_audio (4 steps, shift 3) | **0.000e+00** | 1.000000000 | **0.000e+00** |

The audio case is bit-exact; the video cases differ by ≤6e-8 on the ladder, which is the float32
rounding of the shift expression, not a different formula (the ladder is monotone and the terminal
sigma is exactly 0 in all three).

## 2. DWD pixel head — `src/h3vk2_dwd.{h,c}`

See `docs/DWD_PORT.md`. Both the default and the first-frame path are gated at cos `1.000000000`
(rel_L2 7.58e-08 / 7.87e-08).

The model card states the division of labour plainly: *"the VAE only encodes the keyframes, the DWD
head decodes the pixels"* — so on the pi-H3 path the video VAE decoder runs only for conditioning,
never for output.

## 3. What is still Python-only
- `quantize_frozen_linears` (the FP8 W8A8 pass, which excludes `lora`, `norm_out`, `proj_out`,
  `dwd_linear_head`) — our INT8 path is ConvRot, not FP8; the exclusion list matters either way.
- Sol-Attn sparse attention from block 2 (`MiniMaxH3SolAttnProcessor`, `set_attention_backend('short')`
  for the short prefix query rows). Our VSA kernels exist but are not wired to that backend.
- Adapter loading (`load_lakonlab_adapter`) — the C loader applies LoRA deltas with an
  adapter-derived rank, but has not yet been run against a shipped `pi_h3_{2,4}step_dwd_adapter`.

## 4. What the shipped adapters actually contain (inspected, not assumed)

`Lakonik/pi-H3` ships `pi_h3_{2,4}step_dwd_adapter` (3.81 GB) and
`..._int8_convrot.safetensors` (2.19 GB). Reading the safetensors header of the INT8 file gives:

- **544 tensors**: `blocks.46..49` (the last four transformer blocks) + the whole
  `dwd_pixel_refiner.*` head. It is a **partition replacement, not a LoRA** — which is why the
  adapter is gigabytes. Our LoRA path is orthogonal to this file.
- dtypes: **44 I8 + 44 U8 + 44 F32 scales** (attn/ff weights, ConvRot INT8, per-output-channel
  F32 `weight_scale`) and **412 F16** (embeddings, norms, small projections).
- `dwd_head_config` in both configs: `pixel_patch_size [4,32,32]`, `first_frame_pixel_patch_size
  [1,32,32]`, `first_frame_period 5`, `linear_head false`, `pixel_refiner.type "SolH3DWDHead"`.

**So the shipped DWD head is `SolH3DWDHead`, not the `ConvRefiner` I ported first.** The ConvRefiner
port stays (it is the generic `DWDHeadMixin` variant and is verified), but it is not the checkpoint
the pi-H3 adapters carry. Measured head geometry from the tensor shapes:

| tensor | shape | meaning |
|---|---|---|
| `feature_expand.weight` | [8192, 5376] | DIM 2048 x 2x2 Sol tokens, from hidden 5376 |
| `blocks.N.attn.to_qkv.weight` | I8 + scale [6144, 1] | 3 x 2048, 32 heads x 64 |
| `blocks.N.ff.w1.weight` | I8 + scale [16384, 1] | 2 x 8192 SwiGLU gate/up |
| `blocks.N.ff.w2.weight` | I8 + scale [2048, 1] in 8192 | SwiGLU down |
| `register_tokens` | [1, 4, 2048] | NUM_REGISTER_TOKENS 4 (+1 zero class token) |
| `proj_out.weight` | [3072, 2048] | 3 x 4 x 16 x 16 |
| `first_frame_proj_out.weight` | [768, 2048] | 3 x 1 x 16 x 16 (FRAMES_TO_TRIM 3) |

Sol decoder constants (`sol_h3/model.py`): `NUM_HEADS 32`, `HEAD_DIM 64`, `DIM 2048`, `FFN_MULT 4`,
`NUM_LAYERS 24` (head uses the last 8), `NORM_EPS 1e-5`, `ROPE_THETA 100`, `ROPE_DIM 48`,
`WINDOW 16`, `BLOCK 5`, `T_SHIFT 2`, `TIME_NORM 5`, `PATCH 16`, `PATCH_T 4`, `OUT_CH 3`.

## 5. Sol head port, slice 1 — rotary embedding (`src/h3vk2_sol_rope.{h,c}`)

Exact `_rope` / `_rotate_` port at the real geometry (32 heads x 64, ROPE_DIM 48). Gate
`build/sol_rope_parity.exe` vs `code/Sana/gen_sol_rope.py`:

| case | cos/sin table rel_L2 | rotation rel_L2 (12,582,912 values) |
|---|---|---|
| even layer (s=0, st=0) | 1.529e-08 / 1.882e-08 | 1.821e-08 |
| odd layer (s=8, st=2) | 1.508e-08 / 1.961e-08 | 1.820e-08 |

Both cos `1.000000000`. Next slices: window/global row machinery (`_partition`, `_window_rows`,
`_global_rows`), then `SolH3Block`, then `decode` + `_project_pixels`.

## 6. Sol head port, slice 2 — window/global rows (`src/h3vk2_sol_rows.{h,c}`)

`_padded()` returns True on any device without FlashAttention, and sm_75 has none, so the masked-SDPA
row layout is the path this card actually executes. The C module builds those indices arithmetically
(padded grid, window order (batch, time window, row, col), slot order (t, y, x)) instead of reshaping
tensors — the mapping is the reference's, the allocation is not.

Gate `build/sol_rows_parity.exe` calls the reference's own `_partition` / `_window_rows` /
`_global_rows` and demands **exact integer equality**:

| case | grid | shift | q_rows | key_rows | key_valid | output_rows | glob_rows | glob_valid |
|---|---|---|---|---|---|---|---|---|
| small_even | T7 H32 W32 | 0,0 | 0 | 0 | 0 | 0 | 0 | 0 |
| small_odd | T7 H32 W32 | 8,2 | 0 | 0 | 0 | 0 | 0 | 0 |
| prod_even | T17 H48 W48 | 0,0 | 0 | 0 | 0 | 0 | 0 | 0 |
| prod_odd | T17 H48 W48 | 8,2 | 0 | 0 | 0 | 0 | 0 | 0 |

(mismatch counts; 0 = exact). Two real bugs were caught by the gate and fixed: the key-row stride is
`L + 2S` while the query stride is `L` (I first used one stride for both), and masked slots must hold
**0** — the reference `masked_fill(~valid, 0)`s them, so writing a row index into a masked slot is wrong
even though it is never read.

## 7. Sol head port, slice 3 — one decoder layer (`src/h3vk2_sol_block.{h,c}`)

Port of `SolH3Block` + `_attention` on the padded branch: one RMSNorm/qkv for the unified row space
(tokens then globals), `norm_q`/`norm_k` over `dh`, rope on token rows only, global attention (S queries
per native block over that block's rows + its globals, masked), window attention (every padded slot is a
query, key mask removes padding and the duplicate global group), gather back through `output_rows`, then
the two residual add-and-scale steps and the SwiGLU FFN applied to tokens and globals with shared weights.

Dimension-generic (`dim`, `heads`, `dh`, `ffn`) so it is gated at 256 = 4x64 and then run at the
checkpoint's 2048 = 32x64. `dh` must stay 64 because the rotary table is defined on HEAD_DIM 64 / ROPE_DIM 48.

Gate `build/sol_block_parity.exe` against `code/Sana/gen_sol_block.py`, which instantiates the real
`SolH3Block`, scales the module constants down (so the gate runs in seconds), forces `_padded` True and
replaces the attention processor with torch's own masked SDPA — the attention math is torch's, not mine.

| stage | even (s0 st0) | odd (s8 st2) |
|---|---|---|
| n1 | 6.777e-08 | 6.630e-08 |
| qkv | 1.475e-07 | 1.395e-07 |
| q after norm_q+rope | 1.586e-07 | 1.549e-07 |
| window output o | 1.124e-07 | 1.092e-07 |
| global output og | 1.072e-07 | 1.230e-07 |
| tokens after attn residual | 6.308e-09 | 6.360e-09 |
| final tokens y | 7.252e-09 | 7.195e-09 |
| final globals yg | 6.460e-09 | 6.844e-09 |

(rel_L2, cos 1.000000000 on every stage, tolerance 2e-6 per the adjudication above.)

## 8. Sol head port, slice 4 — the whole head (`src/h3vk2_sol_head.{h,c}`)

`SolH3DWDHead.forward` + `decode` + `_project_pixels`: `feature_expand` with the
`(t,h,w,eh,ew,dim) -> (t,h*eh,w*ew,dim)` reorder, the register set (4 registers + a zero class token
broadcast to `ceil(t/5)` native blocks), the decoder layers with alternating shift parity
(`shifted = (block_index_base + i) & 1`, base = 24 - nblocks), the final affine LayerNorm, and the two
projections — `first_frame_proj_out` (1 frame) and `proj_out` (4 frames) per latent, with Sol's
`FRAMES_TO_TRIM = 3` rule per 5-latent chunk.

That rule is why a decode of `t` latents yields `1 + 4(t-1)` frames inside each 5-chunk: 17 frames for 5
latents, 56 for 17 (3 chunks of 17 plus a 2-latent tail of 5).

Gate `build/sol_head_parity.exe` against `code/Sana/gen_sol_head.py`, which instantiates the real
`SolH3DWDHead` (in_channels 64, num_layers 2, 32x32 source patches -> 2x2 expansion) with module constants
scaled to 256 = 4x64, `_padded` forced True and torch's masked SDPA:

| quantity | result |
|---|---|
| frames produced | 17 / 17 |
| pixels rel_L2 | **1.699e-07** |
| pixels cos | **1.000000000** |
| max_abs | 1.192e-07 |
| values compared | 3,342,336 |

The frame counter was written wrong first (it accumulated inside the chunk loop *and* restarted from the
chunk start, double-counting); the gate's frame-count assertion is what makes that class of bug visible,
so it is part of the pass condition rather than a print.
