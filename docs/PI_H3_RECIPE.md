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
