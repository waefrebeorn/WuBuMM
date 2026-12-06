# Code as Pixels in WuBuMM (H3)

Source: Du et al., *Code as Pixels: Language Model Programs for Better Image Diffusion*
(USC PSI Lab / Brown / Rice / Cornell / TRI, Dec 2026) —
<https://hongyang-du.github.io/code_as_pixels/>

Training-free. A coding agent edits **pixels**; a frozen flow model re-denoises only the
edited region. The paper reports GEditBench v2 Elo 1095.0 (Nano-Banana 1090.1) for editing,
and large T2I gains (FLUX GenEval 67.79 → 80.87).

## The sampler (their equation, verbatim)

```
v = (1 - λ) * v_tar + λ * (v_tar - v_src + v_lin)
v_tar = v_θ(x, target prompt)
v_src = v_θ(x_src, source prompt)
v_lin = ε - z_src              # noise minus source latent: the straight-line path
```

- `λ = 0` → **SDEdit**: denoise from the target prompt alone; shapes and materials may change.
- `λ = 1` → **FlowEdit**: anchor the velocity to the source image; fine detail is preserved.
- Any λ in between, chosen **per edit**. The paper's examples run λ = 0.02 (keep the photo,
  change a background) up to λ = 1.00 (redraw as an oil painting).

Two entry modes:

1. **T2I steering.** Run to step *k*, decode the *one-step clean latent estimate*
   `x0 = x - σ·v` (not the noisy latent), let the agent edit those pixels with code, re-encode
   the **masked region** to step *k′ < k*, resume denoising from *k′*. Their example: inspect
   step 34, rewind to step 30.
2. **Image editing.** Edit the source photo directly, encode + noise the masked region to
   step *k′*, denoise. Example: noise to step 17 of ~50.

## What this engine already has

| Piece | Where | Status |
|---|---|---|
| Velocity prediction per step | `h3vk2_safetensors_v2.c` step loop (~:3081) | working, bit-identical |
| σ schedule (pi-Flow shift 12, `max_raw_t`, `final_step_size_scale`) | ~:2765–2830 | working |
| Frame-0 anchor pinning each step | `ANCHOR:` block, ~:3075 | working — this *is* a partial-trajectory re-entry |
| VAE encode/decode, 1:1 to reference | verified, tile cos 0.999992 | working |
| Second prompt in one run | not yet | **missing** |
| λ blend of two velocity fields | not yet | **missing** |
| Pixel edit hook mid-trajectory | not yet | **missing** (decode exists, the hook does not) |

## Honest constraint: which adapter

pi-H3 is **distilled to 2 or 4 steps**. With 2 steps there is exactly one interior point
(k=1) and one rewind target (k′=0), so the agent gets a single, very coarse steering moment.
The feature is worth building against the **4-step DWD adapter**, where k ∈ {1,2,3} gives a
real trajectory to fork. Do not advertise this on the 2-step model.

## Work plan

Step 1 — **x0 preview dump.** `H3_X0_STEP=k` writes `x0 = x - σ_k·v_k` as raw f32 (+ a PNG
via the existing decode path) after step k. No sampling change; this alone lets an external
agent inspect mid-trajectory state. Cheapest useful milestone.

Step 2 — **resume at k′.** `H3_RESUME_STEP=k'` + `H3_RESUME_LATENT=file` seeds the loop at
index k′ instead of 0 and loads the latent from disk. The anchor code already proves
mid-loop latent injection works.

Step 3 — **λ blend.** `H3_LAMBDA=λ` with `H3_SRC_PROMPT=…` runs the model twice per step
(target and source prompt) and blends the two velocities exactly as the equation above.
Cost: 2× forward per step — acceptable at 4 steps, not at 50.

Step 4 — **pixel edit hook.** `H3_EDIT_PNG` + `H3_EDIT_MASK`: decode the masked region,
overwrite it from the edited PNG, re-encode, re-noise to σ_{k′}, resume. Needs the VAE
encoder wired into the sampler loop; the decoder is already there.

## Verification

- Step 1 gate: `x0` from step k, decoded, must equal the pixel result of denoising from k to 0
  in the same run (same bytes), because both are the same trajectory read at different points.
- Step 3 gate: λ=0 must reproduce the plain target-prompt run bit-for-bit; λ=1 with
  `src_prompt == target prompt` and `x_src == x` must also reproduce it (v_src = v_tar,
  v_lin = ε − z_src; check the algebra before trusting that identity).
- A blend that cannot fail is not a gate: test λ=0.5 against both endpoints and require it to
  land strictly between them (cos to each < 1.0, distance to each > 0).
