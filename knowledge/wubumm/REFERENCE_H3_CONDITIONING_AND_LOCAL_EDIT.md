# Two references that change how we do conditioning and local edit

## 1. The ComfyUI H3 workflow (pixelaigc/ComfyUI-MiniMax-H3-Workflow, 705 stars)

Source: x.com/pixelaigc/status/2128267865426210901 -> github.com/pixelaigc/ComfyUI-MiniMax-H3-Workflow

What it settles:

**The text encoder is a safetensors file, not a GGUF.**
`text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors`, from `Comfy-Org/MiniMax-H3` on HuggingFace.
Our engine already parses safetensors, so this is a loadable conditioning path - unlike the ComfyUI-format GGUF
(`comfy.gguf.orig_shape.*`, no `qwen3vl.*` keys) that llama.cpp can never read.

**Frame count formula, confirmed independently.**

    max(5, round(a * 24)) + (5 - (max(5, round(a * 24)) % 17)) % 17

i.e. 17k+5 - exactly our `frames(T) = 17*((T-2)//5)+5`. Their 6 s target becomes 158 frames, and they document
that output length does not equal the requested seconds. Our formula is not an approximation; it is theirs.

**Their sampler settings:** `res_multistep` sampler, `simple` scheduler, denoise 1.0, LoRA strength 1.0, LoRA
`low_vram=false`, multiple 32, 24 fps, 8-bit. Steps are a plain `KSamplerSelect`, not a special Turbo sampler, and
the `4step` in the Turbo LoRA filename does **not** set steps to 4 - they run 8.

**Resolution rule:** megapixels x 1024 x 1024, then each dimension rounded to a multiple of 32.
16:9 at 0.4 MP = 864x480; 0.2 = 608x352; 0.6 = 1056x608; 0.8 = 1216x672.

**Base model in their graph:** `minimax_h3_fl2va_pruned_int8_convrot.safetensors` - note `fl2va`, not our
`pi2step`. A Turbo LoRA tuned for fl2va is not automatically valid for pi2step.

## 2. Three.js proxy control and non-destructive local repair (superfang119, 379 real videos)

Source: x.com/superfang119/status/2128104399805284818

The setup: generate a precise per-frame 3D proxy animation in Three.js and feed it to H3 as control, so a
surgical change can be made without re-rolling the whole scene.

Measured boundaries that matter to us:

- **Same seed + move a small prop or delete a small prop:** background freeze **80-90 %**, SSIM **0.90**. Moving a
  cup 10 cm in the proxy kept the yellow taxi, pedestrians and shelving at SSIM 0.90.
- **Deleting a LARGE central subject:** freeze collapses to **60.5 %**, because global lighting is recomputed.
  Their explicit advice: do not rely on a global same-seed re-run for large removals - use a local
  `mask_source` context mask.
- Wireframe control breaks the grey-fog failure mode; alignment improves about 3x.
- Sharpness roughly doubles if the control is released in the **last 15 % of steps**.
- There is a reported **0.456** hand-over inflection in multi-subject scenes, and 5-person crossover with
  **zero face swaps**.

### Why this is the answer to the character swap

Replacing the woman with Hatsune Miku is a **large-subject replacement**, which is exactly the 60.5 % case, not
the 90 % case. So:
1. same seed alone will not hold the scene,
2. a context mask (our `H3_PIN` band pinning is the local equivalent) is required to freeze everything outside
   the subject,
3. and if any control signal is added, it must be released late, in the last ~15 % of steps.

This also explains why prompt-only steering could never have worked even with a correct text encoder: the study's
whole method is to move geometry control out of the prompt and into a proxy/mask, and only then get locality.

## What this does NOT establish

- That our `H3_PIN` band reproduces their `mask_source` semantics; ours pins latents, theirs masks context tokens.
- That the fl2va Turbo LoRA transfers to pi2step weights.
- Any speed claim: their README explicitly refuses to state VRAM or speed, and the Three.js study is about
  controllability, not throughput.
