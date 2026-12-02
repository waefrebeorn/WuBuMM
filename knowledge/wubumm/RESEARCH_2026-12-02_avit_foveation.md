# aViT (Active Vision Transformers) — what it is, what actually transfers to WuBuMM

Source: arXiv:2611.39952 (29 Nov 2026), Fry, Kim, Lewandowski, Taher, Dudek, Kelly, Davison
(Imperial + Manchester). Code: `github.com/nmjfry/active-vision-transformers`. Tweet:
@smallfry_n 2127871716156219517 ("multiple fixation points … accumulate information into a memory
(canvas) which is updated with every observation").

## Mechanism (numbers from the paper, not the thread)

- **Foveated tokenisation.** A glimpse is a square field of side **1280 px** around a fixation,
  tiled by **172 boxes in 5 levels**, sides **16 px at the fixation → 128 px at the field edge**.
  Every box is average-pooled to **16×16 px**, so every token has the same width regardless of the
  area it covers; the fovea is read at native resolution. Boxes outside the frame are dropped.
- **Sequence length.** On a 720 px frame a glimpse keeps **~97 tokens** (43–121 by fixation),
  against **2,025 patches** for whole-frame DINOv3. Encoder cost **17.8 GFLOPs per glimpse vs 499**
  for the full frame — **28× cheaper** (≈21× including the canvas update). Self-attention is 2 % of
  encoder FLOPs vs 30 %, so glimpse cost is near-linear in tokens.
- **Multiple fixations** are combined into a single tiling and share their coarse tokens, so cost
  grows slower than K.
- **Canvas memory.** A persistent spatial memory. Per glimpse the encoder's tokens *read* from the
  canvas, pass through **two transformer layers**, and are *written back*. Dense features (depth,
  segmentation) can be read out at any time. Adapting DINOv3 needs **22 GPU-hours** of fine-tuning.
- **Result.** Competitive with full ViT-B/L encoders at up to **10× less compute**; VGGT-Omega's
  encoder at **37 fps on an iPhone 13**.

## What transfers to WuBuMM — and what does not

**Does not transfer:** aViT is a *trained* encoder architecture (distillation fine-tune of a frozen
ViT). H3 is a fixed diffusion transformer with a fixed token grid and rope ids tied to that grid. We
cannot re-tokenise H3 at inference and expect parity; any foveation inside H3 would be a new model,
not a kernel.

**Does transfer, concretely:**

1. **Token budget as a policy, not a constant.** Our takes currently pick a uniform latent grid
   (7×16×28 = 1764 video patches, or 7×24×42 = 1764 at 672×384). aViT's argument is that most of
   that budget buys periphery. For our *own* future models (and for any encoder we build for
   WUBUOS/vision), the STT-style 5-level box pyramid is a ready-made tokeniser whose boxes are all
   pooled to one patch size — that is what makes a variable-resolution tiling a single sequence.
2. **Canvas memory as the long-context mechanism.** H3's self-attention is O(N²) in tokens, and our
   ceiling is sequence length, not FLOPs per token. A canvas (persistent scene-wide latent, updated
   by asymmetric read/write cross-attention) replaces attention over all past frames with a fixed
   cost per chunk. For our chunked takes (22-frame chunks with 4-token temporal overlaps) the
   canvas is the principled version of the overlap trick: carry state across chunks instead of
   re-reading overlapped frames.
3. **Policy = free compute.** The fixation policy is external to the model, so "where to look" can
   come from a prompt, a tracker, or a saliency map. For us that is a *scheduler*: choose the tile
   centres of the VAE decode and the sampling grid per take, without touching weights.

**Verdict:** nothing here is a drop-in for H3 parity work; item 2 is the idea worth designing
against for long video, item 1 is a tokeniser design for models we train. Not a dependency, not a
port. Recorded so the idea is not re-researched from scratch.
