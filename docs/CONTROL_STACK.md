# WuBuMM control / reference / transfer stack

Research date 2026-11-29. Companion to OPTIMIZATION_STACK.md. Each entry states the **mechanism** so
we rebuild it in C11, not just the model name. "This is how you make anything" = these are the
conditioning paths; a generator without them can only make what you can describe.

## 0. The four families (do not conflate them)

| family | conditions on | what it controls | typical size |
|---|---|---|---|
| Spatial control (ControlNet / T2I-Adapter) | a *map* (edge, depth, pose, seg) | **layout / structure** | 77M (adapter) to 1.2B (SDXL CN) |
| Appearance reference (IP-Adapter, Redux) | a reference *image* | **look / style** — not layout | tens of MB + CLIP-V |
| Identity (FaceID, InstantID, PuLID) | a face photo | **who** it is | medium + ArcFace |
| In-context editing (Kontext, FLUX.2 ref-latent, VACE) | image/video tokens | **edit / transfer / motion** | full model family |

## 1. Spatial control — mechanism

- **ControlNet**: a trainable copy of the encoder half, conditioned on the map, connected back with
  **zero-initialised convolutions** (zero-conv), injected as *additive residuals* into the frozen
  base at matching depths. Trained; expensive in VRAM because the copy runs every step.
- **T2I-Adapter**: no encoder copy — a small (77M, ~158 MB) side network producing multi-scale feature
  maps, added to the UNet. ~3x faster and ~93% smaller than ControlNet, 70–80% of the control
  strength.
- **DiT control (FLUX-style)**: not additive skips — control is injected via **cross-attention** into
  the double-stream blocks. This is why SD ControlNets cannot be reused on FLUX.
- **Union models**: one checkpoint covering canny/softedge/depth/pose/gray(±tile/inpaint), selected by
  a **control-mode token or explicit type input**. Shakker FLUX Union Pro 2.0 = 3.98 GB; InstantX
  Union = 7 modes, 6.6 GB.
- **Multi-condition**: combine with strengths, e.g. pose 0.9 + depth 0.5 (pose owns posture, depth
  grounds the scene); canny 0.8 + seg 0.6; depth 0.7 + softedge 0.4. Cross-ControlNet (ICLR 2026)
  fuses conditions training-free, including on FLUX.

**Preprocessors we must own** (all cheap, no big model needed except depth/pose):
canny, HED/softedge, lineart, MLSD, depth (Depth-Anything-V2 / DepthFM), pose (DWPose / OpenPose),
seg (ADE20K), normal-bae, tile, inpaint-mask, shuffle.

## 2. Appearance reference — mechanism

- **IP-Adapter**: CLIP-Vision image embedding → small projection MLP → becomes extra **K/V** in a
  *decoupled* cross-attention, mixed with the text cross-attention by a learned scalar. Training-free
  at use; transfers look, never layout.
- **FLUX.1 Redux**: single image → **sigCLIP** vision embedding as a separate `style_model`.
- **FLUX.2 / Kontext reference-latent (the important one)**: the reference is **VAE-encoded into
  latent tokens and concatenated onto the target's image-token sequence**:
  `seq = [x_t ; y1_tokens ; y2_tokens ; ...]`, with **factorised 3D RoPE** where the *time* axis is
  repurposed as a **reference index** (target `t=0`, ref1 `t=1`, ref2 `t=2`…). Joint attention lets
  all tokens interact; **reference tokens are discarded after the final block** so only target tokens
  reach the decoder. Because it conditions in latent space at VAE resolution, it carries eye geometry,
  skin texture, garment material and typography that a CLIP embedding blurs. FLUX.2 accepts ~10
  references; Kontext handles one well, two acceptably.
- Practical trick in the wild: concat several references into one wide composite, VAE-encode once,
  feed a single reference-latent node.

## 3. Identity — mechanism

- **IP-Adapter FaceID**: InsightFace **ArcFace 512-d** embedding → projection → cross-attention.
  Plus V2 also encodes via CLIP-Vision and concatenates ("who" + "what it looks like").
- **InstantID**: FaceID-style identity branch **plus** five face keypoints (eye centres, nose tip,
  mouth corners) rendered as a KPS image and fed to a **dedicated ControlNet**. The keypoint stream is
  what produces its identity accuracy and also why it **locks pose** (can fight your composition).
- **PuLID**: ArcFace (identity) + CLIP-Vision (context) through a multi-stream encoder, aligned by a
  contrastive loss on (same-ID, different-style) pairs, injected through a Lightning T2I-Adapter path.
  Flux-native; best identity under heavy stylisation; least bleed into pose/composition.
- Scoring identity is always **ArcFace cosine similarity on the output**, not a vibe check.

## 4. Transfer / video-to-video — mechanism (VACE)

VACE (arXiv 2503.07598, Apache-2.0) unifies R2V, V2V restyle, masked inpainting, outpainting and
extension in one DiT:

1. **Reactive / Inactive split**: `V*M` = pixels to modify (guided by depth/pose/flow/scribble),
   `V*(1-M)` = pixels to preserve. Both plus the mask are projected into the 3D-causal-VAE token space.
2. **Reference images are prepended along the temporal dimension** of the token sequence.
3. **Context Adapter**: separate transformer blocks process those tokens and inject hints into the
   frozen DiT via **zero-initialised projections** scaled by a user `context_scale`:
   `x_i = DiTBlock_i(x_{i-1}) + alpha * W_proj_i * h_i`.
4. **The control video decides what transfers** — pose video → pose; depth video → dynamics/volume;
   grey 127 → inpaint region. The reference supplies style/identity, not motion.
5. Can force a reference to appear at a specific frame number; prompt must name the injected subject.

Streaming caveat: bidirectional attention over the full sequence is incompatible with causal/streaming
inference; the fix is to move reference frames onto a **parallel conditioning path** and reuse hints
per chunk.

## 5. What WuBuMM needs, in order

1. **`wubu_control` injection layer** — one API: `hints = control_encode(map)`, then
   `x_i += scale * zero_init_proj_i(hints)` at named blocks. Works for both UNet-style add and
   DiT cross-attention, chosen by a flag. This one abstraction covers ControlNet, T2I-Adapter, Union
   and VACE's Context Adapter.
2. **Reference-latent concat + RoPE index offset** — we already have verified RoPE (H3 transformer at
   1e-7); this is a modest extension: extend the token sequence, offset the temporal rope index per
   reference, drop reference tokens after the last block. Unlocks Kontext/FLUX.2-class multi-reference.
3. **Preprocessors** — canny, HED, depth, pose first; they are small, testable, and unlock every
   spatial workflow.
4. **ArcFace** (InsightFace-compatible) — ~few M params; needed for FaceID/PuLID/InstantID and for
   *scoring* identity consistency objectively.
5. **VCU (reactive/inactive/mask) latent path** — the V2V/transfer primitive; also gives inpainting
   and outpainting for free.
6. Union-style **mode token** so one checkpoint serves many control types.

## 6. Rules

- Control strength is a first-class, logged parameter — never a hidden default.
- Any control path ships with a picture-level acceptance test: does the output follow the map?
- Identity work is scored with ArcFace cosine on outputs, not by looking at it.
- Do not claim "reference" when the mechanism is a CLIP embedding; they are different products with
  visibly different fidelity (Kontext-class carries texture, IP-Adapter-class carries mood).
