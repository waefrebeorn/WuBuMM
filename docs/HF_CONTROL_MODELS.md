# Control / reference / transfer: live model landscape (HF + X)

Pulled 2026-11-29 from the HuggingFace API (`sort=downloads`, live counts) and X practitioner posts.
Companion to CONTROL_STACK.md (mechanisms) and OPTIMIZATION_STACK.md (speed). Numbers are what the
API returned, not blog claims.

## 1. Spatial control — what is actually being downloaded

| model | downloads | likes | notes |
|---|---|---|---|
| Shakker-Labs/FLUX.1-dev-ControlNet-Union-Pro-2.0 | 29,299 | 471 | the FLUX default; canny/softedge/depth/pose/gray |
| Shakker-Labs/FLUX.1-dev-ControlNet-Union-Pro | 12,530 | 634 | predecessor, still cited |
| InstantX/FLUX.1-dev-Controlnet-Union | 9,468 | 490 | 7 modes incl. tile/blur/lq |
| ABDALLALSWAITI/FLUX.1-dev-ControlNet-Union-Pro-2.0-fp8 | 4,699 | 59 | fp8 for low VRAM |
| Shakker-Labs/FLUX.1-dev-ControlNet-Depth | 2,300 | 87 | single-modality |
| XLabs-AI/flux-controlnet-depth-v3 | 1,923 | 118 | XLabs v3 set |
| alibaba-pai/Z-Image-Turbo-Fun-Controlnet-Union-2.1 | 143,040 | 477 | fastest-growing control family |
| alibaba-pai/Z-Image-Turbo-Fun-Controlnet-Union | 69,469 | 392 | v1 |

**Most important for us:** X reports an **Alibaba MiniMax H3 Fun ControlNet Union V2.0** covering
canny, depth, monocular depth, HED, MLSD, DWPose, scribble, bounding-box layout and grayscale. We
already run H3 natively, so this is the control path that fits our existing engine with no new
backbone.

## 2. Reference / in-context editing

| model | downloads | likes |
|---|---|---|
| Comfy-Org/Flux-2-Klein-4B | 1,637,994 | 138 |
| Comfy-Org/Flux-2-Dev | 1,272,540 | 381 |
| Comfy-Org/Flux-2-Klein-9B | 787,965 | 270 |
| black-forest-labs/FLUX.2-klein-4b-fp8 | 651,413 | 105 |
| Comfy-Org/Flux-1-Kontext-Dev | 229,422 | 203 |
| black-forest-labs/FLUX.1-Kontext-dev | 146,654 | 2,994 |
| QuantStack/FLUX.1-Kontext-dev-GGUF | 110,855 | 167 |
| Comfy-Org/Qwen-Image-Edit | 1,965,028 | 533 |
| lightx2v/Qwen-Image-Edit-2511-Lightning | 916,305 | 553 |
| unsloth/Qwen-Image-Edit-2511-GGUF | 1,096,166 | 666 |

Qwen-Image-Edit is the single most-downloaded editing model — worth a serious look as a second
editing path beside FLUX.2 reference-latent.

## 3. Identity

| model | downloads | likes |
|---|---|---|
| h94/IP-Adapter-FaceID | 253,195 | 1,927 |
| InstantX/InstantID | 92,638 | 897 |
| Kwai-Kolors/Kolors-IP-Adapter-FaceID-Plus | 976 | 65 |

## 4. Transfer / V2V (VACE)

| model | downloads | likes |
|---|---|---|
| alibaba-pai/Wan2.2-VACE-Fun-A14B | 389,457 | 131 |
| Wan-AI/Wan2.1-VACE-14B | 115,107 | 525 |
| QuantStack/Wan2.1_14B_VACE-GGUF | 112,754 | 249 |
| Wan-AI/Wan2.1-VACE-1.3B | 44,741 | 163 |

## 5. What practitioners on X actually do (recipes, not theory)

**H3 video recipe that reached a final cut** (RTX 4070 12 GB, 3h42m for six segments):
MiniMax H3 **Ref2VA INT8** + separate **Turbo8 LoRA** strength 1.0; Euler/simple, CFG 1, seed 42;
SelfLift 544x960 4 steps -> 1088x1920 4 steps; crop 1080x1920; **SDPose + Union ControlNet 2.0**
strength 1.0 with **end 0.49**; **latent continuation** + a local identity pass. Reported failures:
sharper face but wrong identity, duplicate edges, transparent hands at occlusion, brightness drift
accumulating over long clips.

**Real-time VACE** (adapted to autoregressive/streaming): depth, pose, optical flow, scribble, edge
maps; first-frame animation, last-frame lead-in, keyframe interpolation; inpainting with static or
dynamic masks; stacking depth + LoRA + references. ~**20 fps at 368x640 on a 5090 with 1.3B**, ~28 fps
for i2v. **14B does not fit on a 5090 with VACE.** Reference-to-video works but is weaker than batch.

**Wan 2.2 Fun Control**: needs a control video (pose estimate, depth map, or plain video) **plus** a
reference image for style. Hard **121-frame limit** — long clips get cut and show style jumps at the
seams (the accepted workaround is splitting, then smoothing).

**VACE as a seam repairer** (recurring trick): keep the first and last frames of a clip, erase the
middle, let VACE regenerate the gap respecting motion. Also used as a final smoothing pass to stitch
a loop's end to its start, because a V2V pass otherwise makes them diverge.

**Regional control by token splitting**: a FLUX.2 Klein enhancer that divides conditioning tokens into
front/mid/end sections to give regional prompt control — relevant to our RoPE-index scheme.

## 6. Implications for WuBuMM (ordered)

1. **H3 Fun ControlNet Union V2.0 is the first target** — same backbone we already verified, so the
   only new machinery is the control encoder + zero-init injection + preprocessors.
2. **Preprocessors are on the critical path** for every one of these: canny, HED, MLSD, DWPose,
   depth (monocular too), scribble, layout/bbox.
3. **VCU (reactive/inactive/mask) is the highest-leverage primitive**: V2V, inpainting, outpainting,
   and seam-smoothing all fall out of it. The X recipes show seam repair alone justifies it.
4. **Frame budget matters**: 121-frame limit and 14B-not-fitting-on-5090 are constraints to design
   around, not marketing lines — our chunking/continuation design must assume them.
5. **Control end-step matters** (`end 0.49`, not just strength): release control late in denoising or
   it fights the model. Our control API needs both `strength` and `end` per conditioner.
6. **Identity must be scored** (ArcFace) — the X post shows "sharper face, wrong identity" as a real
   failure mode that eyeballing misses.
