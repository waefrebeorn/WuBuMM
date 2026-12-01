# MiniMax-H3 community recipes (Dec 2026) — ConvRot INT8, fused turbo, style LoRA

Verified 2026-12-01 from primary sources. Everything below is quoted from the artifact or its source code;
nothing here is inferred from a filename.

## 1. ConvRot INT8 / W8A8 — the scheme that fits our 8 GB Turing card

Source: `Comfy-Org/comfy-quants` → `src/comfy_quants/formats/convrot.py` and
`docs/formats/int8_tensorwise.md`; paper *ConvRot: Rotation-Based Plug-and-Play 4-bit Quantization for
Diffusion Transformers* (arXiv 2512.03673).

**What ConvRot is (from the docstring, not guessed):** group-wise **regular**-Hadamard rotation of each
weight row block, so channel outliers spread across the int8 grid instead of clipping.

- Regular H4 (note: **no all-ones column**) =
  `[[1,1,1,-1],[1,1,-1,1],[1,-1,1,1],[-1,1,1,1]]`; larger sizes are Kronecker powers of H4, normalized by
  `1/sqrt(size)`. Size must be a **power of four** (4, 16, 64, 256 …). `CONVROT_GROUP_SIZE = 256`.
- Weight (offline): `W_rot = (W.view(out, in/gs, gs) @ H.T).reshape(out, in)`
- Activation (online): `x_rot = (x.view(..., in/gs, gs) @ H).reshape(...)`
- Scale: **per output channel**, `scale = clamp(w.abs().amax(dim=-1,keepdim=True).float()/127, min=1e-30)`,
  fp32 shape `[out, 1]`; `q = round(w / scale).clamp(-128,127).to(int8)`, division at the weight dtype.
- Checkpoint format `int8_tensorwise` (ComfyUI ≥ 0.27). Marker JSON:
  `{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256}`.
  Side tensors only: `<layer>.weight` (int8), `<layer>.weight_scale` (fp32 `[out,1]`), `<layer>.comfy_quant`.
  No input scale; bias stays unquantized.
- **W8A8**: activations are dynamically row-quantized (and rotated) inside the kernel at runtime.
- **Hardware: SM ≥ 7.5.** Turing (our RTX 2080 SUPER, sm_75) is supported and uses INT8 IMMA — it is *not*
  Blackwell-gated like MXFP8/NVFP4.

**What this means for WuBuMM.** Our current INT8 path stores weights int8 but dequantizes to fp32 and runs an
fp32 GEMM, so it never touches IMMA — that is why INT8 residency measured net-negative on 8 GB: we paid the
conversion and got no tensor-core throughput. ConvRot W8A8 is the missing half: with the rotation folded into
the weights offline and the activation rotated+row-quantized online, the GEMM becomes `int8 × int8 → int32`
on IMMA (sm_75), and the accuracy loss that made plain per-channel INT8 unacceptable goes away because the
rotation removes the outliers *before* quantization.

Scope of quantization actually used by the H3 community checkpoints: **only the four heavy Linears per
block** (`qkv_proj`, `out_proj`, `fc1`, `fc2`), everything else BF16/F32. 50 blocks in the pruned `fl2va`
transformer.

**Caveat (measured, from the format doc):** comfy-kitchen 0.2.12–0.2.14 divide in fp32 rather than at weight
dtype, differing by at most ±1 int8 code; scales are identical. Only ≥ 0.2.15 reproduces the artifact
bit-exactly.

## 2. H3 fused turbo INT8 recipe and timings

Source: `MATLOWAI/minimax-h3-fused-turbo-int8-convrot` model card, `8a8dffa`.

- One 21 GB single-file checkpoint: pruned `fl2va` transformer with a **rank-1024 SVD of the
  (`ref2va` − `fl2va`) weight delta** fused in, so one partition serves first/last-frame *and* reference
  conditioning.
- LoRAs merged before quantization: lightx2v FL2VA Turbo 8-step v1.0 at 1.0 (rank-24 resize) and Mystic v2.0
  at 0.7. One quantisation pass after the merge — not a quantised base with float deltas patched on.
- Timings, 1152×640 × 243 frames (10 s), SLA sparse attention, RTX PRO 6000 96 GB, all resident:

  | steps | wall |
  |---|---|
  | 4 | 76 s |
  | 6 | 80 s |
  | 8 | 103 s |
  | 25 | 292 s |

- "4 + 4 de-rope" (jerk oracle → time smear → seeded V2V → pass 2) ≈ 374 s cold and only spends steps on
  flagged frames.
- Merging beats live-LoRA stacking for memory: ComfyUI keeps an unpatch backup of every patched weight, so
  200 patched layers on a 21 GB model costs another ~21 GB (68.9 GB peak live vs 47.8 GB baked, same wall
  time).

**Transferable:** bake LoRAs into weights before quantizing; quantize the merged model once; per-block scope
of four linears; the timing ladder is our scaling reference for a 96 GB card → 8 GB card.

## 3. H3 Style-Transfer LoRA (Ashmotv)

Source: `Ashmotv/H3-Style-Transfer-LoRA` model card.

- Ref2VA LoRA: give a style reference (image or video) + a plain content prompt → new video in that style,
  not the reference's subject.
- Files/strengths: DS-1080 (DiffSynth, rank 16) at **1.0**; v1.1-1600 (AI-Toolkit, rank 4) at **1.25–1.6**
  alone, or **0.75** when stacked with DS-1080.
- Prompt format (must match training): `Styl3_transf3r, Use <Picture 1> as the exact style reference.` then
  `integrated_multimodal_description: [Shot 1] <shot type> captures <subject + action + environment>.
  <motion>. The camera <camera move>.` Adding a few style keywords in the prompt helps.
- "Fewer steps weaken the style" (8 steps weaker than 28). Settings used: 28 steps, `res_multistep`/`beta`,
  672×384 × 73 frames, `ref_image_size: match`.
- Merge math for the experimental rank-concatenations: `B = [B_ds | B_v11]`, `A = [w_ds·A_ds ; w_v11·A_v11]`
  with per-layer weights; `balanced` = equal energy per layer; `latetame2` = DS 1.0/v1.1 0.5 in blocks 0–16,
  DS 0.6/v1.1 0.9 in 17–49. The two LoRAs are near-orthogonal per layer (cos ≈ 0), which is why plain rank
  concatenation works.
- Training: 420 image pairs + 40 video pairs (×3), pairs share style but differ in subject/setting, captions
  describe content only. DS recipe: rank 16, AdamW, lr 1e-4, ≤768² images, video 672×384×73, **audio loss
  weight 0**, 1080 steps ≈ 10 s/step on H100.
- Block-band note (community, Banodoco): H3 blocks 0–19 associate with motion; image-only LoRAs are often
  trained on blocks 20–49 to preserve motion.

## 4. Character / face replacement (post-processing references)

Source: @cocktailpeanut, 2026-11-30.

- **FaceFusion** — fastest face-only swap into an existing video.
- **Maestro / WanGP with ViggleAnimate** — swaps the whole character, more control than face-only.
- Both distributed through Pinokio.

Recorded as *reference implementations*, not as dependencies: WuBuDesk builds rather than links where it can,
but knowing the two-tier split (face-only vs full-character) is the useful part for MV post.

## 5. What does NOT transfer

- The 21 GB single-file and 96 GB residency figures: we run 8 GB, so the residency/offload strategy must be
  ours (r2x staging + per-block INT8) — the *quantization format* transfers, the *fit* does not.
- SLA sparse attention and DyRoPE are ComfyUI node features; nothing about them is published here beyond
  names, so nothing is claimed about them.
- The de-rope two-pass needs a jerk oracle implementation that is not published in these cards.

## 6. Multi-shot face restoration pipeline (reference design)

Source: @sunbaolong_2001, 2026-12-01 (ComfyUI workflow, RunningHub cloud-ready).

Problem it states: traditional video face fixes assume a continuous single take. On a cut from a wide
shot to a close-up, fixed crops fail — distant faces stay blurry while close-ups overflow the box.

Stages, in their order:

1. **PySceneDetect** splits the video at cuts and loops the rest per shot.
2. **Dynamic adaptive canvas** — each face gets its own ~1 MP canvas sized to that face, so a tiny distant
   face and a tight close-up both land at high pixel density instead of sharing one crop geometry.
3. **SAM 3.1 tracking** for identity across occlusion and rapid head turns.
4. **Unified character sheet** — every cut references the same 4-angle facial sheet, which is their answer
   to identity drift across cuts.
5. **Two-stage polish**: H3 latent inpainting first, then VOSR2 for micro-detail.

**What transfers to WuBuMM.** Stages 1, 2 and 4 are plain geometry and bookkeeping, so they belong in our
pipeline rather than in a dependency: per-shot cut detection, a per-face canvas whose resolution is derived
from measured face area, and one shared identity reference reused by every shot. Stage 5's first half is
our own H3 engine — latent inpainting is exactly what a mask-conditioned H3 pass gives us. VOSR2 is a
third-party upscaler and is not something we have implemented.

**What is only a claim.** The post reports qualitative results (rapid costume morphs, train interior cuts,
rooftop street dance) with no metrics, and the workflow itself is in the comments/cloud workspace, so no
step of it has been reproduced here.

## 7. pi-H3: 2-4 steps and no VAE decoder (Stanford) — primary source

Verified from `Lakonik/LakonLab` `docs/piH3.md` + the ComfyUI node, 2026-12-01.

- **pi-Flow v2**: data-free few-step distillation for H3 (video+audio). 2-step and 4-step adapters.
- **DWD = Decoding Without a Decoder** (paper arXiv 2611.22287): the last step reuses the denoiser
  to predict clean pixels, so the **video VAE decoder is removed from the pipeline**. New parts:
  `dwd_linear_head`, `self.dwd_pixel_refiner`, and an `RGBColorEncoder(use_affine_norm=True,
  mean=(-0.03,-0.088,-0.188), std=(0.458,0.448,0.45))`. Pixels come out in [-1,1]:
  `video.add_(1).mul_(0.5)`.
- **Schedulers that actually matter**: video `FlowEulerODEScheduler(shift=12.0, max_raw_t=0.96 for
  4 steps / 0.93 for 2 steps, final_step_size_scale=0.6)`; audio `shift=3.0`, same max_raw_t/scale.
- FP8 W8A8 quantisation excludes `lora`, `norm_out`, `proj_out`, `dwd_linear_head`.
- Sol-Attn sparse attention from block 2 onward; prefix rows (text/conditioning/audio) stay dense.
- Weights: `Lakonik/pi-H3` (subfolders `pi_h3_4step_dwd_adapter`, `pi_h3_2step_dwd_adapter`,
  non-DWD `pi_h3_4step_adapter`). Base used in the reference script: `multimodalart/MiniMax-H3-Pruned`.

## 8. FastVideo VSA (FastH3) — real numbers, and one limit that decides everything

Verified from `barelymining/ComfyUI-MiniMax-H3-FastVideo` README (RTX 3090 Ti, 24 GB, 5 s @ 0.8 MP,
sampling only):

| config | steps | topk | s/step | sampling |
|---|---:|---:|---:|---|
| base, dense | 20 | - | 24.6 | 8:12 |
| LoRA + VSA dense | 4 | 1.0 | 39.4 | 2:37 |
| LoRA + VSA | 4 | 0.50 | 25.5 | 1:41 |
| LoRA + VSA | 4 | 0.10 | 12.3 | 0:49 |

- Mechanism: a trained `to_gate_compress` linear per block scores tokens; only the top-K **64-token
  blocks** attend to each query, `min_tokens=4096` falls back to dense.
- **VSA is a speed optimisation, not a memory one** — it does not reduce activation memory, so it cannot
  make a clip fit that dense attention does not already fit. Any claim of fitting longer/higher-res video
  by adding VSA alone is not supported by the source.
- Weights: `fasth3_vsa_4-steps-v5.safetensors` (2.05 GB LoRA) + `fasth3_vsa_gate.safetensors`
  (3.6 GB gate, streamed ~73 MB per block by default, `keep_gates_on_gpu` costs +3.6 GB VRAM).

## 9. H3-Image OrbitQuant W4A8 — the keyframe path

Verified from `WaveCut/MiniMax-H3-Image-OrbitQuant-W4A8`: 33.1B T2I + editing model, **6 steps, no CFG**,
4-20 MP best at 16 MP. Transformer and text encoder run **8-bit activations over 4-bit weights** (GPTQ
rounding, rotations). 27.5 GB download vs 135.4 GB original. 4096x4096 in 13.5 s, 2048x2048 in 2.4 s on an
RTX PRO 6000; runs at 4096x4096 in 23.4 GiB free with offload. Quality vs BF16: mean LPIPS 0.182,
PSNR 20.07 dB; edits LPIPS 0.015. Six-step schedule only, one sample at a time.

## 10. What this changes for WuBuMM

- The 4-step adapter + DWD is the largest structural win available: 5x fewer denoiser passes and the video
  decoder deleted from the graph. DWD needs new modules (`dwd_linear_head`, `dwd_pixel_refiner`) and the
  RGB colour transform above — it is a port target of the same kind as the VAE decoder, not a flag.
- VSA buys attention FLOPs (~10x at topk 0.10, draft quality) but **zero** VRAM. On 8 GB the memory levers
  remain quantisation + tiling + state/streaming, which is what our measurements already showed.
- The 8 GB / 7.6 GiB peak / 124-frame claim in the @hiwise_aigc post is not reproducible from the sources
  above (they document 0.8 MP at 24 GB). Treat as unverified until measured on this card.
