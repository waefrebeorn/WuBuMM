# MiniMax H3 Fun ControlNet Union 2.0 — exact schema and WuBuMM plan

Source: live Range-read of `alibaba-pai/MiniMax-H3-Fun-Controlnet-Union-2.0`
`MiniMax-H3-Fun-Controlnet-Union-2.0.safetensors`, 12.62 GB, 144 tensors, F32 + BF16.
Also available: `…-Union` (v1, 37,480 dl), and `berryber09/…-pruned-w4a8` (quantized).

## Dimensions — all four match our verified engine

| quantity | control file | our H3 | |
|---|---|---|---|
| hidden | 5376 | `hidden=5376` | ✔ |
| attn inner | 7168 | heads 56 x head_dim 128 = 7168 | ✔ |
| ffn | 14336 | `ffn_dim=14336` | ✔ |
| adaLN input | 2688 | `time_embed_dim=2688` | ✔ |
| adaLN out | 96768 = 18 x 5376 | 18 modulation params per block | — |

So the control branch is the **same block primitive we already verified to 1e-7**, not a new
architecture. That is the single most important fact here.

## Tensor schema (144 tensors)

```
control_proj_in.weight      [5376, 196]  F32     <- control latent patch dim 196
control_proj_in.bias        [5376]       F32
before_proj.weight          [5376, 5376]  x1     <- only on block 0 (entry)
before_proj.bias            [5376]        x1

control_blocks.0..9  (10 blocks, each):
  norm1.weight              [5376]
  adaln_proj.linear.weight  [96768, 2688]   adaln_proj.linear.bias [96768]
  attn.norm_q.weight        [128]           attn.norm_k.weight     [128]
  attn.to_q.weight          [7168, 5376]
  attn.to_k.weight          [7168, 5376]
  attn.to_v.weight          [7168, 5376]
  attn.to_out.0.weight      [5376, 7168]
  norm2.weight              [5376]
  ff.net.0.proj.weight      [28672, 5376]   <- 28672 = 2 x 14336: fused gate+up (SwiGLU)
  ff.net.2.weight           [5376, 14336]
  after_proj.weight         [5376, 5376]    after_proj.bias [5376]   <- one per block
```

Per-block tensor count: 16 → 10 blocks = 160, but only 142 `control_blocks` tensors are present,
so some are shared/omitted (notably `ff.net.0.bias` / `ff.net.2.bias` are absent — the FF is
bias-free, and `before_proj` exists only once). Loader must tolerate absent biases rather than
assume a uniform block schema.

## Inferred forward pass

```
ctrl_tokens = control_proj_in(control_latent)      # 196 -> 5376
x = ctrl_tokens + before_proj(ctrl_tokens)          # block-0 entry only
for b in 0..9:
    x = x + attn(norm1(x), adaLN_mod(adaln_proj(t_emb)))     # 18 modulation params
    x = x + ff(norm2(x), adaLN_mod(...))
    main_block[i_b] += after_proj(x) * scale        # zero-init residual into the main DiT
```

`after_proj` per control block feeding a main block is the classic zero-conv injection in DiT form
(same idea as ControlNet's zero-conv, different placement). Control strength is applied as
`control_context_scale` on each skip — the X recipe's "`end 0.49`" is a *scheduler-side* release
(Wan/other pipelines), not an H3 parameter; do not assume it exists here.

## Resolved from the model card (authoritative, no longer open)

1. **Patch dim 196 = `control_in_dim 49` x patch (1,2,2)=4.** 49 = `latent(24) + masked latent(24) + mask(1)`.
   This is the key insight: the *same* branch does control AND inpainting, which is why the control
   input is latent-space, not an RGB control video at this stage.
2. **Injection mapping: layers 0, 5, 10, 15, 20, 25, 30, 35, 40, 45** — every 5th of the 50 blocks.
   (v1 used 5 blocks at 0,10,20,30,40 and shipped with `minimax_h3_control.yaml`; 2.0 needs
   `minimax_h3_control_inpaint_post_norm.yaml`.)
3. **adaLN 18 params** — populated by `adaln_proj` (2688 -> 18*5376) per block, same convention as the
   main H3 block; reuse our verified modulation path.
4. **Zero-gated skip-add confirmed**: every control skip is added through a zero-gated projection.
5. **`control_context_scale` scales every control skip** before addition: `1.0` = strongest,
   `<1.0` weakens, `0.0` disables. It is a *scale*, not a timestep cut-off.
6. **Guidance-distilled**: run `guidance_scale = 1.0`, **one forward pass per step, no CFG**.

### Two traps documented upstream

- **Loading a v1 config against the 2.0 checkpoint is a silent failure.** A 5-block config builds half
  the branch; `load_state_dict(strict=False)` then drops `control_blocks.5..9` as unexpected keys and
  misplaces the rest, producing wrong output with no error. Our loader must **assert the block count
  matches** rather than tolerate it.
- **Inpaint recipe changed**: v2 uses `post_norm` — masked pixels are zeroed *after* ImageNet
  normalisation (holes at 0 / mid-gray, like Wan 2.1). v1 zeroed *before* normalisation (holes near
  -2, extreme dark). For plain control the pipeline zero-pads the mask channels, so the same
  checkpoint still runs Canny/Depth/... correctly.

### Conditions (8, one checkpoint)

Canny, Depth, HED, MLSD, Pose, Scribble, Layout, Gray. Layout control videos are generated with the
Wan2.1-VACE layout pipeline; other formats are unchanged from v1.

### Memory reality

Transformer ~62 GB + Qwen3-VL text encoder ~62 GB do not fit one 80 GB GPU; upstream uses
`model_group_offload` or `model_cpu_offload_and_qfloat8`. Our mmap-based loader plus chunked
execution is the analogous answer, not a bigger card.

### Licence

Derivative of MiniMax-H3 under the **MiniMax H3 Community License** with territorial restrictions
(this box is US) — commercial use barred without application, same constraint already recorded for
the base model.

## Implementation order in WuBuMM

1. Extend the safetensors loader: BF16 + F32 mixed tensors, absent-bias tolerance. (We already load
   H3 BF16; the new part is a block schema that isn't uniform.)
2. `wubumm_h3_control.c` — 10-block parallel stack reusing `wubumm_h3block` primitives.
3. `wubu_control` injection API — `strength` and `end` per conditioner, applied to `after_proj`
   output at the mapped main blocks.
4. Preprocessors (needed for every usable mode): canny, HED, MLSD, DWPose (`Comfy-Org/SDPose`,
   205k dl), depth (monocular + relative), scribble, bbox layout, grayscale.
5. Verification: control output must be gated the same way as every other port — dump the control
   stack's output against a reference for a fixed latent and time embedding, cosine 0.999+ before
   wiring it anywhere near the main model.

## Why this is the right first control target

- Backbone already verified (transformer 49/49 at 1e-7, VAE 0.999618).
- Control branch reuses the same hidden/heads/ffn/adaLN dimensions — no new kernel work.
- It is the mode creators actually use on H3 (Ref2VA + Turbo8 + SDPose/Union control).
- The size is manageable: 12.62 GB bf16, with a w4a8 pruned variant for 8 GB cards.
