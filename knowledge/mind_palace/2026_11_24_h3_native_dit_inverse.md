# H3 native DiT: the real inverse — bugs fixed 2026-11-24

Authority used: `D:/engines/ComfyUI/comfy/ldm/minimax/model.py` (ComfyUI's own H3
DiT) + `reference/ComfyUI-RH-MiniMax-H3/minimax_h3_nodes/runtime/**` + the
vendored VAE/BigVGAN code. Also cross-checked online: vllm.cpp
`.agents/specs/minimax-h3.md`, AMD day-0 article, Diffusers/VeOmni docs.

## Confirmed facts (from ComfyUI source, not guesses)
- Packed order `[text | cond rows | audio | video]`; text_len rows first.
- **AdaLN modality tags: text 1, visual 0, audio 2**; row index = `t_index*3 + tag`.
- Block: `norm1 -> *(1+scale_msa)+shift_msa -> attention -> gate_msa residual ->
  norm2 -> *(1+scale_mlp)+shift_mlp -> SwiGLU -> gate_mlp residual`. SwiGLU gate is
  the FIRST half.
- Timestep: the DiT receives the video sigma and uses `t = 1 - sigma`; audio rows
  use `time_shift_sigma(sigma, 12, 3)`:
  `base = sigma/(12 - 11*sigma)`, `sigma_a = 3*base/(1+2*base)`, `t_a = 1 - sigma_a`.
- Text rows use the video timestep; `VISUAL_COND_TIMESTEP = 0.999`,
  `AUDIO_COND_TIMESTEP = 1.0` only for conditioning rows.
- Curve-table checkpoint (`adaln_t_table [1025, k=8]`): the SiLU is baked in —
  `apply_silu=False`. Row = round(clamp(1-sigma,0,1) * 1024).
- **3-axis RoPE positions** (`PackedLayout`), cursor = text_len:
  - text: `(t=i, 0, 0)`
  - audio: `(t=cursor+frame, 0, w_grid[0] / w_grid[-1])` per stereo channel
    (channel-major rows)
  - video: `t = cursor + exclusive_cumsum(FRAME_RESCALE*FRAME_PER_TOKEN[k%5])`
    with `FRAME_PER_TOKEN=(1,4,4,4,4)`, `FRAME_RESCALE=5/3`;
    `h/w` from the sqrt-area-normalised patch grid ×32:
    `ratio=dim/sqrt(H*W)`, `pos[i]=(i*(ratio/n)+(1-ratio)/2)*32`, `n=dim/2`.
  Verified bit-close against the real `PackedLayout` (max abs diff 1.4e-14).
- Text conditioning = `condition_proj` -> **2 token-refiner blocks** (full
  self-attention over text, NO rope) -> `final_norm`; text rows added un-scaled.
- Default sampler: flow matching, video shift 12 / audio shift 3; upstream docs
  quote **50 steps** as the default budget (CFG-distilled: no negative prompt).
- Video VAE: `f16t4d24`, clip length 17, temporal compress 4, ViT3D decoder;
  pixel denorm = ImageNet. Audio VAE: DAC/BigVGAN, 32 kHz stereo, 32 latent ch,
  40 latent frames/s.

## Engine bugs fixed in this pass
1. ConvRot INT8 Hadamard un-rotation (DiT + VAE) — see
   `2026_11_23_convrot_root_cause.md`.
2. Missing 2-block token refiner; `text_scale` 0.04 hack; SiLU applied twice to
   the adaln curve.
3. AdaLN timestep was a hardcoded 4-entry table indexed by step → inverted and
   OOB for steps > 4. Now `t = 1 - sigma`.
4. **RoPE positions were integer patch indices** (`t=0..6, h=0..7, w=0..13`).
   Correct values are `t=100,101.67,108.83,…`, `h=3.905..25.071`,
   `w=-5.166..34.142`. Integer indices rotate every token by an unrelated angle,
   so attention could not relate neighbours and the latent was spatially
   independent → the "mosaic" video survived 50 correct blocks.
5. Engine output is already denormalized with the checkpoint's
   `latents_mean/std`; `dit_to_video.py` denormalized a second time (2x latent →
   saturated tiles). Both tools now auto-detect the scale.
6. Audio AdaLN rows now use the audio timestep (`params_a` folded into the tag-2
   block).

## Verified tools
- `tools/vae_ref_decode.py` — vendor ViT3D decoder + comfy_kitchen dequant oracle
  (block-0 cos 1.0000000, 36-block cos 0.9999998 vs the C11 decoder).
- `tools/unpack_vae_out.py` — real `_unpack_tensors_3d` layout.
- `tools/dit_block_ref.py` — one-block oracle that loads the vendor
  `MiniMaxH3DiTBlock` (used to prove the AdaLN params/order; norm1 modulated
  output matches the engine's own numpy recomputation at cos 0.9992).
- `tools/h3_finalize.py`, `tools/audio_vae_decode.py`, `tools/dit_to_video.py`.

## Still open
- Confirm the full 20/50-step native render is coherent after the RoPE fix.
- The audio timestep derivation inside the *audio velocity head* (final layer)
  still uses the video row; check against `MiniMaxH3FinalLayer`.
- Audio conditioning/adapter (DWD pixel refiner) not ported; we always use the
  video VAE decoder.
