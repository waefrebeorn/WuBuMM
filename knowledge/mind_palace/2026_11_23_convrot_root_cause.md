# ROOT CAUSE: ConvRot INT8 weights were dequantized without the Hadamard un-rotation (2026-11-23)

## The bug (both the 50-block DiT and the 36-block video VAE)
Every Comfy-Org `*_int8_convrot.safetensors` repack stores its INT8 linears as
**ConvRot** weights (`comfy_quant` = `{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256}`):

```
W_rot  = (reshape(W,[out, in/256, 256]) @ H^T)     # H = normalized regular Hadamard
scale  = per-row absmax/127
q      = round(W_rot / scale)
```

Inference must consume them as `x_rot @ W_rot^T` where `x_rot` is the activation
rotated the same way (`x_grouped @ H`), which is identically `x @ W^T` because
H is symmetric and orthogonal (H = H^T, H@H = I).

Our C11 engine dequantized them as `w = q * scale[row]` **only** — a completely
different linear map for all 4 linears of all 50 DiT blocks and all 36 VAE
blocks. "Bitwise block parity" claims from earlier sessions were self-consistent
(both sides used the same wrong dequant), so they proved nothing about the real
model. That is why the native 50-block latent decoded to mosaic tiles.

## Authoritative reference
`comfy_kitchen.backends.cuda.dequantize_int8_convrot_weight(q, scale, 256)` and
`tensor/int8_utils.py::_build_hadamard` (h4 ⊗ h4 ⊗ h4 ⊗ h4 / 16,
h4 = [[1,1,1,-1],[1,1,-1,1],[1,-1,1,1],[-1,1,1,1]]).

Our `src/wubumm_convrot.c` butterfly matches the explicit 256×256 matrix exactly
(maxdev 0.0, selftest `build/convrot_selftest.exe`) and matches comfy_kitchen's
CUDA dequant to 3e-8 (`vaе` block0 to_out, 2048×2048).

## Where the fix lives
- `src/wubumm_convrot.{c,h}` — normalized Hadamard-256 as a 4-stage radix-4
  butterfly (16 ops/element instead of 256), `selftest`, `rotate`, `rotate_rows`.
- VAE (`wubumm_h3_vae_st.c`): detection via
  `decoder.transformer_blocks.0.attn.to_qkv.comfy_quant`; rotate **all four**
  quantized activations before their GEMMs — `n1` (to_qkv), `ao` (to_out),
  `n2` (ff.w1), `f2` (ff.w2).
- DiT (`h3vk2_safetensors_v2.c`): detection via
  `blocks.0.attn.qkv_proj.comfy_quant`; ConvRot forces the host dequant path
  (the raw-INT8 GPU dequant shader cannot rotate) and
  `dequant_i8_rows()` un-rotates each row block after `q*scale`.

## Three more bugs found while gating the VAE decoder (all fixed)
1. **Stale object file.** `build_h3_vae_st.bat` only compiled `vae_core.obj`
   `if not exist`; the .obj was 2 days older than `vae_core.c`, so the shipped exe
   ran an old QK-norm/RoPE order (post-rope Q cosine 0.53, per-head RMS 0.46-1.37).
   After rebuilding: post-rope Q/K cos = 1.0000000. The bat now always rebuilds.
2. **SwiGLU gate/up indexing.** `f1` is row-major `[seq, 2*inner]`; the code
   mixed `f1[i]` with `f1[i + seq*inner]` (token-major vs half-major). Fixed to
   per-token halves. Block-0 output cosine went 0.970 → **1.0000000** (maxabs 1e-6)
   vs the fp32 vendor reference.
3. **Missing activations.** Only `n1`/`n2` were rotated at first; `to_out` and
   `ff.w2` were also ConvRot → block-0 cos 0.795. All four now rotated.

## Verification artifacts
- `build/convrot_selftest.exe` — butterfly vs explicit H, orthogonality, round trip.
- `tools/vae_ref_decode.py` — vendor `ViT3DDecoder` (reference/ComfyUI-RH-MiniMax-H3)
  + comfy_kitchen dequant, per-block weight streaming, `--blocks N`,
  `--device cpu --dtype fp32` for the exact oracle, `--dump-blocks` for stage parity.
- Stage parity, fp32 CPU reference vs C11, block 0: `x_embed` cos 1.0000000,
  q post-rope cos 1.0000000 (maxabs 1e-5), attention out cos 1.0000000
  (maxabs 6e-5), block-0 out cos **1.0000000** (maxabs 1e-6).
- `tools/unpack_vae_out.py` — the real `_unpack_tensors_3d` layout
  (`[N, 3,4,16,16]` → `[3, T*4, H*16, W*16]`, ImageNet denorm) plus coherence
  metrics. The old "planar 32×32" unpatchify was wrong and manufactured a fake
  mosaic.

## Still open (next)
- Full-36-block C vs fp32 oracle end-to-end cosine.
- DiT 50-block rerun with ConvRot (host dequant) → new latent → decode → visual gate.
- DiT joint-audio path segfaults when `H3_AUDIO_ROWS=84` with CUDA interop on;
  works with `H3_NO_CUDA_INTEROP=1`. Audio rows were 0 in every previous run, so
  the video-only latent is out of the model's joint distribution.
- The base profile wants 20 steps `res_multistep` (`H3_RES=1`, schedule verified
  against `comfy/k_diffusion/sampling.py::res_multistep`).
