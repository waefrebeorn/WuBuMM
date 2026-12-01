# The INT8 weight path has no feed: `h3_q8_weights` cannot be produced from the local checkpoint

**Date:** 2026-12-01 · **Repo:** WuBuMM · found while wiring the packed-layout RoPE into
`src/wubumm_h3_engine.c`

## Symptom

`build/wubumm_h3_engine.exe` cannot run at all:

```
FAIL: build/h3_q8_weights/block_0_nq_w.f32
Failed to load block 0
[H3] Loading 50 blocks from build/h3_q8_weights...
```

## What the directory actually contains

`build/h3_q8_weights/` holds **14 files, block 0 only** — `q,k,v,out,ff1,ffg,ff2` × `{i8,scale}`.
That is exactly what `tools/export_h3_int8.c --block 0` emits, i.e. somebody ran the format check and
never the export.

The engine needs **20 files per block, 50 blocks = 1000**:

| engine file | engine size | checkpoint tensor |
|---|---|---|
| `block_N_{q,k,v}.i8/.scale` | IH, IH, IH rows | `blocks.N.attn.qkv_proj.weight` rows `0/IH/2IH` (+ `.weight_scale`) |
| `block_N_out.i8/.scale` | H | `blocks.N.attn.out_proj.weight` |
| `block_N_{ffg,ff1}.i8/.scale` | FD | `blocks.N.mlp.fc1.weight` rows `0/FD` |
| `block_N_ff2.i8/.scale` | H | `blocks.N.mlp.fc2.weight` |
| `block_N_nq_w.f32` / `nk_w.f32` | 128 | `blocks.N.attn.q_norm.weight` / `k_norm.weight` (BF16) |
| `block_N_norm1_w.f32` / `norm2_w.f32` | 5376 | `blocks.N.norm1.weight` / `norm2.weight` (BF16) |
| `block_N_adaln_w.f32` | 18*5376*8 | `blocks.N.adaln_proj.linear.weight` [96768, 8] (F16) |
| `block_N_adaln_b.f32` | 18*5376 | `blocks.N.adaln_proj.linear.bias` [96768] (F16) |
| `rope_inv_freq.f32` | 16 | `rope.inv_freq` (F32) — note the engine hardcodes its own law today |

`18*H = 96768` and `te_dim = 8` match the engine's constants exactly, so the mapping is confirmed,
not guessed.

## The blocking fact: the checkpoint is F16, not the INT8 the exporter assumes

`/d/models/h3/minimax_h3_pi4step_f16.safetensors` (40.2 GB, 932 tensors), measured from the
safetensors header:

- `blocks.0.attn.qkv_proj.weight` — **F16**, [21504, 5376], `bytes/elem = 2.000`
- `blocks.0.attn.qkv_proj.weight_scale` — F32, [21504, 1] (per-row)
- `blocks.0.norm1.weight` — BF16; `blocks.0.adaln_proj.linear.weight` — F16 [96768, 8]
- `blocks.0.attn.qkv_proj.comfy_quant` — U8, 72 B:
  `{"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256}`

`tools/export_h3_int8.c` documents itself as a **byte copy** because "the checkpoint already stores
weights as INT8 packed four-per-uint32 with a per-row float scale". That is not true for this file:
the weights are F16 and 2 bytes per element.

The stored `weight_scale` does **not** describe these weights. Dividing row 0..3 by their scales gives
`max|q| = 140 … 292` (int8 tops out at 127) with 6 % integrality. Re-deriving a per-row scale as
`max|w|/127` is no better: `max|q-round| ≈ 0.5`, `mean ≈ 0.25`, ~20 % within 0.1 of an integer, and
the smallest nonzero step between neighbouring weights is 2.4e-4 while `max/127 ≈ 5.5e-3` — the values
sit on an f16 lattice, not on an int8 grid. So the weights were never int8-derived; the
`weight_scale`/`comfy_quant` tensors are vestigial metadata carried over from the int8 release.

## Consequence

Producing `h3_q8_weights` from this file is a **fresh quantisation**, not a copy, and its accuracy
cost is currently unmeasured. Two honest options:

1. **Quantise** (keeps the INT8 engine): per-row `s = max|w|/127`, `q = round(w/s)`, emit the 1000
   files, then prove the engine's int8 block output against the F16 reference on the existing
   `reference/mlx-serve` fixtures. Risk: an accuracy sink that hides inside "it runs".
2. **Feed the engine the F16/BF16 weights it actually matches** (the reference is f16/bf16):
   no quantisation question, but doubles weight traffic and needs an f16 GEMM path.

Until one is chosen and measured, **no render out of this engine can be called parity-clean**, and the
RoPE work above can only be verified structurally (`--rope-check`, unit tests), not end-to-end.
