# H3 F16 Vulkan GEMM path — integration design

Status: **kernel proven, engine not yet wired.** This document is the handoff for the
next session so the design is not re-derived.

## Where we are

`wubumm_vk_gemm_coopmat_v5` (shader `shaders/gemm_coopmat_v5.comp`) is a working
tensor-core GEMM: four warps per workgroup, 64x64 output tile, f16 operands, f32
accumulator, shared-memory staging with `uvec4` loads.

Measured on fc1 (960 x 28672 x 5376), 5 iterations, RTX 2080 SUPER:

| kernel | TFLOPS |
|---|---|
| v1 16x16, 1 warp, global loads | 1.53–1.96 |
| v3 32x32, 1 warp, shared staging | 1.21 |
| v4 64x64, 4 warps, scalar staging | 3.19 |
| **v5 64x64, 4 warps, uvec4 staging** | **7.72** |
| in-engine FP32 (shader 33) | ~4.05 |

All five coopmat variants are element-identical to each other and cos 0.999999946 against
a CPU double-precision reference. Ledger L23–L25 carries the proofs and the dead ends.

Hard constraints of v5: `M % 64 == 0`, `N % 64 == 0`, `K % 32 == 0`, K even. It binds the
same A and W `VkBuffer` twice — bindings 0/1 as `float16_t[]` and 3/4 as `uvec4[]`.

## What the engine does today

`h3vk2_safetensors_v2.c`, per block, three GEMMs that matter (all shader 33, FP32):

| stage | line | buffers | push constants | grid |
|---|---|---|---|---|
| fc1 gate | 2259–2261 | `gpu_x, bfg, gpu_gate` | `{tokens, FD, H}` | `((FD+63)/64, (tokens+63)/64)` |
| fc1 up | 2262–2264 | `gpu_x, bf1, gpu_up` | `{tokens, FD, H}` | same |
| fc2 down | 2306–2308 | `gpu_ff, bf2, gpu_o` | `{tokens, H, FD}` | `((H+63)/64, (tokens+63)/64)` |

Constants: `H 5376`, `IH 7168`, `FD 14336`, `NUM_PATCHES 784`. All of N and K above are
already multiples of 64/32, so **only M needs padding**.

Weights: the checkpoint is F16. `load_block_weights` keeps raw f16 pointers in
`BlockWeights` (`qkv_f16`, `out_f16`, `fc1_f16`, `fc2_f16`). At upload time the whole
block's f16 weights are packed into one buffer, `scratch_f16` (line ~1596–1650, region
offsets tracked by `sc_elem` / `fc1_src`), and then **widened** to f32 into `bfg/bf1/bf2`.
So today the link carries f16 and VRAM holds f32 — a pure waste once a f16 GEMM exists.

## The integration

Gate everything behind `H3_VK_F16` (default off) so a failure cannot touch the validated
baseline. Gate correctness on **cos of the final latent vs `4d106bd7…`**, not a byte hash:
this changes arithmetic precision, so byte-identity is the wrong test (see DOCTRINE).

### 1. Buffers

Allocate three f16 weight buffers, each `FD*H*2` (fc1 gate, fc1 up) and `H*FD*2` (fc2):

```
fg16, f1_16  = FD * H * 2 bytes each   (154 MB each)
f2_16        = H  * FD * 2 bytes       (154 MB)
```

VRAM is not a problem: peak today is 4489 MiB of 8192. And because `bfg/bf1/bf2` (924 MB
of f32) become unnecessary when the flag is on, net VRAM actually **falls** by ~462 MB.

### 2. Upload

`bw.fc1_f16` is one `[2*FD, H]` f16 tensor, gate rows first. Do **not** use descriptor
offsets — just two source pointers into the same CPU array:

```
ub_add(vk, fg16,  bw.fc1_f16,               (size_t)FD * H * sizeof(uint16_t));
ub_add(vk, f1_16, bw.fc1_f16 + (size_t)FD*H, (size_t)FD * H * sizeof(uint16_t));
ub_add(vk, f2_16, bw.fc2_f16,               (size_t)H  * FD * sizeof(uint16_t));
```

This replaces the `scratch_f16` staging **and** the widen dispatch for fc1/fc2 — same link
traffic (f16 once), one less dispatch per block, no f32 copy.

### 3. Activations and outputs must be padded to M % 64

`pad = ((total_tokens + 63) / 64) * 64`. Both the f16 input and the f32 output must be
sized for `pad` rows:

- `x16`  : `pad * H * 2` bytes, cast from `gpu_x` with `wubumm_vk_f32_to_f16`
  (cast `total_tokens*H` elements; the padded tail is never read because each output row
  depends only on its own A row — but zero it once at allocation to be safe).
- `ff16` : same for `gpu_ff` before fc2.
- `gpu_gate`, `gpu_up`, `gpu_o` are reused as C. Size them `pad * N * 4` instead of
  `total_tokens * N * 4` (+~112 MB total). Downstream stages read only the first
  `total_tokens * N` elements, so they are unaffected.

### 4. Calls

Replace the three shader-33 dispatches with:

```c
wubumm_vk_gemm_coopmat_v5(vk, gpu_gate, x16,  fg16,  pad, FD, H,  1);
wubumm_vk_gemm_coopmat_v5(vk, gpu_up,   x16,  f1_16, pad, FD, H,  1);
wubumm_vk_gemm_coopmat_v5(vk, gpu_o,    ff16, f2_16, pad, H,  FD, 1);
```

`zero_c = 1` is required (glslang 16.4 has no `coopMatFill`; the accumulator is
initialised by loading C, so C must be zero).

### 5. Do NOT convert qkv

qkv already runs at 11.9 TFLOPS through its existing path. At 7.72 it would **regress**.
Leave it alone. out_proj (18.2 ms, 4.0 TFLOPS) is a candidate later, same pattern.

## Expected payoff

fc1 + fc2 are ~117.6 ms of a 273 ms block at ~4.0 TFLOPS. At 7.72 that is ~61 ms, saving
~56 ms/block, i.e. ~2.8 s off a 13.7 s step (steady step ~23 s → ~20 s). Plus the removed
widen dispatch and roughly halved f32 weight traffic.

Modest, but it is the difference between an f16 path that exists on paper and one the
engine actually uses.

## Verification procedure

1. Build: `MSYS2_ARG_CONV_EXCL='*' cmd.exe /c "call build_tiled.bat"` → expect `BUILD OK`.
2. Baseline (flag off) must still produce `4d106bd70db5c2bd56fe6468eb9fb56f09822d4733c37590b2a2252564d553a2`
   byte-identically — this proves the gate is inert.
3. With `H3_VK_F16=1 H3_NO_DEBUG=1`, compare the latent to the baseline with cos:
   require **cos >= 0.999** and record the exact value in `docs/LEDGER.md`.
4. Record the step time. If cos passes but time regresses, the padding or the f32 output
   copy is the first suspect.

## Known traps (all measured, do not re-litigate)

- `coopMatMulAdd` returns the result; calling it as a statement silently does nothing (L23).
- f16 cooperative matrix needs `shaderFloat16` + `storageBuffer16BitAccess` +
  `uniformAndStorageBuffer16BitAccess` enabled (L23).
- glslang 16.4 has no `float16BitsToFloat16` — use `unpackHalf2x16` (lossless f16→f32→f16).
- A `uint[]` buffer element cannot be assigned to a `uvec4`; bind the same buffer again as
  `uvec4[]`.
- The kernel is instruction-bound, not bandwidth-bound: vectorising staging took it from
  3.19 to 7.72 TFLOPS (L25). More tile width and double-buffering are the next levers.
- Turn the debug readback off (`H3_NO_DEBUG=1`) before any timing claim (DOCTRINE rule 8).
