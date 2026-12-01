# Register packing on WuBuMM's hot path — Hadamard-256 vectorised (2026-12-01)

## Why this target

`wubu-f16-bits` proved, on this machine, that eight-wide packing is 1.25x over scalar across all 14
quant formats, and that F16C only divides *bytes* on the CPU (the win appears when data streams from
DRAM, 1.40-1.47x). The transferable lesson is register-space width, not any one instruction.

WuBuMM's weight path is `memcpy` into a Vulkan staging buffer with GPU dequant, so there is nothing to
pack there. The scalar loop that actually costs cycles on the model path is the ConvRot inverse
Hadamard-256 in `src/wubumm_convrot.c`, called from `src/h3vk2_wload.c:120` for every rotated weight
row (`wubumm_convrot_rotate_rows`), and from the VAE path.

## The change

The butterfly has four stages with strides 64, 16, 4, 1. Lane width is limited by the stride:

```
stride 64, 16 : inner >= 16  -> AVX2, 8 lanes per instruction, 4 loads / 4 stores per step
stride 4      : inner == 4   -> SSE, 4 lanes, no tail
stride 1      : inner == 1   -> SSE across FOUR NEIGHBOURING BLOCKS with a 4x4 transpose
                                (_MM_TRANSPOSE4_PS), because a 4-float load at stride 1 returns the
                                four LEGS of one block rather than four lanes of one leg
```

All four stages are now vectorised, so the whole butterfly stays in registers: no scalar remainder.

**Bit-exactness was the constraint, not speed.** The scalar expression is `((t0+t1)+t2)-t3`; a faster
form like `(t0+t1)+(t2-t3)` is a different floating-point value. The vector form reproduces the
scalar tree operation for operation:

```
o0 = ((t0+t1)+t2)-t3        o1 = ((t0+t1)-t2)+t3
o2 = ((t0-t1)+t2)+t3        o3 = ((-t0+t1)+t2)+t3   [ -t0+t1 == t1-t0 in IEEE ]
```

## Measured

`tools/test_convrot_avx2.c` — 4096 groups, 1,048,576 floats of raw bit patterns (negatives,
subnormals, powers of two, uniform), compared **bitwise**, NaN payloads included:

```
bit-exactness : differing = 0
scalar        : 597.47 ns/group
vector        : 139.90 ns/group
speedup       : 4.27x        (2.47x with only strides 64/16/4 vectorised)
```

Engine verification (release `/O2 /arch:AVX2`):

```
md5 build/conv2.bin = bab1a2dc0f235c128f1fddfb573dd03f   == pre-optimisation output, unchanged
H3_ROT_SELFTEST=1 -> ROT_SELFTEST: PASS (vs the GPU h3_rot_x shader on real weights)
```

## A bug this gate caught

The first attempt applied the SSE stage to **both** stride 4 and stride 1. For stride 1 there is a
single `inner` lane, so the load fetched four *legs* rather than four *lanes*:

```
bit-exactness over 1048576 floats: differing=1048562
  first difference at index 4: scalar=1.17029454e+34 vector=1.75544181e+34
```

That is the value of comparing raw bits instead of asserting "it still looks like a Hadamard
transform". The fix was to restrict SSE to stride 4 and leave stride 1 scalar, with the reason
written at the function.

## What this is worth in wall-clock, honestly

The engine's 1-step time is unchanged at 27 s: the ConvRot inverse is not the dominant cost in the
2-step i8 configuration. The 2.47x is real and measured per group, but it does not move the total for
this particular run. It will matter where rotation is applied to large weight sets on the host —
the VAE path (`wubumm_h3_vae_st.c:283`) and any host-side dequant that keeps rotation on the CPU
rather than in the fused GPU shader.

## Next targets in the same class

1. `pack_i8_to_u32` in `tools/bench_int8_stream.c` and `h3vk2_i8.c` is scalar 4-byte packing; the
   f16-bits result says eight-wide should give ~1.25-3x there.
2. Stride 1 of the Hadamard: vectorisable across four consecutive blocks with a 4x4 transpose
   (`_MM_TRANSPOSE4_PS`), worth roughly the one stage still scalar.
3. Host-side INT8 -> f16 dequant rows (`h3vk2_wload_dequant_rows`) — F16C `vcvtph2ps` divides bytes,
   which is the regime measured at 1.40-1.47x in `wubu-f16-bits`.
