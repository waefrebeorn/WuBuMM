# WuBu register packing — the width doctrine

Narrower storage is only a win if the *producer* writes the narrow form and the *consumer* unpacks
in registers. Anything else is a second pass with a round trip, which is how a "bandwidth
optimisation" ends up slower than the thing it replaced.

## What this box can address natively (queried at runtime, not assumed)

```
VK: shaderFloat16=1 storageBuffer16Bit=1 uniformStorage16Bit=1 shaderInt8=1 storage8Bit=1
```

So on TU104:

| width | storage | how it is read | exactness |
|---|---|---|---|
| f32 | `float[]` | direct | reference |
| f16 | `uint[]`/`uvec2` packed 2 per dword | `unpackHalf2x16`, or `float16_t` vectors | **exact for our attention path** — the kernel already stages f16 tiles, so f32→f16 on the wire changes nothing downstream |
| i8 | `int8_t[]` (storage8Bit) | sign-extend in register | exact with a per-row scale; `i8raw` dequant-on-read measured 3.75x slower; coopmat-i8 is DEVICE_LOST on this part |
| fp8 e4m3 | byte | manual: sign/exp/mantissa bits → f16 | **lossy** (3 mantissa bits). Only usable where the gate is relaxed; it is not, for attention |
| fp4 | nibble | `uvec4` load → 32 nibbles/thread, shift+mask, scale per block | far outside a 0.999 cos gate; weights-only, and TU104 has no nvfp4 |

Rule of thumb: **f16 is the narrowest exact width here.** fp8/fp4 are lossy by construction, so they
belong behind a measured parity gate, never in a "free win" claim.

## Measured: what each width actually costs the answer

Real engine tensors (`build/c_cuda_{q,k,v}.bin`, T=11984, H=56, HD=128), attention computed for 32
query rows per head and compared against the f32 reference. Gate is cos >= 0.999.

```
width                          h0            h1            h2          K+V bytes
f16                            0.999999999   0.999999982   0.999999990   327 MB   PASS
fp8 e4m3, 1 scale/tensor       0.999984549   0.999844869   0.999877391   163 MB   FAIL
fp8 e4m3, 1 scale/key vector   0.999988902   0.999906180   0.999847543   163 MB   FAIL
fp8 e4m3, microscale 1/32      0.999992754   0.999925754   0.999934763   163 MB   FAIL
fp8 e4m3, microscale 1/16      0.999993665   0.999930366   0.999946790   163 MB   FAIL
fp8 e4m3, microscale 1/8       0.999994251   0.999934522   0.999944217   163 MB   FAIL
K f16 + V fp8 (1/32)           0.999998157   0.999990904   0.999977347   245 MB   FAIL (h2)
fp4 e2m1, 1 scale/key vector   0.999795570   0.994820146   0.998560698    81 MB   FAIL
```

Microscaling was tried because that is what fp8 is for, and it does help (0.999845 -> 0.999993 on
h0) — it just does not get to 0.999 on every head, and the engine gate is end-to-end across 50
blocks, where per-block error compounds. So:

- **K/V: f16 only.** Exact enough to be indistinguishable, and the 4x byte reduction of fp4 buys a
  cos of 0.9948 — that is an audible artifact, not an optimisation.
- **fp8/fp4: weights, not K/V.** Weights already run int8 with per-row scales (same 1 byte as fp8,
  so fp8 buys nothing there); fp4 would be a real 2x over int8 and needs per-group scales plus a
  nibble unpack per load, on a part with no nvfp4 tensor cores.
- Anything proposed at fp8/fp4 must state the cos it produced, because "it fits" is not "it works".

## Why the first attempt at f16 K/V failed — root-caused, and it was the pack pass

The probe packed K and V into **new** buffers (`H3_ATTN_KVHALF`) and dispatched the f16 kernel.
Result: attention 4,418 ms vs 528 ms, block compute 4,800 ms vs 905 ms — an 8x regression. That
number was then wrongly read as "f16 K/V is a hard FAIL". The device-side ledger of a full
50/50-block run (`build/vk_cm3h.log`, 215.05 s wall) says what actually happened:

```
id   shader                     count   gpu_ms      avg_ms    %gpu
105  flash_attn_cm3h_shader        50   35026.6     700.53    16.3
103  h3_pack_f16_shader           100  158629.6    1586.30    73.8
KVHALF pack: 3102.79 ms for 1030.8 MB moved -> 332 MB/s
```

The pack ran at **332 MB/s on a ~400 GB/s card** — three orders of magnitude off — twice per block,
and it accounted for 73.8% of all GPU time. The attention kernel next to it was 700.53 ms, the same
order as the f32 kernel's 629.32 ms. Cause of the pack rate: `x[p*2u]` with `p = tid*4` issues one
float per instruction at a 32-byte stride across the warp, so 32 sectors of 32 B are touched to
deliver 128 B of useful data; the "4 pairs per thread" loop was a 300x pessimisation, not an
optimisation. Rewritten as one contiguous `vec4` read and one `uvec2` write per thread (v2 in
`shaders/h3_pack_f16.comp`).

So, corrected:

- ✅ The width is a dial. fp4/fp8/f16 are all packable; `packHalf2x16` is exact for f16 and any
  narrower format only changes storage bytes, never FLOPs.
- ✅ The f16 attention kernel is not the problem: same order as f32 (700.53 vs 629.32 ms in-engine,
  531.43 vs 604.55 ms in the isolated replay).
- 🔴 The pack pass was the regression: 332 MB/s, 158.6 s of a 215 s run. Fixed by coalescing.
- 📉 On TU104 a narrower width still does not make attention *faster*: there is no fp8/fp4 tensor-core
  path on SM75, and the kernel is compute-bound, so f16 K/V is a footprint/DMA feature. Say so, and
  never sell it as speed.

## The correct shape of the change

1. **Producer emits packed.** `qknorm_rope_v1` already writes K after norm+rope. Give it an output
   mode that writes K and V as packed f16 pairs directly, and free the f32 K/V buffer afterwards.
   Net VRAM: 344 MB instead of 688 MB (−344 MB), and the separate `h3_pack_f16` pass disappears
   along with its 344 MB read + 172 MB write.
2. **Consumer unpacks in registers.** One `uvec2` load = 4 halves = 4 elements; the shared tile fill
   is a store of the unpacked `float16_t` values. No f32 intermediate anywhere in the load path.
3. **Never widen for convenience.** The failure mode to hunt for is `float(x)` appearing in a load
   path "just to check a bound" — that forces a full-width conversion and defeats the packing.

## Ordering constraint

If qknorm is still on CUDA (`H3_QKNORM_VK=0`), the packed producer runs on the CUDA side and must
fence before the Vulkan attention reads (`cuda_h3_sync()`), same as today's handoff. Packing before
that fence reads pre-qknorm K — a silent wrong answer, not a crash.
