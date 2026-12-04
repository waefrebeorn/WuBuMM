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

## Why the first attempt at f16 K/V failed

The probe packed K and V into **new** buffers (`H3_ATTN_KVHALF`) and dispatched the f16 kernel.
Result: attention 4,418 ms vs 528 ms, block compute 4,800 ms vs 905 ms — an 8x regression.

That is **not** the kernel's fault, and the isolated harness proves it: fed packed input, the same
kernel is the *faster* one (531.43 ms vs 604.55 ms) at `cos 1.000000` against the fp32 reference. So
the engine-side regression is about buffers, not bytes — the probe allocated a second copy (+344 MB)
on a box whose idle VRAM is only ~600 MiB but whose engine runs already sit near the limit, and the
allocation happened inside the per-block path. Two separate facts, recorded separately:

- ✅ packed f16 K/V: numerically identical, 12% faster in isolation.
- 🔴 `H3_ATTN_KVHALF` as written: unusable — investigate the per-block allocation before blaming width.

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
