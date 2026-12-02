# Shader 33 is load-bound by construction; the fix is 8x8 register blocking plus a half-precision cache

Owner's framing: optimize the bit registers and build an optimized, compressible cache space for shader 33.
Reading `src/vulkan/gemm_tiled.slang` shows both are the actual defect.

## What shader 33 is today

    #define BM 64
    #define BN 64
    #define BK 32
    #define TM 4
    #define TN 4
    groupshared float As[BM][BK + PAD];
    groupshared float Bs[BN][BK + PAD];
    [numthreads((BM/TM)*(BN/TN), 1, 1)]     // 256 threads
    push: {M, N, K, offset_A, offset_B, offset_C}

## Defect 1: register blocking is too small (2 FMA per load)

Each thread computes `TM * TN = 16` outputs, so per k-step it does **16 FMAs** against **4 + 4 = 8** shared loads:

    arithmetic intensity = 16 / 8 = 2.0 FMA per shared load

The standard SGEMM answer is 8x8 register blocking:

    TM = TN = 8  ->  64 accumulators, 64 FMA against 16 loads = 4.0 FMA per load

**2x the arithmetic intensity for the same shared-memory traffic.** On a load-bound kernel - which 2.0 FMA/load
is - that is the dominant lever, and it costs only registers: 64 fp32 accumulators is the classic occupancy
trade (roughly 2-3 blocks per SM at 256 threads), which is normally the right side of the trade for large M.

## Defect 2: the cache space is float where half would do

`groupshared float As/Bs` at BM=64, BK=32 holds `64*36*4*2 = 18,432` bytes. As `half` it is **9,216 bytes** - and
more importantly the steady-state traffic through it halves:

- shared writes per tile: half the bytes
- shared reads per k-step per thread: 8 loads of half instead of float
- and the operand **global** footprint halves too, which is the owner's "compressible cache space": the same VRAM
  window holds twice the M

Because the accumulator stays `float`, precision behaves like an f16-input / f32-accumulate GEMM - the same contract
already validated on the FFN f16 path (cos 0.999893010). The `wubu-f16-bits` rule holds: this is not a cast
pretending to widen, it is f16 storage with a defined accumulate type.

## Defect 3: the tile is too small to keep a 2080 SUPER fed

BM=BN=64 means 2,048 output elements per block against a 32-deep k-step: a high block count, each with a small
amount of reuse. BM=BN=128 with 256 threads (8x8 per thread) quadruples the reuse per block:

    shared tile: 128 * (16 + pad) keys, two of them
    threads: 256, each 8x8 = 64 accumulators
    FMA per block-k-step: 256 * 64 = 16,384 against 128*16*2 = 4,096 half loads

## The combined target: one shared half-precision operand arena

The owner's "compressible cache space", applied concretely:

1. **One arena** in `half` for A and B tiles, allocated once, fixed size, independent of M - the DMA-window idea
   already specced in `DMA_WINDOW_DESIGN_2026-12-02.md`, but now also half-width.
2. **All nine GEMMs read from it** via the `offset_A`/`offset_B` push words the shader already carries, so no call
   site needs its own M-sized buffer.
3. **8x8 register blocking inside**, so the arena is drained at 4 FMA per load instead of 2.
4. Accumulate in f32, scale per row, ConvRot inverse as a separate exact transform - unchanged.

That is three independent changes, each measurable on its own against the existing `a2f7fd12` T=32 gate:

| change | expected direction | risk |
|---|---|---|
| TM/TN 4 -> 8 | ~2x on arithmetic intensity | register pressure, occupancy |
| groupshared float -> half | halves shared and global operand bytes | precision, gated by cos >= 0.999 |
| BM/BN 64 -> 128 | more reuse per block | shared memory 2x, still under 48 KB |

Build it as a **new shader (`gemm_tiled_v7`) registered beside 33**, selectable by name through
`wubumm_vk_shader_id_by_name`, default OFF. Never edit 33 in place: the default path must keep producing
`a2f7fd12` at T=32 and `a8e6515d` at T=7.

## Why this is better than chasing the cooperative-matrix path right now

The CM kernels (57/58/73) are unused, ungated in a way nobody has exercised in this session, and their only existing
wiring is the v6 qkv path at `h3vk2_safetensors_v2.c:3194-3219` which was off in every trace. **Shader 33 provably
runs, provably produces the reference bytes, and is measurably load-bound.** Optimising the kernel that runs is a
smaller, verifiable step than debugging why a kernel that does not run fails to run.
