# 25-hop online research loop → ranked action list (WuBuMM H3, 2026-12-02)

Method: 5 parallel lilypad loops × 5 hops (locate → against → for → decide → rule), each hop
landing in `RESEARCH_LOOP_{1..5}_*.md` with URLs. This file is the join: only the conclusions that
change what we build next, each tied to a local measurement or an explicit "unverified".

## What the engine actually spends (device clock, one 448×256 step, latent md5 a8e6515d)

| term | measured | note |
|---|---|---|
| kernels | 9,635 ms | shader 33 (f32 GEMM) 8,663 of it |
| vkCmdCopyBuffer | 1,550 ms | 550 copies, 2.82 ms avg |
| gap between dispatches | 8,948 ms | batching 31 submits→1 changed nothing, so this is **not** submit overhead |
| step | 23,423 ms | output byte-identical to the CPU oracle |

GEMM throughput: 700.6 GFLOP per block over 172.7 ms = **4.06 TFLOP/s = 36% of the 11.15 TFLOP/s
FFMA roof**. Arithmetic intensity for M=909 is in the thousands of FLOP/byte, so any bandwidth
explanation is arithmetically excluded — it is an issue-rate problem.

## Ranked actions, with the multiplier each one is claiming and on what basis

1. **f16 tensor cores for all seven weight GEMMs, INT8 dequantised on the fly into the shared tile.**
   Loop 5 hop 4: `gemm_coopmat_v6` is 2.6–2.9× off its own roof, and 7.72 TFLOP/s was measured
   locally for the tensor-core FFN path versus 4.05 for shader 33. On TU104 this must be **f16**,
   not bf16 (bf16 is not a TU104 tensor format and ggml gates it off), and **not int8 cooperative
   matrix** (device-lost on this driver, observed). Blocker: `convrot_i8_f16` still stores with no
   row term (`dst_elem_offset + grp*256 + lane`), so it must be fixed to match the f32 kernel
   before any f16 weight path can be trusted.
2. **Own the weight ring instead of borrowing the OS page cache.** Loop 3 hops 1–5: link ceiling
   13.1 GB/s, our per-block 5.7 GB/s = 31.5 ms memcpy + 30.8 ms DMA + ~7 ms submit. The 20 GB
   mapping the engine does not own falls back to ~2.4 GB/s on repeat passes and **that cannot be
   fixed inside Vulkan**. Prescription: 3 slots of 96–128 MiB of `VirtualAlloc(MEM_COMMIT)`, filled
   with `ReadFile` + `FILE_FLAG_SEQUENTIAL_SCAN`, prefetch depth 2, one region / one submit per
   block, timeline semaphore rather than a fence per tensor.
3. **Host-imported memory is closed, not buggy.** Loop 3 hop 3: a file-backed page-cached mapping
   is not a legal import source (and this driver rejects it with the wrong error), and the aliasing
   rule makes it unsound even where accepted. Import only `VirtualAlloc(MEM_COMMIT)` memory aligned
   to `minImportedHostPointerAlignment` (4096 here, queried not hardcoded).
4. **GEMM tile re-blocking must keep 8 warps.** Local negative: 8×8 accumulators in the same
   64×64 tile (64 threads/workgroup, 16.9 KB groupshared) measured **28.93 vs 24.61 ms/call** —
   shared memory bounds blocks per SM, so resident warps fell ~4×. The correct shape is an 8×8
   register block with a **128×128** tile and 256 threads (33.8 KB groupshared, or BK=16), which
   requires changing the dispatch grid at every call site.
5. **Timestamp instrument must separate kernel / copy / idle.** Local: the first gap number
   (94.7%) conflated idle with transfer work until the copy sites were stamped. A fresh query pool
   is not in the reset state — each slot must be reset immediately before it is written, and the
   results must be drained while the device handle is alive (`vkGetQueryPoolResults` at `atexit`
   fails with VUID-vkGetQueryPoolResults-device-parameter).

## Explicitly not doing

- **Batching as the fix.** 31 submits/block → 1 command buffer: 23,883 vs 23,074 ms and a changed
  latent. The CUDA-graph intuition does not transfer here.
- **Chasing the dequant kernel further.** 882 ms of the 23,423 ms step after vectorisation.
- **bf16 or int8 cooperative matrix recipes.** Unimplementable on TU104 regardless of how standard
  they are elsewhere.

## Unverified

- Whether the 8,948 ms inter-dispatch gap is idle or un-timestamped transfer work: bounded to
  ≤3.4 s of transfer by the copy stamps, so ≥5.5 s is unexplained. The `H3_RESIDENT` control run
  (weights uploaded once, no per-block streaming) is the test that separates them.
- Whether a 128×128 tile with 256 threads actually reaches the 1.9–6.1× band loop 5 predicts. It
  has not been built; the only measured re-blocking attempt was the slower one above.

## Addendum: the tiled-over-itself VRAM cache (2026-12-02)

Idea: one allocation per block holds the INT8 source AND its f16 expansion, so the expansion is
written into the same address space ("tiled over itself") and the cache is free.

VERIFIED CORRECT, in one pass, in descending row order. Expanding row r writes f16 row r at byte
2*r*K, which can only clobber INT8 rows 2r and 2r+1 - both already expanded when the sweep is
descending. Only r=0 touches two rows, and row 0 is read into registers before it writes, row 1 is
already done. Enumerated over all 5376 rows: 0 unread rows clobbered. Slot = 2x INT8 = 770 MB
instead of 385 + 770 = 1155 MB for separate buffers, i.e. 1.60x the blocks resident.

BUT THE CACHE EARNS NOTHING ON THIS CARD, and that is arithmetic, not tuning. The step walks 50
blocks once per step, a cyclic scan whose working set is 50 x 770 MB = 38.5 GB. Any cache smaller
than the working set scores exactly 0% on a pure cyclic scan under LRU, and Belady's optimal policy
cannot do better either - every block's reuse distance is exactly 50. Measured with
tools/test_wcache.c:

  cache holding all 50 blocks (39.85 GB, fictional): 83.3% hits, +4.40 s of 5.3 s
  2/4/6/8/10 slots on a real 8 GB card:              0.0% hits, 0.00 s saved

So the lifetime of a resident block never spans a step boundary on 8 GB. What survives from the idea
is (a) the single-allocation slot - still worth it, because it removes one 385 MB buffer from the
streaming path and keeps the expansion writes L2-resident for the reader that consumes them, and
(b) the module itself (src/wubumm_wcache.c), which is correct and pays the moment the working set
fits: a 48 GB card, a smaller model, or a block order that revisits a hot subset rather than cycling.
