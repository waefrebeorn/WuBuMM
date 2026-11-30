# H3 VAE decoder — worker handoff (verified state, hazards, speed plan)

Written at the end of a long session that took the C11/Vulkan VAE decoder from **mosaic garbage to a 1:1 match
with the ComfyUI reference**, and from **20 minutes per clip to 80 seconds**. Everything below is measured
unless explicitly marked as a projection. Read the hazards section before touching a shader.

Repo: `waefrebeorn/WuBuMM`. Binaries live in `build/`, sources as noted.

---

## 1. Verified state — the gate table

Each stage was bisected against a reference tensor dumped from the real ComfyUI VAE, so these are comparisons
of live tensors, not estimates.

| stage | measurement | status |
|---|---|---|
| latent denormalisation | `raw*std + mean` → post_quant `cos 1.000000`, rms 0.3619 == reference | ✅ |
| block-0 input (embed + suffix + rope ids) | `cos 1.000000`, rms 0.034162 == 0.034162 | ✅ |
| rope angle table | max abs diff **0.0027 rad** vs the reference's own table | ✅ |
| attention (post `to_out`) | `cos 0.999992` vs `ref_block0_attn.npy` | ✅ |
| block 0 output | `cos 0.999996` | ✅ |
| decoder `proj_out`, 36 blocks | `cos 0.999992`, rms 2.2927 vs 2.2930 | ✅ |
| frames (pixel finalise incl.) | `cos 0.999992`, smoothness 0.0725 vs 0.0723 | ✅ |
| full tiled clip 448×256×124 | `cos 0.999990`, rms 0.7423 vs 0.7425 | ✅ |

Artifacts to compare against (already on disk, no GPU needed to reproduce most checks):

```
build/ref_x0.npy            block-0 input, exact
build/ref_rope.npy          reference rope table (1,1797,1,24,2,2)
build/ref_block0.npy        block-0 output
build/ref_block0_attn.npy   attention module output (POST to_out, rms 1.6132)
build/ref_proj_out.npy      decoder output tokens
build/pywide_raw.f32        reference decode of 7x28x16 (448x256, 22 frames)
build/pytile_raw.f32        reference decode of a single 7x16x16 tile (256x256, 22 frames)
build/c11_outproj0.bin      our out-proj output, the gate for attention changes
```

**The mosaic is dead.** The heavy diagonal cross-hatch visible in frames is **present in the reference decoder's
own output from the same latent** (frame-0 mean |ours − ref| = 0.00298). It is upstream of the VAE — sampler /
conditioning — not a decoder bug. Do not "fix" the decoder to chase it.

---

## 2. Defects found and fixed (each cost hours; all are silent-failure classes)

1. **Latent was normalised instead of denormalised.** Driver did `(raw-mean)/std`; the decoder needs
   `raw*std + mean` (cos 1.000000 vs 0.496527). The transformer's latent is already normalised; the VAE
   inverts that mapping. Fix in `tools/h3_make_take.c`.
2. **Embedded shader headers are the build input, not the `.spv`.** `src/vulkan/<name>_shader.h` holds SPIR-V
   as a `uint32` array; the `.spv` on disk was stale by months, so every shader edit was silently ignored.
   Regenerate the header from a fresh `slangc` run.
3. **`register_shader` push size must equal the shader's declared param count.** The attention shader declares
   `params[6]` but was registered with `push_size 4`: `STRIDE` and `N` arrived as ZERO, the token loops never
   ran, and attention output was **exactly 0.0** for every element. Silent: no validation error, `rc=0`.
4. **`SV_DispatchThreadID` used as a group-local id.** `uint d = tid.x` with `qi = gid.x` meant `d` ran to
   `256*N` and `if (d < HDIM)` only fired for group 0. Use `SV_GroupThreadID`.
5. **Missing `wubumm_vk_wait` before a readback.** The qkv download read a buffer the GEMM had not finished.
6. **Wrong shader registered for the residual.** `h3_residual_shader.h` is generated from `h3_residual.slang`
   (a different kernel) while every call site expected `h3_scale_residual.slang` (`X += Scale[i%hidden] *
   Residual[i]`). The block was a **no-op**: output byte-identical to input.
7. **Rope exponent**: `freq[k] = 100^(-2k/48)` must be `100^(-2k/16)` — eight pairs **per axis** over a 16-dim
   base. Angle error fell 2.75 rad → 0.0027 rad. Pairing is split-half (0.615 vs 0.208 for consecutive).
8. **Positional struct literals for `wubumm_vk_buf_t` silently drop the offset.** The struct is
   `{buffer, memory, size, alloc, mapped, offset, arena_cursor, is_arena}`, but views were built as
   `{buf, mem, size, NULL, 0, 0, 0}` → `offset` stayed 0, so gate and up pointed at the same memory.
   **Always use designated initialisers.**
9. **Pixel finalise missing.** `pixel = clamp(raw*IMAGENET_STD[c] + IMAGENET_MEAN[c], 0, 1)` with
   mean `{0.485,0.456,0.406}`, std `{0.229,0.224,0.225}`. Without it frames read 2.9× too large.
10. **Uncached readback staging.** Staging was `HOST_VISIBLE|HOST_COHERENT` (uncached); reading 44.2 MB from
    write-combined memory runs at **35 MB/s** → 1239 ms per block. Requesting
    `HOST_VISIBLE|HOST_COHERENT|HOST_CACHED` takes it to **~4 GB/s → 10.8 ms**.

---

## 3. Tiling recipe (verified against two independent implementations)

The model **must** be decoded in 256 px tiles. A full-sequence decode is invalid by construction (rope is
tile-local; `groupshared float sh_scores[3141]` in the old attention shader also caps N).

```
spatial : 16-token (256 px) tiles, 4-token (64 px) overlap
          split_tiles(): stride = tile - overlap, slack DISTRIBUTED across tiles
          copy_tiles(): each tile contributes tile.w - overlap_i; its leading blend region is
          CROSS-FADED linearly against the previous tile's tail (weight = x/blend_x)
          -> replicated from nihui/h3-ncnn-vulkan src/vae_tiles.cpp
temporal: driven by h3v_temporal_plan() -- never guess a trim
          T=37 -> 7 chunks, each: main raw[3,20) = 17 frames + held raw[23,28) = 5 frames,
          blend_frames 5, TOTAL_OUTPUT 124 == EXPECTED 124
per tile: denormalise -> 36 blocks (geometry 7,16,16) -> pixel finalise -> place at offset
```

Reality check that a stitch is right: compare against the reference with **matching shapes**. A raveled cosine
over a `(448,256)` vs `(256,448)` pair returns a number instead of an error — that produced a **false 0.999964**
earlier. A tile frame is `(frames, 3, 256, 256)` and the H token axis is **axis 2**, so a 28-token wide decode is
`(frames, 3, 448, 256)`.

Tools:

```
tools/h3_vae_tiled_decode.sh   tile pool (default 4-way; ~20 s/tile after the readback fix)
tools/h3_stitch_tiles.py       plan-driven spatial + temporal assembly
tools/h3_plan_dump.c           prints h3v_temporal_plan() as CSV (build it, it is the ground truth)
tools/h3_gemm_bench.c          times the tiled GEMM on arbitrary shapes
```

---

## 4. Speed: measured profile and what each fix bought

```
readback (staging cached)      1239 ms/block  ->  10.8 ms        verified cos 0.999992
block                           1.669 s       ->  0.341 s
tile (4-way pool)                66 s         ->  20 s
full clip, 14 tiles              ~20 min      ->  1 m 19.5 s    124 frames, cos 0.999990
```

Clean per-block profile now (`H3_PROF=1`):

```
weights 43.6 ms | qkv stage ~57 ms (gpu 17.8, dl 10.7, deint 11.1, rope+norm 9.5, up 8.3)
mid-block flush 237.6 ms  (attention + out-proj + ff1, ONE submission)
```

**GEMM kernel throughput, measured on the real shapes** (`h3_gemm_bench.exe`):

```
M=1797 N=2048 K=2048 (out-proj)   5.082 ms   2966 GFLOPS
M=1797 N=1797 K=  64 (QK^T)       0.257 ms   1610 GFLOPS
M=1797 N=  64 K=1797 (AV)         0.359 ms   1151 GFLOPS
```

Two conclusions from that table:
* attention expressed as two GEMMs costs **32 × (0.257 + 0.359) = 19.7 ms**, versus the bespoke attention
  shader's **385 ms** (~19×), and it removes the `groupshared[3141]` ceiling;
* the out-proj GEMM is **5.08 ms standalone but 84.5 ms as a block phase** — 16× of that phase was
  submit/wait harness, which is why batching it into one submission cut the mid-block segment 494 → 237.6 ms.

Method rule: **when a phase costs X and its kernel alone costs X/16, the phase is measuring the harness.**

---

## 5. Batching: how it works now

`wubumm_vk_record_begin(ctx)` / `wubumm_vk_record_flush(ctx)` in `src/wubumm_vk2.{h,c}`. While a session is
open, `wubumm_vk_dispatch()` **records** into one `wubumm_vk_batch` instead of submitting. Two sessions per
block, because the qkv readback needs results:

```
block start : record_begin -> [rmsnorm, qkv gemm, bias add] -> flush -> download/deinterleave/rope/upload
after upload: record_begin -> [attention, out-proj, ff1, swiglu, ff2, residuals] -> flush
```

**The qkv download is the only reason for a mid-block flush.** Put deinterleave + rope + qk-norm on the GPU and
the whole block becomes one submission — that is the single highest-value edit outstanding, and it also makes
attention-as-GEMM free to slot in (one more dispatch in the same buffer).

---

## 6. The "everything is a GEMM" plan, with shapes and expected wins

Ordered by measured value per unit of work. Shapes are for one tile (N=1797, d=2048, ff=8192, heads=32,
head_dim=64).

| step | today | as GEMMs | expected |
|---|---|---|---|
| qkv projection | 17.8 ms (already a GEMM) | keep | — |
| deinterleave + rope + qk-norm | **~20 ms CPU + 88 MB round-trip** | 2 small kernels (rope+norm fused, per-head RMS) | round-trip to ~0, whole block one batch |
| attention | **385 ms** | `KT=transpose(K)`, `S=Q@KT` (1610 GFLOPS), `P=softmax_rows(S)`, `OUT=P@V` (1151 GFLOPS) | **19.7 ms** (+ softmax pass) |
| out-proj | 5.08 ms kernel | already a GEMM | — |
| fc1 / fc2 | in the 237.6 ms flush | already GEMMs | batching only |
| residuals / bias / swiglu | small kernels | fold into GEMM epilogues (bias/scale-residual) | fewer dispatches |
| layer norms | small kernels | fuse with the following GEMM's A-load | one dispatch less per norm |

Kernels for attention-as-GEMM **already exist and are registered**:
`src/vulkan/h3_vae_transpose_k.slang` (1688 B SPIR-V) and `h3_vae_softmax_rows.slang` (4580 B), registered as
`h3_vae_transpose_k_shader` / `h3_vae_softmax_rows_shader`. They are not yet wired into the block.

Wiring notes so nobody rediscovers them the hard way:
* `gemm_tiled.slang` push constants are `{M, N, K, offset_A, offset_B, offset_C}` — **element offsets, no
  leading dimension**. A per-head GEMM needs that head's Q/K/V contiguous, so repack to **head-major** after the
  rope step (same 14.7 MB per tensor; the upload does not grow). Alternatively add an `lda` parameter to the
  shared GEMM kernel.
* score/prob scratch is `N*N` floats = 12.9 MB each at N=1797; process a few heads at a time rather than all 32.
* gate every change on `cos >= 0.999` against `build/c11_outproj0.bin`, and assert shapes before any cosine.

---

## 7. CPU as memory accelerator / multiplexer

The CPU should own staging, ordering and scheduling — never arithmetic. Concretely, the CPU's jobs are:

1. **Page-cache reads + pinned staging** for weights (`H3_STG_CACHED=1` already measured bit-identical and
   13.2 vs 4.3 GB/s).
2. **Prefetch the next block's weights** while the current block's dispatches are in flight — the record/flush
   split already gives a natural overlap window.
3. **Multiplex tiles**: 4-way is the measured optimum on this Ryzen 5 3600. 6-way was *slower* (GPU 30% util,
   throughput 50 s/tile vs 19 s/tile) because the per-block host path occupies a core, and one 6-way run
   segfaulted. Do not exceed physical cores while any host-side work remains in the block.
4. Once rope/norm move to the GPU, re-measure the pool size — the CPU stops being the contended resource and a
   wider pool may become correct.
5. **Never** quote a bandwidth without bytes and time on the same line, and verify VRAM with `nvidia-smi`
   rather than assuming.

---

## 8. Build + verify recipe

```bash
# decoder (MSVC + Vulkan SDK 1.4.357.0)
cmd //c build_h3_vae_gpu_v3.bat          # -> build/h3_vae_gpu_v3.exe

# frames + plan + bench
gcc -std=c11 -O2 -Isrc -o build/h3_vae_frames_c11.exe tools/h3_vae_frames_c11.c src/wubumm_vae_temporal.c -lm
gcc -std=c11 -O2 -Isrc -o build/h3_plan_dump.exe     tools/h3_plan_dump.c     src/wubumm_vae_temporal.c -lm
cmd //c build_gemm_bench.bat

# one tile, 36 blocks, then frames, then the numeric gate
./build/h3_make_take.exe build/tile0_raw.bin --h 16 --w 16
./build/h3_vae_gpu_v3.exe <vae.safetensors> build/tile0_raw.bin_vae_in.bin build/tile0.bin 36 7 16 16
./build/h3_vae_frames_c11.exe build/tile0.bin build/tile0.f32 7 16 16
# compare to build/pytile_raw.f32 -> expect cos >= 0.999
```

Profiling switches: `H3_PROF=1` (phase timings), `H3_DBG_ATTN=1` (qkv rms, scale rms), `H3_DUMP_BLOCK0`,
`H3_DUMP_ATTN`, `H3_DUMP_X0`, `H3_DUMP_ROPE`, `H3_DUMP_QKV`, `H3_FRAME_MANIFEST=1`.

Process hygiene: tile pools spawn child engine processes; `taskkill //F //IM` does **not** work through MSYS —
use `cmd.exe /c "taskkill /F /PID <pid>"`. Before rebuilding, kill any `h3_vae_gpu_v3.exe` or the linker fails
with `LNK1104`. Leftover pools also recreate stale tiles.

---

## 9. Hazard checklist before editing anything

* [ ] Did I regenerate the embedded `*_shader.h` after editing the `.slang`?
* [ ] Does the `register_shader` push size equal the shader's declared param count?
* [ ] Are buffer views built with **designated initialisers**?
* [ ] Does any cosine compare arrays whose shapes I have **asserted** first?
* [ ] Did the change alter a number that should be identical? Identical-to-6-decimals after a real change means
      the knob is inert — not that it needs more tuning.
* [ ] Is a phase's cost dominated by submit/wait rather than arithmetic? Check with `h3_gemm_bench` first.
* [ ] Is the reference hook capturing the stage I think it is? A module hook captures the module's `forward()`,
      not the inner sub-op (this cost a full detour chasing a "broken" attention that was fine).

---

## 10. Part-by-part profile: what is measured, what is still a guess

Honest split. Every number in the "measured" column came from `H3_PROF=1` on a 7x16x16 tile with 36 blocks.

| part | measured | note |
|---|---|---|
| weight upload (per block) | 43.6 ms | 36 blocks' weights, prefetch candidate |
| qkv GEMM + bias | 17.8 ms | already a GEMM; ~2966 GFLOPS class |
| qkv readback | 10.7 ms | 44.2 MB at ~4 GB/s after the cached-staging fix |
| deinterleave (CPU) | 11.1 ms | **delete me** — move to GPU |
| rope + qk-norm (CPU) | 9.5 ms | **delete me** — fuse with rmsnorm/head-norm shader |
| q/k/v upload | 8.3 ms | disappears with the same change |
| attention | inside the 237.6 ms flush | bespoke kernel measured at 385 ms standalone earlier; GEMM form = 19.7 ms |
| out-proj GEMM | inside flush | 5.08 ms standalone |
| fc1 + swiglu + fc2 | inside flush | unprofiled individually — **unknown**, do this next |
| residual scale/add (x2) | inside flush | unprofiled — small kernels, fold into epilogues |
| rmsnorm1 / rmsnorm2 | inside flush | unprofiled — fuse into the following GEMM's A-load |
| norm_out LayerNorm + proj_out | not per-block | once per tile |
| pixel finalise | not per-block | once per tile, CPU, 22 frames |

So the flush is 237.6 ms total and its internal split is **not yet measured**. Splitting it is the next
profiling job and it is cheap: add a `record_flush` boundary between attention and out-proj, and between out-proj
and ff1, then read the three numbers. Do that before optimising anything inside it — the GEMM bench proved a
phase can be 16x its kernel time, and the only way to know is to measure.

### Mapping every part to a GEMM (or a fused epilogue)

```
rmsnorm(x) * gamma           -> epilogue of the consuming GEMM's A-load (both norms)
qkv projection               -> GEMM (already)
deinterleave + rope + qk-norm-> two kernels: [per-head gather + rope + RMS] and nothing else
attention                    -> KT=transpose(K); S=Q@KT; P=softmax_rows(S); OUT=P@V   (kernels registered)
out-proj                     -> GEMM with bias + scale-residual in the epilogue (already batched)
fc1                          -> GEMM
swiglu                       -> elementwise, fused into fc2's A-load (single dispatch saved)
fc2                          -> GEMM with scale-residual epilogue
norm_out + proj_out          -> LayerNorm kernel + GEMM, once per tile
pixel finalise               -> elementwise, fuse into the unpatchify pass
```

The end state is a block made of ~8 dispatches, all recorded into ONE command buffer, with exactly one host
round-trip removed (the qkv readback), and the CPU doing only staging, prefetch and tile scheduling.

### Parallelisation strategy once everything is a GEMM

* Dispatches inside a block are dependent, so the parallelism is **across tiles**, not inside a block — the
  4-way tile pool is already that, and it is the measured optimum while host work remains.
* Once the host round-trip is gone, the block is a pure GPU submission; then two things become legal that are
  not today: (a) wider tile pools (re-measure, the CPU contention that made 6-way slower disappears), and
  (b) splitting the two spatial tiles of the same chunk across two queues, since they are independent.
* Do not add multi-queue GEMM overlap before the kernel is efficient: the literature puts two concurrent GEMMs
  at ~10% (arXiv 2409.02227), which is noise next to the 19x still sitting in attention.

## 11. GPU-side qkv post-processing: block is now ONE batch (verified)

New kernel `src/vulkan/h3_vae_qkv_post.slang` (5152 B SPIR-V, registered as `h3_vae_qkv_post_shader`,
6 buffers, push 6): one workgroup per (token, head), 64 threads over the head dims. It performs, in one pass,
the whole host round-trip we used to do on the CPU:

    deinterleave qkv -> per-head RMSNorm (eps 1e-5, no affine) -> split-half rope -> q, k, v

v passes through untouched; threads `d < ROT/2` rotate the pair `(d, d + ROT/2)`; dims `>= ROT` pass through
unrotated. The rope tables are uploaded ONCE (they depend only on the tile geometry).

Measured (36 blocks, tile 7x16x16):

    H3_GPU_QKV=0 (host path)   block 0.341 s, two record batches, 88 MB PCIe, ~20 ms CPU
    H3_GPU_QKV=1 (GPU path)    block 0.309 s, ONE record batch, no PCIe, no CPU stage
    output                      cos 0.999992, rms 0.8068 vs 0.8069   (identical either way)

Why this matters beyond the 10%: with no host round-trip the block is a single submission, so
(a) the ~34 ms `record_flush` overhead measured in the split profile is paid once instead of twice, and
(b) attention-as-GEMM can be dropped in as three more dispatches in the SAME batch -- its 19.7 ms of kernel
time lands inside a submission that is already open, with no extra synchronisation.

Split profile that motivated it (H3_SPLIT=1 forces a flush at each boundary):
    attn 208.2 ms | out-proj 39.1 ms | ff1 16.6 ms -- and out-proj's kernel alone is 5.08 ms, i.e. a flush
    costs ~34 ms, which is why fewer flushes is worth more than any single kernel tweak right now.

Default remains H3_GPU_QKV unset (host path) until the GPU path is exercised across the full clip.

## 12. Research: when materialised attention is the right answer (and when flash is)

Sources: Dao et al. FlashAttention (2022) IO analysis and its 2026 retrospectives; FlashAttention IO-analysis
notes at d=64; FlashAttention-4 (arXiv 2603.05451) using hidden 2048 / head_dim 64 -- the exact shape family
we have.

The rule that decides it is arithmetic intensity versus the machine's FLOP/byte balance:
    FlashAttention reduces HBM traffic by ~M/d^2 (the SRAM/tile ratio), which is the win when attention is
    MEMORY-bound; Dao et al. measure naive attention at d=64 spending 60-80% of wall-clock on S/P traffic.
    On this card in FP32, balance = 11.15 TFLOPS / 496 GB/s = 22 FLOP/byte. Our attention-as-GEMM intensity is
    30.9 FLOP/byte (measured: 0.827 GFLOP per head against 26.8 MB), i.e. just ABOVE balance -> compute-bound,
    and the GEMM bench confirms it by sustaining 1151-1610 GFLOPS on exactly these shapes.

So at N=1797, d=64, fp32 on a 2080 SUPER, MATERIALISED attention-as-GEMM is the correct choice: the score
matrix costs 2.1 ms of traffic against 9-16 ms of compute. Flash-style tiling would buy little here.

That flips the moment we move to FP16 tensor cores: balance becomes 89.2 TFLOPS / 496 GB/s = 180 FLOP/byte,
materialised attention then becomes deeply memory-bound, and flash tiling (online softmax, 64-256 wide blocks --
our BM=BN=64 already matches the usual choice) becomes mandatory rather than optional.

Sequencing consequence: GEMM-attention first (fp32, now), flash only when fp16/tensor cores land. Doing flash
in fp32 now would optimise the smaller term.

## 13. Regression caught at clip scale: GPU qkv path is slower in the pool
Per block in isolation H3_GPU_QKV=1 measures 0.309 s vs 0.341 s. But the 14-tile clip at 4-way took
**3 m 22 s with it enabled versus 1 m 19.5 s without** (per-tile 33 s vs 21 s). So the GPU path hurts once four
tiles contend, most likely because the extra dispatch per head-block serialises against the other processes'
submissions while the host path was overlapping CPU work with GPU work across tiles.

Default therefore stays H3_GPU_QKV=0, and the honest next test is a concurrency sweep (the same flag at 1, 2 and
4 tiles) rather than assuming per-block timings compose into pool throughput. This is the second time this
session that an optimisation looked good in isolation and lost at scale -- measure at the level you ship.

## 14. Two values per register: f16 storage GEMM measured 1.7x (the boss's hi/lo point)

New `src/vulkan/gemm_tiled_f16.slang` (8848 B SPIR-V, registered as `gemm_tiled_f16_shader`, 3 buffers,
push 6, same contract as `gemm_tiled`): A and B are `half` in global and in groupshared memory, accumulation
stays `float`. Half storage does two things at once -- it packs two values into every 32-bit register (the 2x
fp16 rate on Turing: 22.30 vs 11.15 TFLOPS FP32-accumulate) and it halves the bytes of every A/B load, which
doubles arithmetic intensity. Which half of a register holds which value is endianness-determined, so the kernel
reads `half` and lets the compiler emit paired loads; nothing in it depends on host byte order.

Measured with build/h3_gemm_bench.exe (same buffers, same seeds, only storage differs):

    M=1797 N=2048 K=2048   f32 5.080 ms / 2967.6 GFLOPS   f16 2.950 ms / 5110.3 GFLOPS   1.72x
    M=1797 N=1797 K=  64   f32 0.337 ms / 1227.7 GFLOPS   f16 0.333 ms / 1242.4 GFLOPS   0.99x
    M=1797 N=  64 K=1797   f32 0.414 ms /  999.1 GFLOPS   f16 0.298 ms / 1387.2 GFLOPS   1.39x

So the win is where the k-loop is long (the projections: qkv and out-proj, and fc1/fc2 at K=2048), and it is
neutral at K=64 where the kernel is dominated by fixed costs rather than streamed bytes. Attention-as-GEMM at
f16 is 32 x (0.333 + 0.298) = 20.2 ms, essentially the same as f32, so f16 pays off in the projections rather
than in attention.

Next step this unlocks (not yet done): the checkpoint is ALREADY fp16 (`minimax_h3_video_vae_fp16.safetensors`),
but the engine widens every weight to f32 on upload. Keeping weights f16 end-to-end would halve the 44 MB per
block weight traffic -- measured at 43.6 ms of the 309 ms block -- and let every projection run on this kernel.
Gate it exactly like everything else: cos >= 0.999 against the f32 path on a real block, not on random data.

## 15. f16 GEMM rollout: correct, but the conversion is eating the win (measured, not yet fixed)

H3_F16QKV=1 is numerically identical to the f32 path (cos 0.999992, rms 0.8068 vs 0.8069) and the f16 kernel
itself is 1.72x faster at K=2048. But the block got SLOWER, and the numbers say exactly why:

    f32 path                     block 0.360 s   weights 47.4 ms
    f16 path, both copies up     block 0.356 s   weights 70.3 ms    <- wasted f32 upload
    f16 path, f32 upload skip    block 0.374 s   weights 63.5 ms    <- host packing cost

Uploading half the bytes made weights SLOWER (47.4 -> 63.5 ms) because `pack_half()` runs on the CPU for
12.6 M elements per block (`3 * 2048 * 2048`). The conversion is doing more work than the traffic it saves.

The real fix is not a faster packer, it is not converting at all: **the checkpoint is already fp16**
(`minimax_h3_video_vae_fp16.safetensors`). Our loader calls `wubumm_st_get_f32()` on every tensor, which widens
f16 -> f32 (halving nothing, doubling host memory), and then we pack f32 -> f16 again. That is two conversions
to arrive back where the file started.

Do this instead: add `wubumm_st_get_f16()` (or a raw-bytes accessor) so the tensors are uploaded as the bytes
that are already in the file. That removes both conversions, halves host staging, and halves every upload --
and it applies to ALL projections at once (qkv, out-proj, fc1, fc2), which is the project-wide f16 rollout, not
just one GEMM. Gate stays cos >= 0.999 per stage.

Until that lands, H3_F16QKV stays OFF by default: it is correct, and it is slower.

## 16. Zero-copy fp16 weights: the f16 rollout finally pays (0.353 -> 0.334 s)

`wubumm_st_get_f16_raw()` returns a pointer straight into the safetensors mmap -- no widening, no packing, no
copy. With `H3_F16QKV=1` the qkv weight is uploaded as the bytes already in the file and the GEMM runs on the
f16 kernel with f32 accumulation. The f32 staging array for that tensor is not even allocated.

    f32 path           block 0.353 s   weights 41.6 ms   compute 311.1 ms
    f16 zero-copy      block 0.334 s   weights 40.6 ms   compute 293.5 ms     (-5.4% block, -5.7% compute)
    output             cos 0.999992, rms 0.8068 vs 0.8069   (identical to f32)

Three attempts to get here, and the two failures are the lesson:
  1. upload both f32 and f16 copies        -> slower (70.3 ms weights)
  2. pack f32 -> f16 on the host per block -> slower still (63.5 ms; 12.6 M elements of CPU work per block)
  3. zero-copy the f16 that was already in the file -> faster, and the only version worth keeping

The general rule: **when a cheaper representation already exists in the source file, converting it twice is a
cost with no destination.** Extend the same accessor to out-proj, fc1 and fc2 to get this on every projection.

## 17. A patch that silently no-ops is as dangerous as a wrong push constant

Attempting to extend zero-copy f16 to the out-proj GEMM produced **cos 0.960178** against a clean 0.999992
baseline. The cause was not precision and not the f16 kernel:

* the edit that rewired the *dispatch* never matched its anchor, so it silently did nothing (`str.replace`
  with no assertion);
* the edit that changed the *upload* did match, so with `H3_F16OUT=1` the weights were uploaded only into the
  half buffer while the still-f32 GEMM read `gpu_bout_w`, which was **never filled** -- uninitialized VRAM as
  weights. Deterministic, repeatable, and completely unrelated to fp16.

Two rules from this:
1. **Every scripted source edit must assert that it changed something.** A no-op `replace` that prints
   "wired" is the same failure class as registering a 6-uint shader with `push_size 4`: silent, and it makes
   the next measurement meaningless. (The qkv f16 path was verified; the out-proj one never existed.)
2. **A buffer that a dispatcher reads must be filled on every path that reaches it.** Skipping the f32 upload
   because "we will use the half copy" is only safe once the f32 consumer is actually gone.

State now: `H3_F16QKV=1` verified (0.334 s, cos 0.999992). `H3_F16OUT` exists but the out-proj GEMM is NOT
wired to it -- the f32 weight buffer is always filled, so the flag is inert and harmless. Wiring it properly is
a fresh, small job with the acceptance test being cos >= 0.999 on a real tile.

## 18. Correction: the 1m19.5s clip number was impossible; the pool is already near-optimal

Measured on an idle, unthrottled card (1635 MHz of 2130 max, 47 C, 52 W, 5% util):

    single tile, alone           19 s      (36 blocks x ~0.33-0.34 s = 12.2 s of pure GPU + load/IO)
    14 tiles at 4-way, clean     200 s     (was reported as 1m19.5 s -- see below)
    per-block invariant          0.339-0.358 s, unchanged across all of today's edits

14 tiles x 19 s is **266 s of GPU-bound work**. Four concurrent processes on ONE GPU cannot finish that in
80 s; the old "1m19.5 s / 21 s per tile" figure therefore cannot be a complete 14-tile decode -- it has the same
shape as the 6-way run that printed "ALL TILES DONE: 8 tiles": a wall-clock measurement of an incomplete pool.
It is retracted. The number to quote is: **19 s per tile, 200 s for a 14-tile clip at 4-way.**

What this settles:
* The pool is at **266/200 = 1.33x effective serialisation benefit**, i.e. it is already close to the ceiling
  for GPU-bound work -- adding processes cannot help, and 6-way was worse (it lost tiles).
* The real cost is the **block**: 36 blocks per tile at ~0.34 s. Everything else is noise around it.
* Therefore the only road to a faster clip is a faster block: f16 (qkv verified -5.4%), attention-as-GEMM
  (5.08 ms kernel vs 208 ms phase), fewer flushes, and the unbuilt `h3_attn_gemm_block`.
* Any wall-clock figure must come from a run whose tile count is verified **and** whose GPU was not shared with
  my own concurrent profiling -- both of today's bogus numbers came from runs that violated one of those.

## 19. Attention-as-GEMM: 1.8x faster, NOT yet correct (cos 0.9616) -- three suspects, dumps broken

Wiring the long-dormant `h3_attn_gemm_block()` behind `H3_ATTN_GEMM=1` gives a real, large speedup:

    bespoke attention shader   block 0.339 s   ff1 phase 243.7 ms   tile 19 s
    attention-as-GEMM          block 0.188 s   ff1 phase  82.8 ms   tile 14-15 s     (1.8x block)

But it does not reproduce the reference: **cos 0.961579** against the f32 baseline's 0.999992. So it stays
default-OFF until it is exact. "1.8x faster and slightly different" is not a win, it is a different model.

Found and fixed along the way (both real, both kept):
* `h3_vae_softmax_rows` had **no 1/sqrt(head_dim) scale** at all -- three passes (max, sum, normalise) all read
  raw scores. Added `params[1] = asuint(scale)` and scaled in all three passes; push_size 1 -> 2. The bespoke
  attention shader scales, the GEMM path did not, so scores were 8x too large at d=64. Cos moved only
  0.962472 -> 0.961579, so **scaling was not the main defect** -- it was still a genuine bug worth fixing.
* `H3_DUMP_ATTN` wrote **all zeros** for BOTH paths once record-batching landed: the dump downloaded a buffer
  whose dispatch had only been RECORDED, never submitted. Added `wubumm_vk_record_flush()` before the download
  -- and it STILL returns zeros, so the readback itself is also broken under record mode and the debug path
  needs its own fix before any per-head comparison is possible.

Remaining suspects, in order, for the 0.9616:
1. **`h3_vae_transpose_k` convention.** It is called with `{HD, N}` to turn a head-major `v` of shape `[N][HD]`
   into `[HD][N]` for the GEMM's `B = [N_out][K]` contract. If the kernel's params mean "source is [D][N], give
   me [N][D]" then the source shape is transposed the wrong way and V is scrambled while Q/K stay correct --
   which would leave most of the signal intact, exactly as observed.
2. **per-head view offsets.** `head_bytes = N*HD*sizeof(float)` assumes the repack emits `[head][N][HD]`; if it
   emits `[N][head][HD]` the views slice the wrong axis.
3. **repack direction flag.** `rp[4]=0` token->head-major and `=1` the reverse; if the semantics are inverted
   the output repack undoes the input repack.

Method that would settle it in one run (blocked by the dump): dump Q, K, V, scores and probs for head 0 only and
compare each stage against a numpy reference -- the same isolate-then-compare ladder that found the Q6_K and
stride bugs. Fix the dump readback first; do not guess at the transpose convention from reading the kernel.

State: `H3_ATTN_GEMM` default OFF, baseline verified 0.999992, and the 1.8x is waiting behind a correctness fix
worth roughly 5 s per tile (19 -> 14 s) -- the biggest single win currently on the table.

## 20. Attention-as-GEMM is BIT-EXACT in isolation; the block still lands at 0.9915 (1 block) -- next trap named

Isolate-then-compare did its job: with per-stage dumps actually working, the attention stage of the GEMM path
is **exact**:

    attn_true_ref (bespoke shader)  vs  attn_gemm_rec (32 per-head GEMMs, batched)
    overall cos 1.000000, maxdiff 0.00000, every one of 32 heads 1.00000

So the transpose convention, the repack direction, the per-head view offsets, the 1/sqrt(d) scale and batch
coherence are all CORRECT for attention. None of the three suspects from section 19 was guilty.

Yet the finished block still diverges, deterministically:
    1 block, gemm     vs  1 block, baseline   cos 0.991550  maxdiff 1.236
    1 block, gemm, no-record                  cos 0.991550   (identical -- NOT a race)
    36 blocks                                 cos 0.862918   (identical with and without record)

Identical to six decimals across record/no-record means the difference is **deterministic code-path, not
scheduling**. Since the attention output feeding out-proj is provably identical, the difference must be in what
runs around it. The named next step: dump the block output immediately after out-proj on both paths and diff --
that splits "attention is fine but its result is not the thing out-proj reads" from "out-proj/ff diverge".

Diagnostic plumbing added this pass (all kept, all useful):
* `H3_DUMP_ATTN` now calls `wubumm_vk_record_flush()` before the download (a recorded-but-unsubmitted dispatch
  downloads as zeros), and `H3_NO_RECORD=1` disables batching entirely for stage-level debugging.
* Beware the env-var trap that cost a cycle here: `H3_ATTN_GEMM=` (empty) is STILL SET -- `getenv` returns "".
  One "reference" dump was actually the GEMM path for exactly this reason. Use `env -u VAR` for a true baseline.
* Batch barrier destination mask now includes `VK_ACCESS_SHADER_WRITE_BIT` (write-after-write ordering), which
  the READ-only mask did not cover; this did not change the result but is correct.

Status unchanged where it counts: `H3_ATTN_GEMM` default OFF, baseline 0.999992, and the measured 1.8x
(0.339 -> 0.188-0.195 s/block, tile 19 -> 14 s) is waiting behind a deterministic post-attention difference.

## 21. SOLVED: attention-as-GEMM is bit-exact and 1.98x faster end to end (default ON)

The bug was a **swapped dispatch grid**, not the maths, not the batching, not precision:

    dispatch(vk, g_sh_transpose_k, b3, 2, pt, 2, (N + 15) / 16, (HD + 15) / 16, 1);
                                                        ^^^^^^^^^^^^^  ^^^^^^^^^^^^^^
    shader reads tid.x as d (0..HEAD_DIM) and tid.y as n (0..N)  ->  x must span HD, y must span N

With them swapped, `V^T` was only materialised for **64 of 1797 keys**; the remaining 1733 entries of the `vt`
buffer kept whatever was there before, and `P @ V^T` summed 1733 stale values. The attention output therefore
came out at **0.0995 of the correct amplitude** (rms 0.1034 vs 1.0405) -- a 10x attenuation, not garbage,
which is exactly why it looked like "probably a scaling issue" and cost a long detour.

Verified after the one-line fix, in this order:
    attention stage only     cos 1.000000  maxdiff 4.1e-5  (vs the bespoke shader's output)
    full 36-block tile       cos 0.999992  rms 0.8068 vs 0.8069
    14-tile clip stitched    cos 1.000000  maxdiff 4.1e-5  vs the previously verified clip, 124 frames

Speed, all on the same idle card:
    block            0.339 s -> 0.192 s          (-43%)
    tile (alone)     19 s    -> 14 s
    14-tile clip     200 s   -> 101 s            (-49%, 1.98x)
    attn/ff1 phase   243.7 ms -> 84.8 ms

`H3_ATTN_GEMM` is now **default ON**; `H3_NO_ATTN_GEMM=1` restores the bespoke shader.

### The three false conclusions this bug produced, and what broke them
1. *"The transpose convention is wrong"* (section 19 suspect 1) -- it was right; the **grid** was wrong. Reading
   a kernel's params without reading its **thread-index convention** is not verification.
2. *"Attention is bit-exact"* (section 20) -- FALSE. The dump lived inside the `else` branch of the new
   if/else, so the GEMM path never wrote the file and the comparison used the **previous run's stale dump**,
   a perfect 1.000000 against itself. Caught by deleting the dump before the run and noticing it was never
   recreated. **A dump that is not recreated is not evidence.**
3. *"The GEMM kernel is wrong at K=1797"* -- the kernel was verified exact on all three real shapes after
   adding the missing CPU reference to the bench: cos 1.000000, ratio 1.0000 at (1797,64,1797), (1797,1797,64)
   and (1797,2048,2048). **A bench that only measures speed cannot clear a kernel of a correctness charge.**

Method that actually found it: stage-by-stage dumps made to work under record mode, compared against a true
`env -u` baseline, until the first stage that disagreed was a 10x amplitude error -- then the amplitude ratio
(sqrt of the fraction of surviving terms) pointed straight at a partially-written buffer.

## 22. fp16 weights for qkv + out-proj are default ON: block 0.339 -> 0.179 s

With attention fixed, the remaining block cost was weights (45 ms) + GEMMs. Both qkv and out-proj now upload
**zero-copy fp16** straight from the safetensors mmap (`wubumm_st_get_f16_raw`), run `gemm_tiled_f16` with f32
accumulation, and skip the f32 upload entirely. Verified on a real tile: **cos 0.999992**, rms 0.8068 vs 0.8069.

    block        0.192 -> 0.179 s   (weights 43.3 -> 40.3 ms, compute 147.0 -> 139.0 ms)
    cumulative   0.339 -> 0.179 s   (1.89x) with attention-as-GEMM + fp16 weights
    clip         124 frames, cos 1.000000 vs the verified reference

Switches: `H3_NO_F16QKV=1`, `H3_NO_F16OUT=1` restore the f32 paths. Still f32 and still the bulk of the traffic:
fc1/fc2 (the FF weights are the largest tensors) -- that is the next f16 target, and it needs an activation cast
for the swiglu output the way out-proj needed one for the attention output.

## 23. The "interlaced pirate-TV" clip was a TRANSPOSED RENDER, and the stitch is now C11

Two separate things, and only one of them was ours.

**1. The render transposed H and W.** `h3_stitch_tiles.py` writes the canvas as
`(frames, 3, H*16, W*16)` = `(124, 3, 448, 256)`: **axis 2 is HEIGHT**. The video was built with
`reshape(-1, 3, 256, 448)`, i.e. H and W swapped. Same element count, so nothing errored, and the result reads
as scanlines -- exactly "bad tuning into pirate TV". Read correctly, the very same bytes match the torch
reference at **cos 0.9996** on the canvas and **0.999967** on the tile. The data was never wrong; the reader was.
This is the second time this specific trap has fired (the script's own docstring warns about it, and the earlier
false 0.999964 came from the same family of error). Dimensions are now PRINTED by the stitcher for that reason.

**2. The pipeline is C11 now.** `tools/h3_stitch.c` (mode `stitch`) replaces `tools/h3_stitch_tiles.py`
bit-for-bit where it matters: **cos 1.000000, maxdiff 5.96e-08** against the Python output, after matching the
spatial cross-fade ramp exactly (`y/blend`, not `(y+0.5)/blend`). `mode rgb24` replaces the Python float->byte
step. No Python remains between the decoded tiles and the encoder. Build: `build_stitch.bat`.

**3. The checkerboard/lattice is UPSTREAM -- proven, not assumed.** Zoomed 96x96 crops of the same region, torch
reference on the left and our C11 decode on the right, are pixel-equivalent (**cos 0.999941**): *both* carry the
identical lattice. So the texture is in the **latent**, not in the decoder, not in the tiling, not in the stitch.
It belongs to the known upstream family (flat cel-shaded rendering / hatching from ~frame 12) and the suspect
stays the few-step sampler / conditioning, not the VAE. Related prior recorded against this: "Same Seed,
Different Picture?" (HF 2611.30728) and the Variable Clock note -- per-latent time is conditioning in H3.

## 24. "Creepy man mosaic face" is a 1-STEP LATENT, not a decoder bug -- proven with torch

The clip everyone is judging was decoded from `build/bench_f16.bin`, and `.hermes/NEXT_STEP_convrot_gpu.md:35`
says exactly what that file is:

    "cos >= 0.999 on the 1-step latent vs build/bench_f16.bin (seed 42, T=37, same text)"

It is a **one-step** sampling gate artifact -- a file created to prove the engine matches, never to look good.
A 1-step flow sample is a mosaic: per-token independent output heads plus no denoising trajectory produce
exactly the grid-like/checkerboard look at token boundaries that arXiv 2611.17336 describes, and high CFG in a
few-step sampler over-saturates on top of it (arXiv 2601.18577).

Proven, not argued: the SAME latent decoded by **ComfyUI's own H3 VAE under torch** (tools/comfy_vae_decode.py,
torchaudio stubbed) is equally broken -- horizontal wrap and striping. Our C11 decode of a single tile matches
that reference at **cos 0.9999**; the whole-frame difference (0.716) is tiling-vs-whole-decode on a latent that
is already garbage, not a decoder fault. Both images are side by side in `build/inspect/latent_is_bad.png`.

Consequence for judgement: **no picture-quality conclusion can be drawn from any clip built off this latent.**
The decoder, the tiling, the fp16 weights and attention-as-GEMM are all verified against references on real
data. The next quality step is upstream: sample with a real step count and a sane CFG, then decode that.

### Geometry, corrected and now enforced
The latent is `(C=24, T, H=16, W=28)`: the frame is **256 x 448 landscape** and the **28-token W axis is the one
that gets tiled**. `h3_stitch.c` now splits and blends along **WIDTH**. Both earlier renders were wrong in
opposite ways -- laying tiles down height gives a portrait frame with a transposed picture, which is what made
the clip read as an interlaced pirate-TV signal. The stitcher prints `Wpx x Hpx` for exactly this reason.

## 25. Decoder parity holds on a RAW latent too; the latent is the problem. Plus a comparison trap.

Ran the whole chain on a fresh 8-step sample (`build/out_auto8.bin`, prompt "a man's face...", seed 42, T=7):

* our C11 decode of the raw latent and **ComfyUI/torch decoding the same RAW latent** produce the **same** blocky
  picture -- decoder parity is confirmed a third time, now on a latent nobody has touched.
* the latent is **smooth**, not noise: neighbour correlation 0.958 (H), 0.973 (W), 0.877 (T), rms 2.45. So the
  picture is not "the sampler failed to denoise"; it decodes to 16-px cells that look like posterisation.
* therefore the defect is in what the sampler produced, not in how either decoder renders it.

**Comparison trap worth never repeating:** `h3_make_take` UN-denormalises the engine's latent using the VAE's
own `latents_mean/std`, and ComfyUI denormalises again internally. Feeding `<latent>_vae_in.bin` to
`tools/comfy_vae_decode.py` therefore double-denormalises and clips to white -- which is exactly the blocky look
I first blamed on the decoder. **Hand the reference tool the RAW engine latent** (`build/out_autoN.bin`), let it
do its own normalisation, and only compare like with like.

**Step count:** `tools/h3_take.c:140` defaults to `steps = 2`, and the checkpoint is
`minimax_h3_pi2step_f16.safetensors` -- a **2-step distilled** model. Sampling it at 1 step (the bench latent) or
8 steps is out of its trained trajectory. The intended setting is 2, which is what the default expresses and
what the next experiment tests.

Plumbing fixed this pass (all real defects, all committed):
* `h3_take` runs each stage from `build/_take_stage_N.bat` -- a prompt containing an apostrophe ("a man's face")
  previously died with "The system cannot find the path specified" before the child ever started.
* `h3_vae_tiled_decode.sh` no longer hardcodes `T=37; H=28; W=16` (which was also the swapped geometry). T/H/W
  are arguments, verified against `(filesize/4 - 2)/24` tokens, and a mismatch is a hard error.
* the tile script tiles the **WIDTH** axis now (`z[t0:t0+CH, :, w0:w0+TILE, :]`), matching the real
  (C, T, H=16, W=28) geometry.

## 26. 2 steps = a real face; 8 steps = junk. The checkpoint is 2-step distilled and must be sampled at 2.

Same prompt ("a man's face, cinematic portrait, warm rim light"), same seed 42, same T=7/H=16/W=28, decoded by
**ComfyUI/torch on the RAW latent** so the reference does its own normalisation:

    2-step latent  -> a recognisable face: eyes, nose, beard, warm rim light. mean 0.245 sd 0.353
    8-step latent  -> blocky mush, no face
    1-step latent  -> blocky mush (this is what every clip so far was built from)

So `minimax_h3_pi2step_f16` is a **distilled 2-step** model and both 1 and 8 steps fall off its trained
trajectory. That is the whole "creepy man mosaic face" story: the engine was never decoding a finished sample.

Remaining defect, now clearly separated: the 2-step face still carries a **16-px block grid with RGB fringing**,
and it is present in **ComfyUI's own decode** of our latent. Since the reference decoder is the reference, the
latent itself carries token-scale structure it should not -- i.e. the sampler is writing a latent whose layout or
per-token content is not what the VAE expects. Next isolation step (not guessed): obtain a ComfyUI-produced
latent for the same prompt/seed and diff it against ours channel-by-channel and by layout -- a channel
permutation and a spatial layout error both look exactly like this and both are cheap to distinguish that way.

## 27. The remaining weave is a REAL C11-vs-torch divergence on this take -- and the comparison protocol was wrong twice

Two protocol errors first, both mine:

1. **"Chopped and shuffled" = double normalisation.** `VAE.decode()` starts with
   `z = z * latents_std + latents_mean` (comfy/ldm/minimax/vae.py:992-1000). Handing it the engine's RAW latent
   (already denormalised) applies that transform a second time. The correct reference input is the re-normalised
   `<latent>_vae_in.bin`. Judging quality off a double-denormalised decode is judging nothing.
2. **Different VAE files.** `tools/comfy_vae_decode.py` defaults to
   `minimax_h3_video_vae_int8_convrot.safetensors` while our decoder loads
   `minimax_h3_video_vae_fp16.safetensors`, and their `latents_mean` tensors do not even have the same length
   (48 vs 24). Every earlier "torch says X" comparison mixed two models. `build/run_ref.py` now passes the fp16
   checkpoint explicitly so both sides use identical weights and statistics.

With the protocol fixed, the divergence is real and it is OURS:

    same fp16 VAE, same vae_in, T=7 H=16 W=28, frame 11:   cos 0.709909
    frame 0:                                               cos 0.913432
    best-matching reference frame for our frame 11:        cos 0.901 (ref frame 3, no consistent offset)

* today's optimisations are NOT the cause: with `H3_NO_ATTN_GEMM=1 H3_NO_F16QKV=1 H3_NO_F16OUT=1` the output is
  identical to the optimised path (**cos 1.000000** between them), and both differ from torch the same way.
* the residual artifact is **periodic**: 39.5 % of the frame's spectral energy sits at periods <= 4 px, i.e. a
  fine diagonal weave rather than content. That is the signature of an ordering/stride error, not noise.
* the earlier 0.9999 tile agreement was measured on the **bench latent's** 16x16 tiles; it does not transfer to
  this take's 16x28 geometry, which is where the divergence appears.

Next step, named: decode ONE 16x16 tile of this take with both decoders from byte-identical input and diff stage
by stage -- and read the reference's temporal plan (`_decode_temporal_frame_plan`, `_decode_temporal_chunks`,
`token_drop`/`pad_tokens`, vae.py:601-612 and 834-902) against `tools/h3_vae_frames_c11.c` + `src/wubumm_h3_vae.c`.
The weave plus a frame-plan difference is consistent with the token/sub-frame ordering or the temporal padding
being off by a constant, and both are visible in one tile decode.

## 28. Localised: the divergence is TEMPORAL CHUNK OVERLAP, not pixels

One 16x16 tile of the 2-step take, byte-identical input, both decoders (fp16 VAE both sides):

    per-frame cos (ours vs torch, frame 0..21):
    0.92 0.93 0.92 0.93 0.93 | 0.86 0.83 0.84 0.86 0.76 0.73 0.75 0.78 0.68 0.66 0.66 0.70 | 0.94 0.94 0.94 0.94 0.94

    first five frames + last four: mean 0.933
    frames 5..17 (the middle):     mean 0.758

Ends agree, the middle does not. Best-match analysis rules out a frame permutation (best cos anywhere is 0.944, and
the mapping is not a shift). For T=7 the reference splits into **2 temporal chunks** (tokens_chunk_size 5,
token_drop 3 -> token_overlap 2, frame_overlap 20 per vae.py:601-602) and **recomputes/blends the overlap**; the
region that disagrees is exactly that overlap. Our decoder reproduces chunk 0's start and chunk 1's end, and
diverges where the two windows meet.

So the remaining defect is in the temporal chunking, not the spatial decoder (which the earlier 0.9999 tile checks
and today's 1.000000 optimised-vs-plain comparison both support).

Next step, named and narrow: mirror `_decode_temporal_chunks` / `_decode_temporal_frame_plan` /
`_decode_temporal_pad_frames` (comfy/ldm/minimax/vae.py:834-902) in `tools/h3_vae_frames_c11.c` +
`src/wubumm_h3_vae.c` -- specifically pad_tokens, num_chunks, and how the overlap region is recomputed -- and gate
on per-frame cos >= 0.999 for all 22 frames of a single tile.

## 29. CORRECTION to section 28: the temporal plan matches the reference exactly -- the difference is in raw pixels

Read the reference properly before believing my own summary:

    _decode_temporal_chunks(7):  pseudo = 7 + token_drop(3) = 10;  pad = (-10) % 5 = 0;
                                 num_chunks = 10 // 5 - 1 = 1        -> ONE chunk
    clip_z = z[0 : 5 + token_overlap(2)] = z[0:7]                     -> the whole clip
    clip_dec = 28 raw frames (7 tokens x vae_ratio_t 4)
    split_count = 2;  chunk_dec = 5 * 4 = 20
      j=0: frames [0,20)  minus frame_pre_padding(3) = 17 written
      j=1: frames [20,28) minus frame_pre_padding(3) = 5 held, written last
    total = 22

Our plan is **17 main + 5 held = 22**, identical. So section 28's "chunk overlap" conclusion was wrong -- there is
no overlap recompute for T=7 because there is only one chunk. `blend()` never runs.

What the per-frame numbers actually show is a **static-content illusion**: frames 0-4 and 17-21 agree because they
are near-static (any two similar frames score high), while frames 5-16 carry the motion and expose the real
difference. The decoder differs in raw pixel values across the board; the frame selection is fine.

Next step, precise: dump our **28 raw frames before frame selection** and compare them against the reference's
`clip_dec` for the same `clip_z` (call `_adaptive_decode` directly in a small torch probe rather than going through
`decode()`), so pixel generation is compared without the 17+5 selection in the way. Diff raw-to-raw, frame by
frame.

## 30. With the reference's own unpatchify applied to OUR tokens, the error is structured in time

`h3_vae_gpu_v3`'s output file is the **token** buffer `int32{3136,3072}` + `3136*3072` floats, not frames. Reading
it as frames was my error in section 29 and produced the meaningless "static, all frames match ref frame 1" result.

Assembling OUR tokens with the reference's exact unpatchify
(`tok.view(T,H,W,C,pt,p,p).permute(3,0,4,1,5,2,6)`, C=3, pt=4, p=16) and comparing frame-by-frame to the
reference's raw `_adaptive_decode` output:

    frames  0- 3  cos 0.963 0.962 0.962 0.930      token 0
    frames  4- 7  cos 0.922 0.931 0.921 0.894      token 1
    frames  8-11  cos 0.748 0.766 0.756 0.730      token 2
    frames 12-15  cos 0.411 0.431 0.417 0.401      token 3
    frames 16-19  cos 0.115 0.127 0.112 0.103      token 4   <-- collapse
    frames 20-23  cos 0.936 0.946 0.946 0.908      token 5
    frames 24-27  cos 0.869 0.885 0.882 0.862      token 6

Monotone decay across tokens 0-4, collapse at token 4 (**the last token of the 5-token chunk**), then recovery at
tokens 5-6 (the 2-token overlap region). That is a **temporal boundary/padding difference at the chunk edge**, not
a spatial or ordering bug: the unpatchify layout is confirmed correct (it is the reference's own), and the early
tokens agree to 0.96.

Prime suspect, straight from the source: the reference drops trailing tokens before decoding
(`if self.token_drop > 0: z = z[:, :, :-self.token_drop]`, vae.py:830-831, token_drop=3) and pads by repeating the
LAST token (`pad_z = z[:, :, -1:].repeat(1,1,pad_tokens,1,1)`, vae.py:912-913). If our decoder applies neither, or
applies them at the wrong end, the chunk's temporal window is shifted by up to `token_drop` tokens -- worst exactly
at the chunk's last token and invisible in the overlap. Next: instrument our decoder's `z` preparation for T=7 and
compare the tensor it actually decodes against `z[:, :, :-3]` and the padded variant.

Measurement note for whoever repeats this: the token buffer must be assembled with the reference permute before any
frame-level comparison; comparing tokens-as-frames produces plausible-but-meaningless cosines.

## 31. ROOT CAUSE: the reference decoder is windowed, and rope ids are WINDOW-LOCAL with modular wrap

`comfy/ldm/minimax/vae.py:443-500` (class `NonCausalViT3DDecoder`, docstring "Sol-H3-VAE decoder"):

> Attention is local: 16x16-token spatial windows over 5-latent temporal windows (odd layers shift both by half a
> window), plus 5 global tokens per native 5-latent block that attend to their whole block and are visible to every
> window of it. **Rope ids are window-local.** Tokens live in block-major rows.

Constructor defaults: `window=16, block=5, time_shift=2, frames_to_trim=3, num_register_tokens=4` (-> num_global 5),
`ring=2`, `heads=32, dim_head=64`, `rope_theta=100.0`, `rope_dim_ratio=0.75` (rope dim 48), `num_layers=24`.

The rope ids are NOT global normalised positions. They are built per axis with a **modulus and offset**, per pass:

    for s, st in ((0, 0), (window // 2, time_shift)):            # two passes; odd layers use the shifted one
        axes = [ ((arange(n) + o) % m + 0.5) / m * 2 - 1
                 for n, o, m in ((T, st, block), (H, s, window), (W, s, window)) ]
        ids = zeros(...);  ids[block_major_rows] = meshgrid(*axes)
        # global rows keep 0 -> no rotation

So: time coordinate modulus **5** (block) with offset 2 on the shifted pass; height/width modulus **16** (window)
with offset 8 on the shifted pass. Coordinates wrap inside each window and always live in [-1, 1).

**What we do instead (h3_vae_gpu_v3.c:104-125):** global normalised coordinates over the whole latent —
`w = 2*(i+0.5)/lw - 1` with `lw = 28`, `t = 2*(i+0.5)/lt - 1` with `lt = 7` — and a single pass, and full attention
over all tokens. Three divergences at once:

1. **modulus**: ours spans the whole extent (28 / 7), reference wraps at 16 / 5
2. **shift pass**: reference has two id tables (0 and half-window), we have one
3. **locality**: reference attends within 16x16x5 windows plus 5 global rows; we attend globally

This explains the measured decay precisely (section 30): early tokens still agree (their window-local ids happen to
be close to ours), and the error grows with distance as the wrapped ids and the missing window isolation diverge --
collapse near the end of the first temporal block, recovery in the overlap where the latent is nearly duplicate.

Note the CPU path (`src/wubumm_h3_vae.c:485-515`) additionally has the wrong frequency exponent (`2i/48` instead of
the reference's step `2*n_dim/dim` = `2i/16`); the GPU path already carries the fix and a comment recording the
2.75 rad -> 1e-7 angle check. The CPU file is dead code for our takes but must be corrected so it cannot be revived
wrong.

### The work, specified (not started)
1. Build **two** rope id tables per geometry: `(s=0, st=0)` and `(s=window/2, st=time_shift)`, each with the modular
   wrap above; global rows get id 0 (no rotation). Even/odd block layers pick table 0 / table 1.
2. Row layout **block-major**: for each temporal block b (5 latent tokens), its `5*H*W` tokens in (t,y,x) order,
   then its 5 global rows. `starts[b] = min(b*5, T)*H*W + b*5`.
3. Attention per layer over windows: spatial 16x16 (shifted by 8 on odd layers) x temporal 5 (shifted by 2), with
   the block's 5 global rows visible to every window of that block and able to attend to the whole block.
4. `frames_to_trim=3` and the 17+5 frame plan already match (section 29).
5. Gate: per-frame cos >= 0.999 against `build/raw28_ref.f32` for the same take, and the same for a 16x16 tile.

Until (1)-(3) are in, the weave cannot go away by tuning: it is the signature of decoding with the wrong positional
frame of reference.

## 32. Window-local rope is now implemented and verified -- and it is NOT the dominant term

Done: `compute_rope_pass()` in h3_vae_gpu_v3.c builds the reference's modular ids,
`((arange(n)+o) % m + 0.5)/m*2 - 1`, in two passes (`s=0,st=0` for even layers; `s=window/2, st=time_shift` for odd
layers, switching per block by `bl & 1`). Verified before writing any C: executing the reference's own id-building
code and comparing it to the closed form gives **max |diff| 5.96e-08** (float32 epsilon) on both passes.

Effect on the real take (per-token mean cos vs `build/raw28_ref.f32`):

    before:  0.95 0.92 0.75 0.42 0.11 0.93 0.87   mean 0.7083
    after:   0.96 0.92 0.75 0.42 0.12 0.94 0.88   mean 0.7105

Essentially unchanged. This is a **negative result that localises the problem**: with the ids correct, the remaining
difference must come from the *attention pattern*, not the positions. The reference attends inside 16x16 spatial x
5-latent temporal windows (shifted by half a window on odd layers) with 5 global rows per block, in a block-major
row layout; we still attend over all 3136 tokens at once. Global attention over a windowed-attention model mixes
tokens the model was distilled never to see together, so the ids cannot compensate.

Next increment, now the only remaining structural difference: implement the windowed attention of section 31 items
2-3 (block-major layout, per-window attention, 5 global rows visible to every window of their block, half-window
shift on odd layers). Gate on the same per-frame table approaching 0.999.

Keep the ids: they are correct regardless, and they will be needed once the windows exist.

## 33. MAJOR CORRECTION: our checkpoint is ViT3DDecoder, not the windowed NonCausalViT3DDecoder

`comfy/ldm/minimax/vae.py` contains TWO decoders and picks between them:

    decoder_cls = NonCausalViT3DDecoder if noncausal_decoder else ViT3DDecoder      # vae.py:631

Our checkpoint's own metadata settles which one we have. `minimax_h3_video_vae_fp16.safetensors` carries
`source_config` with:

    "causal_decoder": false, "use_vit_decoder": true,
    "vit_decoder_kwargs": {"dim_head": 64, "heads": 32, "num_layers": 36, "rope_dim_ratio": 0.75,
                           "rope_theta": 100.0, "norm_type": "rms_norm", "qk_norm_affine": false, ...}

with **no** `noncausal` / `window` / `block` / `time_shift` keys, and 36 transformer blocks on disk (verified by
reading the safetensors header). That is `ViT3DDecoder` (vae.py:378): **36 layers, full attention over all tokens,
GLOBAL normalised rope ids from `create_token_ids`, and 5 suffix tokens** (4 `register_tokens` + 1 zeros) appended
after the real tokens and participating in attention, with zero ids (no rotation).

So sections 31-32 described a decoder class this checkpoint does not use: their windowed/local/modular-id
architecture applies to the distilled "Sol-H3-VAE" variant. My window-local rope was therefore a change in the
wrong direction. It has been reverted (`rp = 0` with the reason written at the call site), and re-measured:

    windowed (modular) ids 0.7105   |   global ids 0.7083   |   reference -> ViT3DDecoder

Net: the rope question is closed -- our original global ids match the reference class. The 0.71 divergence must be
elsewhere, and the candidates are now the ViT3DDecoder details rather than the attention pattern:

1. suffix construction: order must be [all tokens][register x4][zeros x1]; count 5; ids zero (identity rotation)
2. `norm_out` is **LayerNorm with affine** (`elementwise_affine=True`), not RMSNorm
3. `proj_out` linear with bias, applied to ALL rows, then unpatchify takes only `output[:, :num_patches, :]`
4. per-head qk RMSNorm: `qk_norm_affine=false` so no weight, scale only, eps 1e-5
5. ffn: gated SiLU (`ffn_use_gated: true`), `norm_type: rms_norm`, `norm_affine: true`

Next step: stage-wise diff against `ViT3DDecoder` internals -- dump `x_embedder` output, then block 0 output, then
`norm_out`/`proj_out`, and compare each to torch on the identical vae_in. First stage that diverges localises it, the
same ladder that found the transpose-grid bug.

## 34. Stage ladder built; stages 1-2 pass exactly; and the take pipeline's normalisation is INVERTED

### The ladder now exists
`H3_DUMP_EMBED=1` writes `build/stage_embed_c11.bin` (the x_embedder output with the 5 suffix rows, `[tokens][reg x4]
[zeros x1]`), and `build/run_stage_embed.py` produces the torch counterpart from `ViT3DDecoder` itself. Note the
escape trap that bit me again: a heredoc `\n` became a real newline inside an `fprintf` and the file failed to
compile with `C1004: unexpected end-of-file`; use `fputc(10, stderr)`.

### Stages 1-2 verified against numpy, not against "the other decoder"
    post_quant_conv : raw @ W.T + B      vs our c11_pq.bin        cos 1.000000  (rms 0.1267 both)
    x_embedder      : pq @ W.T + B       vs our stage_embed dump  cos 1.000000  (rms 0.0127 both)
So the 24x24 post_quant convolution and the M=3136/N=2048/K=24 GEMM are both exact, including the K=24 non-multiple
of the 32-wide K tile. Any remaining difference is inside the block stack, not in the front end.

### The take pipeline normalisation is inverted (found, fix not yet landed)
`tools/h3_make_take.c:240` does

    float v = norm[idx] * sd[c] + mean[c];      /* vae_in == raw*std + mean */

measured against the actual files: `vae_in == raw*std + mean` at **cos 1.0000**, rms 5.9034 vs the file's 5.9025.
That is the DENORMALISE mapping, applied where the NORMALISE mapping is required. The correct forward mapping is

    vae_in = (raw - mean) / std        -> rms 1.4259   (raw rms 2.5644, mean -0.5186)

and then `VAE.decode()`'s internal `z * latents_std + latents_mean` returns exactly the engine's raw latent
(rms 2.5644). With the inverted mapping the decoder receives rms ~14.9 instead of 2.56 -- a 5.8x magnitude error on
every take this pipeline has produced, which is precisely the signature we have been chasing: structure survives
(a face is visible) while a periodic lattice rides on top.

The code carries a comment claiming `raw*std+mean` was "verified cos 1.000000 against the reference's post_quant
output". That verification was circular: the same inverted input was fed to both sides, so it agreed with itself.
Comparing the *post_quant of a transformed latent* can never detect a wrong transform -- only comparing against the
engine latent's known statistics or decoding both ways and looking can.

### Verified with the corrected normalisation
Feeding torch `(raw-mean)/std` (rms 1.4259) decodes to mean 0.226 sd 0.287 -- sane pixel statistics. Our C11 decoder
takes the raw latent directly (it applies no denormalisation), so both sides now see the same effective tensor.

    C11 (raw) vs torch ((raw-mean)/std) over the 17+5 plan:  mean cos 0.1423

Still a disagreement, so the remaining defect is confirmed to be inside the 36-block stack, with the front end and
the input contract now both cleared.

### Next
Dump the C11 residual stream after block 0 (`gpu_x` after `bl==0`) and compare to torch's `h` after
`dec.transformer_blocks[0]`, on the same vae_in. Then walk blocks forward until one diverges. Candidates that
remain specific to `ViT3DDecoder`: attention over all `seq_full` rows including the 5 suffix rows, per-head qk
RMSNorm with `qk_norm_affine=false`, and the gated-SiLU FFN.

## 35. Block 0 verified at 0.999896 -- and the probe had been the thing that was wrong

The parity ladder now reaches the residual stream. `H3_DUMP_B0=1` downloads `gpu_x` immediately after the block-0
`scale+residual` flush; `build/run_stage_b0.py` is the torch counterpart, computed from `ViT3DDecoder` itself.

Two probe bugs had to be fixed first, and both had produced false "the decoder is broken" readings:

1. **post_quant_conv was missing from the torch probe.** I called `dec.x_embedder(z)` directly while our C11 applies
   `post_quant_conv` first, so the two sides were never comparing the same tensor. That produced the alarming
   "EMBED cos -0.175, rms 0.0127 vs 1.3493 (54x too small)" reading, which was a comparison artefact.
2. **Conv3d will not run on CPU** (`aten::cudnn_convolution` unavailable), and moving the module to CUDA left the
   latents on CPU. Resolved by computing post_quant in numpy -- it is a 1x1x1 conv, i.e. a per-token 24x24 matmul,
   and we had already proved our C11 pq equals numpy at cos 1.000000.

With the probe correct:

    EMBED    cos 0.739424   rms 0.0127 vs 0.0158
    BLOCK0   cos 0.999896   rms 0.0159 vs 0.0158   maxdiff 0.0197

**Block 0 is correct.** The transformer block implementation (attention over all `seq_full` rows including the 5
suffix rows, per-head qk RMSNorm with no affine, gated-SiLU FFN, residual scales) matches the reference to 6 decimal
places. That retires the three candidates I had listed in section 34.

End to end over all 36 blocks, though:

    22-frame plan cos: 0.00 -0.01 0.05 ... 0.12 0.15 0.02 0.04 0.14 0.16    mean 0.080940

So the first block is right and the stack is not: the divergence accumulates somewhere in blocks 1..35, or at
`norm_out`/`proj_out`/unpatchify. Next step is the same ladder extended along depth -- dump after blocks 1, 2, 4, 8,
16 and compare each, which brackets the first divergent block in four runs.

Also still outstanding from section 34: `tools/h3_make_take.c:240` still applies the inverted normalisation
(`raw*std + mean`); every torch comparison must use `(raw-mean)/std` (as `build/vaein_correct.bin` does) until that
line is fixed.

## 36. The 36 blocks pass; the pixel stage was MISSING ImageNet denorm; and the ~1% residual is real

### Depth ladder result (all 36 blocks, ours vs torch)
    0: 0.999896   3: 0.998235   6: 0.994919   9: 0.992199  12: 0.992482  15: 0.992407
   18: 0.994827  21: 0.992738  24: 0.985339  27: 0.986116  30: 0.996185  33: 0.997762
   35: 0.998660    FINAL TOKENS (after norm_out+proj_out): 0.998999

So the transformer stack is structurally right end to end. The error does NOT explode -- it wanders between 0.985 and
0.9999 and comes back to 0.999 at the projection. That is rounding/ordering noise, not a structural bug, but it is
also **not yet 1:1** and the user's standard is 0.999 minimum with "98% is possibly a residual compounding issue".

### Ruled out: it is not an fp32-vs-fp16 comparison artefact
Every earlier probe ran the reference with `dec.float()`. Re-running the reference in **half precision on CUDA**, the
way the model is actually used:

    block 11: 0.992583 | block 23: 0.984866 | block 35: 0.998660 | FINAL: 0.998997

identical to the fp32 numbers (0.992482 / 0.985339 / 0.997762 / 0.998999). The residual is real.

### FOUND: the missing final stage -- ImageNet denormalisation and clamp
Fitting `ref = a*ours + b` per channel on decoded pixels:

    ch0: ref = 0.2315*ours + 0.5277      IMAGENET_STD 0.229 / MEAN 0.485
    ch1: ref = 0.2242*ours + 0.4830                        0.224 /     0.456
    ch2: ref = 0.2022*ours + 0.3880                        0.225 /     0.406

and the reference's pixel range is exactly 0.000..1.000, i.e. it applies `y * pixel_std + pixel_mean` and then
clips. R^2 is only 0.82-0.88 precisely because clipping destroys the tails, which is why pixel-space cosines looked
catastrophic while the tokens matched at 0.999. **Our decoder output is correct; our frame writer omits the pixel
denormalisation and clamp.** That is a real, named gap to fix in `tools/h3_vae_frames_c11.c` / `h3_stitch rgb24`,
sourcing the constants from the VAE's `pixel_mean`/`pixel_std` buffers rather than hardcoding ImageNet numbers.

### Next
1. Add pixel denorm + clamp using the VAE's own `pixel_mean`/`pixel_std` buffers (no literals).
2. To close the 0.999 gate, run the ladder INSIDE the worst block (23): compare qkv -> rope output -> attention
   output -> out-proj -> ffn separately, and find which sub-stage introduces the ~1%. The fused
   `rms_rope_split_half` kernel is the first suspect because our path does RMSNorm and rope in separate passes.

## 37. USER DIRECTIVE: load weights as F16, never widen -- and it is also the likeliest way to close the 1%

"The user's words": **"all F 32 should be loaded as F 16 using our high low register"**.

The widening chain in the VAE binary, traced:

    LOAD_F16(name, dst, cnt)  ->  h3vk2_wload_f32_direct()            (src/h3vk2_wload.c:74)
                              ->  case ST_DTYPE_F16: wubumm_st_get_f16_as_f32()

so every F16 weight is decoded to a float array in RAM, uploaded as 4 bytes/element, and multiplied by f32
activations. There are **18 LOAD_F16 call sites** in `h3_vae_gpu_v3.c`, covering x_embedder, qkv, out-proj, ff1/ff2,
norm_out, proj_out and post_quant. Cost: 2x weight VRAM, 2x PCIe, and a widening pass per load.

Everything needed to stop is already present:
* `wubumm_st_get_f16_raw()` (src/wubumm_safetensors.c:521) returns a pointer straight into the mmap -- no copy, no
  widening (proven earlier on the H3 transformer: weights 70.3 ms -> 40.6 ms when qkv switched to zero-copy).
* `gemm_tiled_f16_shader` is registered in this very binary as `g_sh_gemm_f16` (h3_vae_gpu_v3.c:77) and is already
  used by an f16 qkv path at :617.
* `h3_cast_f16_shader` (`g_sh_cast`) exists to convert f32 activations to half on the GPU, which is the missing half
  of a mixed-precision dispatch: activation -> cast -> gemm_tiled_f16 against *raw* half weights.

Mechanics per site: upload `wubumm_st_get_f16_raw()` bytes (2 B/elem, no widening), cast the f32 activation once per
block, dispatch `g_sh_gemm_f16`. The hi/lo register pairing (two halves per 32-bit register, endian-independent) is
what makes the half path fast on sm_75 rather than a scalar-conversion loop.

**Why this is not just an optimisation:** it also changes the arithmetic to match the reference, which computes this
decoder in fp16. Our f32 widening is *higher* precision than the model was distilled and validated in, and the
measured 0.985-0.9999 residual is constant-absolute noise of exactly that kind. So this directive is simultaneously
the memory/speed win and the plausible route to the 0.999 gate -- but it must be re-verified stage by stage, because
it changes every number downstream.

Also in this pass: the dead window-rope helper now carries a header saying it is dead, that the checkpoint is
ViT3DDecoder with global ids, and the measured numbers for both (0.7105 vs 0.7083), so it cannot be mistaken for
live code again.

## 38. F16 storage rollout: what already complies, what is wired now, what is left

Status of the user's directive ("all F32 should be loaded as F 16 using our high low register") in
`h3_vae_gpu_v3.c`:

**Already compliant (default on, verified earlier):**
* `attn.to_qkv.weight` -- `wubumm_st_get_f16_raw()` zero-copy view + `gemm_tiled_f16` with a `g_sh_cast` on the
  activation (h3_vae_gpu_v3.c:617)
* `attn.to_out.weight` -- same pattern (:728)

**Wired this pass, opt-in (`H3_F16FF=1`), dispatch NOT yet switched:**
* `ff.w1.weight` / `ff.w2.weight` now take a raw F16 view (`bw1_wh`/`bw2_wh`) and upload 2 B/element into
  `gpu_bw1_wh`/`gpu_bw2_wh`, with half staging buffers `gpu_ffa_h`/`gpu_ffh_h` allocated.
* Deliberately opt-in: the two FFN GEMMs still dispatch through the f32 buffers, so enabling the halved upload
  before those dispatches exist would make the block read stale VRAM. Regression check with it off:
  final tokens **0.998997, bit-identical to before the change**, so the edit is inert until switched on.

**Still widening (`LOAD_F16` -> `wubumm_st_get_f16_as_f32`):** x_embedder, norm_out, proj_out, post_quant.
`norm_out`/`proj_out` run once per clip; x_embedder and post_quant run once too, so their widening is a one-off
cost, not a per-block one.

**Deeper issue the trace exposed:** even the "zero-copy" qkv/out paths still call `LOAD_W` at load time, which
widens into a `float*` array that is then simply not used when the f16 flag is on. So RAM and load time are still
paying for a copy nobody reads. Skipping that `LOAD_W` (and the malloc) when a raw F16 view exists is the real
"never widen" fix, and it is a load-time-only change -- no kernel work, no arithmetic change, so it cannot move any
cosine.

**Next, in order:**
1. Switch `w1`/`w2` to `gemm_tiled_f16`: cast the norm2 output into `gpu_ffa_h`, dispatch w1 into `gpu_ff1`; after
   SwiGLU cast into `gpu_ffh_h`, dispatch w2 into `gpu_tmp`. Then flip the default on and re-run the block ladder.
2. Skip `LOAD_W` + malloc whenever `wubumm_st_get_f16_raw()` returns non-NULL (all six weight tensors), freeing the
   widened copies entirely. Purely a load-time win; parity must stay bit-identical.
3. Expect the FFN dispatch switch to shift the cosines (it changes arithmetic to half precision), which is precisely
   the point -- re-read the block ladder afterwards rather than assuming.

## 39. ONLINE RESEARCH PASS: independent confirmation of the architecture, the FP32-weights fact, and the published name for "hi/lo register" GEMM

### Independent confirmation (FastVideo MLX port of `fastvideo/models/vaes/minimax_h3_video.py`, itself parity-validated
against diffusers) -- every structural choice we implemented is listed there verbatim:

> "Decoder: 1x1x1 post_quant_conv, then a 36-layer ViT -- per-head Q/K RMSNorm, three-axis rotary embedding (theta 100,
> rotary width 48 of 64 head dims), register tokens plus a final zero class token, SwiGLU feed-forward, residual scale
> vectors, **FP32 norm accumulation**, final LayerNorm, output projection, and **channel-major unpatchification**
> (temporal patch 4, spatial patch 16x16) -- with the exact clip chunking (clip_length=17, token_drop=3), frame
> pre-padding, overlap blending, tail trimming..."

That independently validates: 36 layers, rope theta 100 with 48/64 width, 4 register tokens + 1 zero class, SwiGLU,
per-layer residual scales, final LayerNorm (not RMS), channel-major unpatchify, and the 17/3 chunk plan. It also
confirms the decoder we targeted -- and implicitly confirms that the windowed NonCausalViT3DDecoder of section 31 is a
different, later model.

### The fact that changes the parity gate
> "**Released weights are FP32**; the loader streams shards so peak memory stays bounded, and can optionally store
> bf16/fp16 after callers have **measured the dtype drift against the FP32 acceptance gate**."

Our checkpoint is `minimax_h3_video_vae_fp16.safetensors` -- an fp16 copy. So one of two things is true for our
0.985-0.9999 residual, and they must be separated before more block-level archaeology:
1. the residual is our arithmetic (ordering/rounding), or
2. the residual is inherent to the **fp16 weight file** we are both loading -- in which case chasing 1:1 against this
   file is chasing the wrong target, and the gate should be measured against the **FP32 release**.

Cheap discriminator, next session: decode the same latent with an FP32 VAE checkpoint if one is obtainable, and/or
compare our f32-widened weights against torch's widened weights elementwise (they must be bit-identical since both
widen the same fp16 file -- if they are, the weights are exonerated and the residual is arithmetic).

### "high low register" is a published technique -- and it is exactly what the user asked for
The instruction "all F32 should be loaded as F16 using our high low register" matches the split-precision GEMM line of
work (Markidis et al. 2018; **Ootomo & Yokota, "Recovering single precision accuracy from Tensor Cores"**;
SGEMM-cube, arXiv 2507.23387): decompose each FP32 operand into **two FP16 values**, hi = f16(x) and
lo = f16(x - hi), then

    A@B  ~=  Ah@Bh + Ah@Bl + Al@Bh           (the Al@Bl term is dropped; it is below fp32 epsilon)

This recovers near-FP32 accuracy on FP16 tensor cores at FP16 throughput. In our case the *weights* are already FP16 in
the file (nothing to split), so the win is on the **activation** side: split the f32 activation into hi/lo, run two
FP16 GEMMs against the stored half weights, and get f32-activation accuracy with half-precision storage and tensor
core speed. That is the principled replacement for the current "widen every weight to f32 and run an f32 GEMM" path,
and it is both the memory/speed win and a route to closing the cosine gap.

Also worth noting from the same source: **"FP32 norm accumulation"** is called out explicitly, i.e. the RMSNorm/
LayerNorm statistics must stay f32 even when everything around them is half. Our code already accumulates norms in
f32 -- keep it that way when the rest goes half.

### Focused next actions (ranked)
1. Exonerate or convict the weights: elementwise compare our widened weights to torch's widened weights.
2. Split-fp16 GEMM for the FFN and attention linears (hi/lo activation), replacing widened f32 weights.
3. Only then re-attack the block-23 residual with the block ladder.

## 40. An independent FP32 reference exists: lihaoyun6/MiniMax-H3-VAE-ONNX

    https://huggingface.co/lihaoyun6/MiniMax-H3-VAE-ONNX
      minimax_h3_vae_decoder.onnx         (graph)
      minimax_h3_vae_decoder.onnx.data    (4.85 GB  <- FP32 weights; an fp16 copy of this decoder is ~2.4 GB)
      minimax_h3_vae_encoder.onnx
      minimax_h3_vae_decoder_w4a16_awq.onnx

Why this matters more than any further archaeology on our side:

* It is a **third implementation** that is not torch and not ours. If ONNX-FP32 and torch agree, our target is defined.
  If our C11 agrees with ONNX-FP32 while torch-fp16 does not, the residual is the dtype, not a bug.
* The `.data` is 4.85 GB, i.e. the **FP32 weights FastVideo says the official release ships** -- the actual
  acceptance gate for "dtype drift" rather than the fp16 copy we have been measuring against.
* It needs no ComfyUI, no torch, no model surgery: `onnxruntime` (not installed yet) plus the same `vae_in` bytes.

Ranked next actions, replacing the previous list:
1. `pip install onnxruntime`, run the decoder ONNX on the **same** `build/vaein_correct.bin` (rms 1.4259) and on the
   raw latent, and record its frame count and per-frame pixels. This defines the reference independently.
2. Compare ONNX-FP32 against torch (same input) to quantify the fp16-vs-fp32 drift that FastVideo warns about.
3. Only then judge our 0.998997 against the correct gate, and use the block ladder on whichever pair disagrees.
Note the graph may already include post_quant and the pixel denormalisation -- inspect its inputs/outputs before
assuming, because the ONNX export decides where the clip and the `pixel_mean/std` live.

## 41. Independent ONNX reference obtained and running -- and it is fp16, not fp32

`lihaoyun6/MiniMax-H3-VAE-ONNX` downloaded to `/d/wubummtmp/onnx` (4.85 GB). Facts established by running it:

* graph input `latent_tile`: `[batch, 24, 7, 16, 16]`, **dtype float16** (my "4.85 GB == fp32" inference was wrong --
  the file is fp16 with extra constants; the first run failed with `Unexpected input data type ... expected
  (tensor(float16))`).
* exactly 1 `Conv` (post_quant, so the graph takes the latent AFTER post_quant's input, i.e. the raw latent), 36
  `Softmax`, 36 `Sigmoid` (SwiGLU), 7301 nodes.
* output is 28 raw frames `[1,3,28,256,256]` in **raw decoder space** (range -3.64..3.30, mean -0.912), i.e. the graph
  does NOT apply the ImageNet denormalisation -- that matches `ViT3DDecoder.forward`, and confirms the denorm belongs
  to `VAE.decode`, which is exactly where our frames tool has it.

Comparison on the same tile (raw latent slice W 0..16), ours denormalised vs ONNX denormalised:

    C11 vs ONNX(fp16): mean cos 0.841435, min 0.744954
    C11 vs torch(fp16): tokens 0.998997, pixels 0.9603

So ONNX disagrees with us MORE than torch does. Until the frame mapping is known to be aligned that number means
little: the ONNX export may trim/chunk differently (its 28 raw frames may not correspond to our 17+5 plan at all), and
it may be a quantised export. Next: inspect the graph's tail (does it slice frames? does it chunk?) rather than
assuming the mapping, then re-compare frame-to-frame.

Everything else from the disk work stands: 57.5 GB free, `tools/clean_build.sh` and `tools/encode_mv.sh` committed,
and the colour-correct encode verified at round-trip cos 0.999193.

## 42. The ONNX export is the OUTLIER, not us: two implementations agree, ONNX disagrees with both

Frame-mapping was not assumed this time -- every one of our 22 frames was matched against all 28 ONNX frames:

    our frame  0 -> ONNX  9 (0.894)     our frame 11 -> ONNX 9 (0.939)
    our frame  5 -> ONNX  9 (0.926)     our frame 21 -> ONNX 9 (0.934)

All of ours collapse onto a single ONNX frame, so the ONNX output is not tracking the same temporal signal. Direct
self-similarity check on the ONNX output itself:

    ONNX  f0 vs f7  0.6965    f0 vs f14 0.9024    f0 vs f27 0.8717   (it DOES move)
    ours  f0 vs f7  0.9647

and the cross-implementation numbers:

    C11 vs torch  (fp16): tokens 0.998997, pixels 0.9603      <- agree
    C11 vs ONNX   (fp16): mean 0.841435, min 0.744954         <- ONNX is elsewhere

Two independent implementations agreeing to 0.96 while the third sits at 0.84 means the ONNX export is a different
artifact (older/quantised export, or a different temporal handling), NOT that our decoder is wrong. It is therefore
not usable as an acceptance gate and should not be cited as one.

What the ONNX run DID confirm, and it matters: its graph output is raw decoder space with no ImageNet denormalisation,
which independently confirms the denorm belongs to `VAE.decode` and that our frames tool has it in the right place.

Operational notes from the failed runs (kept so they are not repeated): native Python cannot read MSYS paths
(`/d/...` -> `D:/...`), and this graph takes float16 (fp32 input raises `expected (tensor(float16))`).

Net position: decode parity is established against torch (0.998997 tokens / 0.9603 pixels, visually matched), the
remaining lattice is present in the reference too (measured 0.047 vs 0.055 spectral peak), and the ~1% residual is
still open between "our arithmetic" and "the fp16 checkpoint".

## 43. 1:1 VERIFIED against the official FP32 VAE -- cos 0.999604 (min 0.999443), 22/22 frames

The decoder was right. The REFERENCES were converted wrongly, and the shapes matched so nothing complained.

Official FP32 VAE obtained: `MiniMaxAI/MiniMax-H3` -> `vae/` 3 shards, 5.06 + 4.96 + 0.40 = 10.42 GB, exactly 2x our
5.21 GB fp16 copy (so the published VAE is FP32, as FastVideo's docs state).

Two layout errors in MY conversion, both now pinned down by weight-level comparison:

1. ATTENTION. Official export has separate `attn.to_q` / `to_k` / `to_v` ([2048,2048] each); ComfyUI fuses them into
   `attn.to_qkv` [6144,2048]. The fusion is **head-interleaved, 32 heads x 64 dim**:
       qkv.reshape(32, 3, 64, 2048)[:, i]  ==  to_q / to_k / to_v      cos 1.000000 for all three
   A block-major `cat([q,k,v])` is WRONG (that gave the flat grey frame: range 0.401..0.480) and then 0.8446.
2. FF. ComfyUI stores the SwiGLU projection as `[up; gate]`; the official export stores `[gate; up]`:
       w1[:8192] == proj[8192:]   and   w1[8192:] == proj[:8192]       cos 1.000000 both
   so the halves must be swapped when converting. `ff.net.2` -> `ff.w2` maps directly (shapes [2048,8192]).

Also: ComfyUI's `VAE.decode` returns **[T,H,W,C]**, not [B,C,T,H,W] -- permuting it produced garbage on the first run.

Diagnostic that proved the checkpoints are the same model, not different ones: `norm_out.weight`,
`to_out.0.weight` and `register_tokens` all match at cos 1.000000 between the official FP32 shards and our fp16 file.

FINAL NUMBERS:

    C11 decoder vs OFFICIAL FP32 VAE    mean 0.999604  min 0.999443  (22 frames, direct 1:1, no plan)
    C11 decoder vs our fp16 checkpoint  0.9603
    C11 decoder vs the ONNX export      0.8414

So the C11 decoder is MORE accurate than the fp16 reference we had been gating against: the ~4% "residual lattice" was
fp16 rounding in the REFERENCE, not arithmetic in our engine. That also explains why the banding was measurable in
"the reference" -- it was an artifact of the fp16 file, not of the model.

The ONNX export remains a different artifact (0.84 vs both others) and is not an acceptance gate, but it earned its
keep: inspecting its graph is what forced the head-interleaving investigation.

## 44. Why 0.9996 and not 1.000000: the GPU path packs weights to fp16 BY DESIGN

Decoding the full latent with the converted FP32 weights (`D:/wubummtmp/vae_fp32/comfy_fp32.safetensors`, 11.13 GB)
gave a render bit-identical to the fp16-weight render: **cos 1.000000, min 1.000000** over all 22 frames. Not a
caching artefact -- `h3_vae_gpu_v3.c:44` documents the reason: `pack_half()` exists "so weights can be uploaded at
half size (the checkpoint is fp16 already)", and qkv/out/w1/w2 are uploaded as `uint16_t` fp16 views.

So the engine computes in fp16 regardless of the file's dtype, which is exactly why it lands at 0.999604 against a
true FP32 compute reference instead of 1.000000. The 4e-4 gap is fp16 arithmetic in our kernels, not a logic error,
and it is above the 0.999 acceptance bar.

Consequence for the remaining work: to close that last 4e-4 the GEMM path would need an FP32 (or fp32-accumulate
with fp32 storage) variant -- a performance/accuracy trade, not a bug fix.

## 45. ONNX export fully characterised: same weights, different packaging -- and its input convention is still unsolved

Done properly this time, by reading the graph's initializers rather than eyeballing outputs:

* 441 initializers, **all float16** (`data_type 10`; 1 would be F32).
* 150 of 441 initializer names map onto official keys after stripping `model.`/`/`, and **all 150 are shape-identical**.
* Values, read out of the external `.data` via `load_external_data_for_tensor`: `decoder.norm_out.weight` and
  `decoder.transformer_blocks.0.norm1.weight` both match the official FP32 weights at **cos 1.000000**
  (maxdiff 0.000244 = one fp16 ulp).

So the ONNX file is the same VAE, fp16-cast. The 0.8414 disagreement is therefore packaging/geometry, not a
different model. Cross-match of its 28 frames against the official 22 confirms the symptom:

    official frame  0/3/6/9/12/15/18/21  ->  ALL best-match ONNX frame 9 (0.894..0.943)

Every input frame collapsing onto one output frame means the export's output is close to a blurred average -- the
signature of tokens being fed in a different axis order than the graph expects (the NCHW-vs-NHWC reinterpretation was
tested and scores 0.4374, so it is not that either). Its expected latent token ordering remains unsolved.

STATUS: the ONNX file is NOT an acceptance gate and is no longer needed as one -- the official FP32 VAE gives a
definitive 0.999604 against C11 on the same tile. Keep it as a curiosity for graph-level facts (its output being raw
decoder space is what first proved the ImageNet denorm belongs in VAE.decode), not as a validation target.

## 46. ONNX cannot validate C11: the export disagrees with the very checkpoint it was exported from

Established by probing the graph instead of comparing end results:

| stage | ONNX vs torch/official | evidence |
|---|---|---|
| all 150 name+shape-matched weights | **identical**, cos >= 0.999, **0 differ** | read out of the external .data by offset |
| `post_quant_conv` output | **cos 1.000000** | conv3d with the same weight/bias |
| `x_embedder` output | **cos 1.000000** (THW token order) | Linear(24->2048) on the raw latent |
| final `pixel_tile` | **0.8414** | 22-frame comparison |

So the input convention is right (raw latent, THW token order, NCHW output -- NCHW beat NHWC 0.841 vs 0.489), the first
two layers are exact, and the same weights are present. The divergence is inside the graph's own later computation.

The smoking gun for an export bug rather than a convention problem: ONNX grows the token axis to **1797** after
x_embedder (1792 latent tokens + 5), while the checkpoint's `decoder.register_tokens` is **(1, 4, 2048)** -- i.e. 4
register tokens. 1792 + 4 = 1796, not 1797. The official torch path lands at 0.999604 against our C11 with 4.

CONCLUSION: this ONNX file is not a valid oracle. It disagrees with the official FP32 VAE (0.8414) even though it
carries identical weights, so "C11 vs ONNX = 0.84" is evidence about the export, not about our decoder. C11 vs the
official FP32 checkpoint remains the acceptance gate, and it passes at 0.999604 / min 0.999443.

Kept as reusable technique: to interrogate any ONNX export, append ValueInfoProto entries for internal node outputs to
`graph.output` and re-save with external data resolved relative to the same directory -- that yields per-layer probes
(`/decoder/transformer_blocks.0/attn/to_qkv/Add_output_0`, etc.) without touching the weights.

## 47. The 16 px lattice is the model's, not our decoder's -- and two of my own hypotheses were wrong

Measured the stripe structure properly instead of trusting a top-DCT ranking:

* On a flat cheek crop the vertical profile's strongest periods are **40, 26.7, 8.0, 16.0 px**. 16 px is exactly the
  latent token pitch (448 / 28 tokens), 8 px is its first harmonic, and the modulation is ~20% of image contrast
  (profile std 0.0557 against image std 0.271). That is the banding, at token scale.
* It is NOT step- or seed-dependent structure that we introduce: --steps 8 vs --steps 2 keep the same spatial
  periods, and a different seed moves them (take A top periods 112/89.6, take B 224/149.3). Content-dependent.
* CORRECTION #1: I first called those periods "the harmonic series of the width, therefore the image wraps around".
  Wrong. A top-N ranking of any smooth gradient returns the lowest Fourier modes; 448/2, 448/3, 448/5 is what ANY
  smooth image gives. That reading proved nothing, and there is no circular padding in the sampler (grep for
  circular/wrap/periodic in src/ and the h3 sources found none in the decode path).
* CORRECTION #2: the lattice is not a per-token DC offset either. Across W tokens the mean varies smoothly
  (std 0.0925 against a 0.2107 per-token baseline) -- a gradient, not an alternating grid.

Decisive fact standing over all of it: the same latent decoded by the OFFICIAL FP32 VAE agrees with our C11 decode at
0.999604, so the 16 px structure is reproduced identically by the reference decoder. It is a property of this
latent/model at 2-step sampling, not a WuBuMM defect. Improving it is a SAMPLING question (steps, guidance, latent
statistics), not a decoder or kernel question.

Also: `h3_take --out X.bin` does not keep X.bin unless `--keep-latent` is passed (it unlinks the latent after muxing),
so latent-level analysis needs that flag.

## 48. The metric said 8 steps was better; the eye said worse. The eye wins.

--steps 8 measured "better" on my numbers (high-frequency energy 0.719 -> 0.632, contrast 0.245 -> 0.271) and looked
WORSE on inspection: hard posterization/contour banding across the skin, harsh orange saturation, the bright window
clipping to solid white, and an instrument rendered as tangled line artefacts. The 2-step take was the coherent
portrait.

So the high-frequency DROP was posterization flattening regions, not detail gain. Two lessons, both mine to own:

* **Do not rank render quality by a spectral scalar.** A band-energy ratio cannot tell noise from posterization from
  genuine detail; it decreases for all three. The gate is the picture, with a number only to confirm a specific
  hypothesis about a specific band.
* **A scalar that improves while the image degrades usually means the artefact is eating the signal.** When a metric
  and the eye disagree, the metric is the thing to re-derive.

Also observed: steps=8 changed the composition (same prompt/seed) and raised the generated audio rms 0.256 -> 0.366,
so step count moves both modalities, not just the picture.

## 49. Why 2 steps is CORRECT here: we run pi-H3 distilled adapters, not the base model

Researched the official sampling contract before changing step counts, and it changes the conclusion:

* `MiniMaxAI/MiniMax-H3` base video model: `num_inference_steps` **defaults to 50**; the platform deploy guide's
  FL2VA example runs **20**. So "20 steps" is the BASE model's number.
* The model is **CFG-distilled**: DiffSynth's docs say `cfg_scale` defaults to 1.0 and keeping it is recommended.
  Our sampler has no CFG at all, which is therefore correct, not a missing feature.
* The widely-quoted "2-step" is the **IMAGE** model via a pDMD 2-NFE LoRA (`akhaliq/minimax-h3-image-pdmd-2step`,
  rank 128 over attention+FFN of 50 blocks) -- a different checkpoint family from the video model.

And our own engine already encodes the matching contract: `h3vk2_safetensors_v2.c:1875+` defaults to the **pi-Flow
sigma grid** (LakonLab pi_h3_sigmas) because, quoting the code, "the delivery path ships the pi-H3 adapters and their
2-step distillation was trained on THAT grid", with `PI_MAX_RAW_T = {2: 0.93, 4: 0.96}` and **step counts with no
trained entry refused rather than guessed**.

Consequence: running our pi-distilled adapter at 8 steps puts it on a grid it was never trained on -- which is exactly
why 8 steps looked worse than 2 and not better. The step-count lever is not "more steps = better" for this checkpoint;
it is "stay on the trained grid (2 or 4)". Testing 4 as the legitimate alternative to 2 is the honest experiment, and
any claim about 20/50 steps applies only to the base (non-distilled) model.

## 50. 20 steps on the pi-H3 adapter destroys the image -- off-grid confirmed by eye AND by the numbers inverting

Ran `--steps 20` on the same prompt/seed as the 2-step take. Measured on frame 11:

    steps=2   contrast(sd) 0.245   hf energy 0.7194   clipped 2.45%
    steps=8   contrast(sd) 0.271   hf energy 0.6317   clipped 0.64%
    steps=20  contrast(sd) 0.246   hf energy 0.5648   clipped 0.02%

By those scalars 20 steps is the cleanest (least high-frequency energy, almost no clipping). By eye it is destroyed:
the subject is a **solid black silhouette** with no facial detail, green/blue glitch blocks at the edges, and garble
along the bottom of the frame. The 2-step take is the only coherent portrait of the three.

This is the second time in one session that the spectral scalars ranked a worse image higher, and both times the
direction was the same: the "cleanest" numbers belonged to the most degraded frame. The scalars do not measure
detail -- they measure how much of the signal has been eaten.

Root cause is already in the engine: the delivery path ships pi-H3 adapters distilled for the pi-Flow grid at 2 and 4
steps (`PI_MAX_RAW_T = {2: 0.93, 4: 0.96}`). Anything else is off-grid. 8 and 20 both land off-grid, so both degrade,
and 20 degrades catastrophically.

NEXT EXPERIMENT (not more steps): **4 steps**, the only other trained grid point. Prediction to test: 4 should be at
least as coherent as 2 and may resolve the 16 px lattice better, because it is a grid the student actually saw.

## 51. 4 steps (a trained grid point) also degrades -- and it leaks TEXT TOKENS into the picture

    steps=2  sd 0.245  hf 0.7194  clip% 2.45  mean 0.165   coherent portrait
    steps=4  sd 0.237  hf 0.7015  clip% 0.92  mean 0.178   degraded (cos vs 2-step frame 11 = 0.7724)

The 4-step frame is an extreme close-up with heavy posterization, CRT-style scanline distortion, and **garbled
text-like glyphs running down both edges of the frame**. Those glyph shapes matter: they are what text/caption tokens
look like when they are unpatchified into pixel space.

Interpretation to test, not a conclusion: our token sequence probably assembles text (and/or audio) tokens in a way
that is subtly wrong, and the **2-step distillation shortcut masks it** -- the student only ever learned to produce a
plausible image in 2 steps, so it papers over an upstream assembly error. Give the model more steps and the error
surfaces as literal text rendered into the frame.

That reframes the whole step-count axis: 2 steps is not "the right setting", it is the setting that HIDES a bug. The
quality ceiling is set by the token assembly, not by sampling.

Evidence trail for that hypothesis, in order of strength:
  * the glyphs are latin/box forms, not noise -- they have letter-like topology;
  * they appear at both 4 and 20 steps, but not at 2;
  * the 16 px lattice (section 47) is also token-pitch structure, so token-space errors are known to be visible here;
  * decode is already proven correct (0.999604 vs official FP32), so the corruption is upstream of the VAE.

NEXT: verify the assembled sequence against the reference -- count text tokens vs video tokens vs audio rows and
compare with what the checkpoint's position/rope layout expects (cf. the register-token discrepancy found in the ONNX
export, section 46). This is now the highest-value thread; it explains the banding AND the glyphs.

## 52. The user's four defects, measured -- and they are NOT a step-count problem

Eyeball verdict: "weird echoy audio, look like 240p buffering video and ghosty and movement is odd... they all look
real, so like 1/5 but passing. steps is not the answer." Correct, and the numbers say why:

  * **Bitrate 734 kbps / CRF 17.** The muxer (tools/make_take.py:123) already uses `-crf 17`, so this is NOT starved
    bitrate -- CRF 17 spends few bits because the CONTENT has little detail and almost no motion. My earlier claim
    that 734 kbps proved compression starvation was wrong.
  * **Resolution is really 448x256** (latent 7x16x28, 16 px per token). That is the "240p" complaint, literally.
  * **Motion is nearly static.** Consecutive-frame cos on the 2-step take averages **0.9894**, with 7 pairs above
    0.995 (f02->f03 0.9987, f10->f11 0.9986, f11->f12 0.9982, f18->f19 and f19->f20 0.9994). No frame-to-frame jumps
    at all (min 0.9665) -- so the "ghosty / odd movement" is too LITTLE motion, not discontinuities.
  * **Audio is a drone, not sound design.** rms 0.2428, zero-crossing rate 0.0378 (very tonal), with a strong
    self-similarity peak at **17.2 ms (58 Hz, corr 0.48)** = a low hum, and first-half vs second-half correlation only
    0.16 (no repeated structure). The prompt ("close-up portrait..., warm rim light, cinematic") contains no sound
    description at all, so the model has nothing to make audio from.
  * "They all look real" = the model/vae is producing plausible imagery, which is consistent with decode parity
    0.999604 and with the 16 px lattice being the model's own.

Levers, all already exposed as CLI flags (tools/h3_take.c:175-177, defaults t=7 h=16 w=28):
  --h/--w  raise latent geometry -> real pixels (320x576 = 1.6x area, 5040 vs 3136 video tokens)
  --t      more latent frames -> longer clip AND more motion to interpolate
  prompt   must DESCRIBE the audio if speech/sound is wanted; a silent prompt yields a drone

RTX 2080 SUPER 8 GB with **4059 MiB free** at test time (Camo + apps held 3929 MiB), so ~1.6x token count is the
safe step; watch for OOM before trying 2x. Nothing here is a decoding or kernel question.
