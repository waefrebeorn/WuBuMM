# H3 attention: why the native path was 3.5 s per block, and the tiled fix

Date: 2026-11-25. Scope: native C11/Vulkan H3 DiT (`build/h3vk2_pi*.exe`), one
block measured at a time (`H3_NBLOCKS=1`), RTX 2080 SUPER 8 GB (SM75).

## The measurement that started it

Full-run log line (`H3_TIMING=1 H3_STAGE_TIMING=1`):

    STAGE qkv=34.49ms attn=3152.55ms outproj=36.23ms ffn=218.39ms

Without a queue wait at each stage boundary those numbers smear. With
`H3_SYNC_STAGES=1` (a `queue_wait` inserted before each stage timestamp) and
`H3_NO_DEBUG=1` (debug readbacks removed) the numbers are stable and honest:

| stage | Vulkan `h3_attention_v6` | tiled CUDA (`H3_CUDA_ATTN=2`) |
|---|---|---|
| qkv | 38.0 ms | 36.4 ms |
| attn | **3567.2 ms** | **109.4 ms** (kernel 15.8 ms) |
| outproj | 37.0 ms | 37.8 ms |
| ffn | 231.6 ms | 231.5 ms |
| **block compute** | **3977.2 ms** | **517.5 ms** |

Same checkpoint (`minimax_h3_pi2step_f16.safetensors`), same seed, same step,
same flags. **7.7x per block, 225x on the attention kernel.**

## Root cause

Both old paths (`src/vulkan/h3_attention_v6.slang` and `cuda_h3_attn_device`)
run one workgroup/block per (query token, head) and re-read K and V from global
memory for every query. That is ~128x read amplification with no reuse, and the
V shader's pass 3 is a serial 944-iteration FMA chain per thread with only 4
warps to hide latency. Measured throughput ~7-8 GFLOPS on a 13 TFLOPS fp32 card.

It is not a CUDA-vs-Vulkan issue: the CUDA `attn_device` path measured 3468 ms
on the same block.

## The fix

`cuda_h3_attn_tiled.cu`: one warp per query row, 8 rows per block, K and V
staged in shared memory in 32-key tiles with float4 loads, online softmax,
fp32 accumulate, `__shfl_sync` reductions broadcast from lane 0.

Verification (all on the real block-0 Q/K/V dumps, T=944 H=56 D=128):
- standalone kernel vs dense fp32 reference kernel: **cos 1.00000000**,
  maxabs 8.3e-5, meanabs 7e-7, 16.45 ms vs 801 ms for the naive dense kernel.
- in-engine attention dump vs dense fp32: **cos 0.9999935** — identical to the
  Vulkan shader's 0.999993 on the same data. Same fidelity, 225x the speed.

Engine knob: `H3_CUDA_ATTN=2` with `H3_CUDA_INTEROP=1` (default interop is on;
`H3_NO_CUDA_INTEROP=1` forces the Vulkan path). Build: `build_tiled.bat` ->
`build/h3vk2_pi_tiled.exe`.

## Pitfalls that cost real time here

1. **A .bat that echoes BUILD OK unconditionally hides failed links.** Two
   "rebuilds" silently did nothing and every A/B used a stale binary. Check the
   exe mtime (and size) before trusting any measurement.
2. **Never read Vulkan-imported memory while a CUDA kernel may still be
   running.** The first tiled dump showed cos 0.883 purely because the readback
   raced the kernel. All `cuda_h3_attn_device*` entry points must be synchronous
   before returning; the tiled one now calls `cudaDeviceSynchronize()`.
3. **Stage timings need a queue wait at each boundary.** Without
   `H3_SYNC_STAGES` the "attn" number is really the queue backlog draining, and
   it can move to any stage (one run reported attn=24.5 s and ffn=18.1 s for the
   same block).
4. `cuda_h3_qknorm_rope` used to `cudaMalloc`/`cudaMemcpy`/`cudaFree` three
   staging buffers and `cudaDeviceSynchronize` on every call — ~90 ms of the
   110 ms attention stage. Now cached; the sync is unnecessary because the
   attention kernel is enqueued on the same stream and syncs before any alias
   read.

## What this does not fix

The block is still 517 ms, now dominated by FFN (232 ms) and the qkv/out
projections. Next targets, in order: FFN GEMM tiling, then the int8/ConvRot
dequant path for the projections, then VAE decode. Attention is no longer the
bottleneck and sparse-attention work (Sol3) should stay parked until the token
count is large enough for sparsity to pay (see
`2026_11_25_sol3_verdict.md`).

## Same day, second finding: the GEMM tile loads were uncoalesced

After the attention fix the block was 523 ms and the FFN was the biggest stage.
`FFNSPLIT` instrumentation (added under `H3_STAGE_TIMING`) showed it was pure
GEMM time: gate+up 146.5 ms, swiglu 0.6 ms, down 74.1 ms, residual 0.6 ms. All
GEMMs ran at ~2.0 TFLOPS fp32 (my earlier "qkv does 5.9 TFLOPS" was wrong: I used
the fused weight width 21504 instead of the dispatch's N=7168; every GEMM was at
the same ~2.0 TFLOPS).

Cause: `gemm_tiled.slang` loaded its tiles with `m_local = idx % BM;
k_local = idx / BM`, so consecutive threads read addresses K floats apart. Every
4-byte element pulled its own 32-byte sector (~8x amplification).

Fix: consecutive threads walk `k` (contiguous), and the shared tiles are padded
by one float (`As[BM][BK+PAD]`) so the compute-phase column reads do not all hit
one bank.

| config | block | ffn | qkv | outproj | GEMM TFLOPS |
|---|---|---|---|---|---|
| 64x64, BK16, uncoalesced | 523 ms | 230.5 | 36.6 | 38.4 | 2.0 |
| 64x64, BK16, coalesced | 387 ms | 150.8 | 24.3 | 22.5 | 3.0 |
| 64x64, **BK32**, coalesced | **347 ms** | **120.5** | **18.1** | **18.9** | **3.6** |
| 128x128, BK32, TM/TN 8 | 342 ms | 122.6 | 20.2 | 18.5 | 3.6 |

Every one of those runs produced a **bit-identical** latent (all 75266 words,
maxabs 0.0) because only the load order changed, never the accumulation order.
The 128x128/TM=TN=8 tile bought nothing over 64x64/BK32, so it was reverted to
keep the dispatch sites at the simpler `(N+63)/64, (M+63)/64`.

Session total on one block: **3977 ms -> 347 ms (11.5x)**.

Remaining block budget at this point: ffn 120.5, attn 75.4 (attention kernel
~16-34 ms; the rest is `cuda_h3_qknorm_rope` + interop overhead, still
unexplained), qkv 18.1, outproj 18.5, and ~106 ms of "other" inside
`compute` that no stage bucket accounts for (elementwise/norm/copies) — that
106 ms is the next thing to instrument.

## Third finding: AdaLN modulation was expanded on the CPU, per token

`PREQKV` instrumentation (added under `H3_STAGE_TIMING`) showed the missing
109 ms was all before the qkv GEMM: `adaln=98.18ms copy=0.39ms norm=7.23ms
mod=0.48ms`. Each block expanded six per-modality parameter rows (3 tags x
5376 floats) into six `total_tokens*H` buffers with a nested loop that also
recomputed the modality tag per element, malloc'd/memset 20 MB each time, and
uploaded 120 MB per block.

Fix: `h3_fill_bcast()` builds the three rows once and replicates one row per
token with `memcpy` (20 MB per buffer, no per-element branch). The unconditional
full-buffer debug scan was also gated behind `do_debug`.

- adaln stage: **98.2 -> 64.6 ms**
- block compute: 338.6 -> **303.2 ms**
- latent still **bit-identical**

What remains in that 64.6 ms is the six 20 MB uploads (120 MB per block, ~7 ms
each with a blocking staging copy). The real fix is to stop broadcasting at all:
pass the 3x5376 parameter rows plus `text_len`/`video_start` and index them by
modality inside a modulate shader. That is the next step and should remove
~60 ms/block.

Session total on one block: **3977 -> 303 ms (13.1x)**.

## Negative result: the 21 GB int8 checkpoint is neither faster nor equivalent

The remaining hypothesis was that I/O dominates, so a half-size int8 checkpoint on
the C: NVMe (`minimax_h3_pi2step_merged_int8_convrot.safetensors`, 21 GB, I8 +
comfy_quant convrot, 1082 tensors) should beat the 40 GB f16 on the D: HDD.

Full 50-block 1-step, same flags/seed:

| checkpoint | medium | wall | 1-step latent vs f16 |
|---|---|---|---|
| `minimax_h3_pi2step_f16` (40 GB) | D: HDD | **126 s** | - |
| `..._pi2step_merged_int8_convrot` (21 GB) | C: NVMe | **180 s** | cos 0.5408, rms 2.91 vs 3.62 |
| same int8 file, `H3_NO_GPU_DEQUANT=1`, 1 block | C: NVMe | - | cos 0.9149, maxabs 366, rms 88.4 vs 118.4 |

Two conclusions, both negative:
1. The int8 path is **slower** despite half the bytes and the faster disk — the
   per-block dequant costs more than the I/O it saves.
2. That int8 file is **not a quantisation of this f16 model**. Even with CPU
   dequant (no GPU-dequant path involved) the latent lands at cos 0.91 with a
   25% lower rms, which is a different model/lineage, not quantisation noise.
   Do not substitute it for `minimax_h3_pi2step_f16`.

So the I/O lever has to come from elsewhere: staging the 40 GB f16 on NVMe, or
loading each block's weights once per step instead of once per block per step.

## Correction: the step is NOT disk-bound — the per-block upload is

I claimed "~86% of a step is reading the checkpoint off the HDD" and moved the
40 GB f16 checkpoint to the C: NVMe (copy verified byte-identical size, C: went
from 18 GB to 56 GB free by junctioning the two 21 GB int8 checkpoints out to
D:). The result contradicts the claim:

| checkpoint location | full 1-step wall | per-block load+upload |
|---|---|---|
| D: HDD (141 MB/s) | 126 s | 1852 ms |
| C: NVMe (5.9 GB/s) | **167 s** | **2138 ms** |

A 40x faster medium made it slower. So the ~1.9-2.1 s per block is not the file
read: it is the weight *upload/convert* path — many per-tensor transfers with a
fence after each (the known "batch uploads crash, use per-weight uploads with
fence sync" constraint). 50 blocks x ~2 s is ~100 s of the 126 s step.

Next lever is therefore upload batching / pinned staging / VRAM residency (8 GB
holds several blocks' weights at int8), not disk and not more kernel tuning.
Measure with `H3_TIMING=1 H3_NBLOCKS=1` and read the `load+upload` field.

Disk cleanup done in the same pass: C: 411 GB used -> 409 GB with the 40 GB
checkpoint added, because `C:/AI_NVMe/pi3/models/diffusion_models` (two 21 GB
int8 files) was moved to `D:/models/h3/pi3_diffusion_models` and junctioned back,
leaving C: at 88% with 56 GB free.
