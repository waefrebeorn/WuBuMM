# Lilypads: easy speed for WuBuMM H3 (harvested 2026-11-30)

Kevin-Bacon sweep of the low-VRAM H3 field + what it means for a C11 engine with 8 GB and 64 GB RAM.
Each lilypad: CLAIM -> AGAINST -> FOR -> DECIDE. No lilypad is adopted without an AGAINST case.

## L1. AdaLN projections are 39 % of the transformer and their input is FIXED  [HIGH VALUE, EASY]

CLAIM (source: animede/minimax-h3-image-server README, component table): the adaLN projections are
**39 % of the H3 transformer weights, 26 GB**, and because their input is the *sampling timesteps* --
a tiny, known vector -- the outputs can be **precomputed once** and the weights dropped:
**26 GB -> 68 MB, zero error** (their words, and it is exact: a linear map applied to a fixed input can
be evaluated once).

AGAINST: (a) this only holds if adaLN modulation depends on the timestep ALONE. In our engine adaLN is
`18*H = 96768` per block and the block code feeds it a modulation vector derived from the timestep AND
per-modality conditioning; if the text path contributes, the precompute is per-PROMPT, not per-model
-- still a big win for a 10-shot video, but not the 26 GB->68 MB figure. (b) With a 2-step sampler
there are only TWO timesteps, so "precompute" is nearly free either way -- meaning the win is smaller
in *compute* than in *bytes*: it removes weight streaming, not arithmetic. (c) It cannot be validated
by "it still produces video"; it must be validated by bit-comparison against the un-precomputed path
at the same timestep.

FOR: our measured cost is dominated by weight traffic (PHASE weights 20.6 s before a single block runs,
and blocks-per-pass re-reading). Anything that removes 39 % of the per-block weight bytes attacks the
thing we actually measured, and it is exact arithmetic, not an approximation -- no quality risk if the
input really is fixed.

DECIDE: **investigate immediately, gated on one question**: does our adaLN modulation depend on text
conditioning? Check `refdbg`/block code path. If timestep-only -> precompute per take and drop the
weights (also fixing the 21 GB int8 file's usefulness). If text-dependent -> precompute per prompt,
which for a 10-shot video is still 39 % fewer bytes per block after the first frame.

## L2. Weight buffers live in HOST-CACHED system RAM, not pinned memory  [HIGH VALUE, EASY]

CLAIM (our own log): `VK-UPLOAD-STG: memtype 4 flags=0xe system-RAM host-cached size=80 MB / 142 MB`.
flags 0xe = HOST_VISIBLE | HOST_COHERENT | **HOST_CACHED**. That is the slowest host-visible class:
CPU writes go through the cache, then the GPU reads the same buffer over PCIe. Every reference
implementation (WanGP mmgp, ComfyUI MiniMaxH3BlockSwapArgs `pin_memory: true`, animede's
`cudaHostRegister`) **pins** staging/prefetch memory.

AGAINST: (a) cached memory is *faster for repeated CPU reads* -- and our CPU does read weights (the
int8 dequant path, the audit path), so blind "pin everything" can make CPU-side work slower.
(b) On a 256 MB BAR card like the 2080 SUPER, BAR-resident buffers are scarce; pinning 20 GB of host
memory does not make it BAR. (c) Pinning 20-40 GB can starve the OS -- our machine has 64 GB and runs
a stream, so a hard pin of everything is a real risk, not a theoretical one.

FOR: the engine streams ~400 MB per block per pass; host-cached -> pinned removes a cache copy per
transfer, and it is a two-line change in the memory-type selection, measurable in minutes with the
existing PHASE timers.

DECIDE: **bound it**. Use pinned (HOST_VISIBLE|HOST_COHERENT, no HOST_CACHED) for *staging* buffers
only, keep the big weight pool pageable and prefetched, cap the pinned budget by an env var derived
from free RAM (never a constant). Measure PHASE weights before/after.

## L3. Blocks-per-pass is 10 to "avoid readback NaN"  [SUSPECT, CHEAP TO TEST]

CLAIM (our own code): `#define BLOCKS_PER_PASS 10 /* Split into 5 passes of 10 blocks to avoid
readback NaN */`. If 50 blocks are walked in 5 passes, weights can be re-read 5x per step.

AGAINST: the comment names a real symptom (readback NaN). Removing the split to go faster may simply
restore the NaN -- a correctness regression dressed as a speedup. It may also be a stale workaround
from a bug since fixed (the truncation refusal, the dtype fix).

FOR: if the NaN's true cause was the truncated checkpoint or a dtype misread, the split is pure cost.

DECIDE: **bisect, do not assume.** Run BLOCKS_PER_PASS=25 and =50 with the f16 checkpoint on a fixed
seed and compare latents to bench_f16.bin. If 50 matches at cos >= 0.999, delete the workaround and
say why in the comment. If it NaNs, the split stays and the comment gets the actual root cause.

## L4. W4A8 (~11 GB) instead of int8 (~19-21 GB)  [MEDIUM, NOT EASY]

CLAIM (animede table): W4A8 transformer ~11 GB vs int8wo 19 GB, 8gb profile 2.4-2.9 GB peak.

AGAINST: W4A8 needs weight-only 4-bit with 8-bit activations -- a new dequant kernel family AND a
new checkpoint we do not have; our int8 path has never produced a single latent yet (cos 0.59, now
attributed to the U8 dtype gap). Adding a second quantisation before the first one works is how a
project drowns.

DECIDE: **defer until int8 produces a verified latent.** Then evaluate.

## L5. Anything cache-based (TeaCache / First-Block / StepCache)  [REJECTED]-
CLAIM: skipped-step caching gives 1.5-2x on H3.

AGAINST: our sampler is 2-step. There is no middle step to skip; "skip 1 of 2" is a different model.
(Recorded earlier; listed here so it is not re-researched.)

DECIDE: **rejected, structurally.**

## L1 RESOLVED: the gate question answers YES -- adaLN is timestep-only, so the precompute is valid

Code evidence (h3vk2_safetensors_v2.c):
  * line 1209-1210: `adaln_table = malloc(1025 * TE)` filled from the checkpoint tensor `adaln_t_table`
  * line 2286: `emb[i] = adaln_table[t_clamped * TE + i];`   (t = 1 - sigma, per step)
  * line 2302: same for audio rows

So the input to every per-block adaLN projection is a **TE-dim vector looked up by timestep alone**.
Text never enters it. A 2-step run therefore has exactly TWO modulation vectors per block, and both are
knowable before the sampler starts.

Consequence, exact: per block the adaLN modulation is `18*H = 96768` floats. 50 blocks x 2 steps x
96768 x 4 B = **38.7 MB of precomputed modulation**, replacing 39 % of the per-step weight traffic
(the 26 GB / 68 MB claim in the reference, scaled to our pruned file). It is a cache, not an
approximation: same numbers, computed once instead of once per step and once per pass.

Cost if we do NOT do it: on a 2-step run those projections are evaluated **twice**, and with
BLOCKS_PER_PASS 10 the weights can be walked up to 5x per step -- so the adaLN traffic may be paid up
to 10x per video instead of once.

### Devil's advocate on implementing it
AGAINST: (a) 38.7 MB of cache is cheap, but the restructuring -- moving adaLN out of the block loop --
touches the hot path that currently produces verified latents; a bug there is silent (modulation errors
look like "different style", not NaN). (b) If any future sampler uses per-step text conditioning
(CFG with prompt switching), a timestep-only cache is wrong for that mode.
FOR: exact equality is provable -- keep the per-block adaLN path behind an env flag, and gate on
latents being **bit-identical** (cos = 1.0, max|d| = 0) against the current build on a fixed seed.
DECIDE: implement behind `H3_ADALN_CACHE=0|1`, default 0, flip to 1 only when a fixed-seed run gives
max|d| = 0 vs the baseline. Anything less than exact means the input was not what we think it is.

### Order of work now
1. BLOCKS_PER_PASS 10 -> 25 -> 50 bisect (cheapest, no new code, attacks the same traffic).
2. L2 pinned staging (two-line change, measured by PHASE weights).
3. L1 adaLN cache behind a flag, gated on bit-identical latents.

## L3 RESOLVED: the split is NOT re-reading weights 5x -- the AGAINST case was right

Measured (f16 checkpoint, seed 42, T=37, same text, `H3_BPP` override):

    BPP=10   PHASE blocks 2267.8 ms   cos 1.000000119   max|d| 0.000e+00
    BPP=50   PHASE blocks 2188.9 ms   cos 1.000000119   max|d| 0.000e+00

So: **bit-identical** (max|d| = 0 over 397 826 values) and only **3.5 % faster** (79 ms), not 5x.
My hypothesis in L3 was wrong and the AGAINST case was right: weights are streamed once per step
regardless of the split; the split only changes batch boundaries inside that stream.

What this buys: a safe 79 ms (BPP=50 is provably exact), and the knowledge that weight traffic is NOT
multiplied by the split -- which redirects effort to where the bytes actually go (adaLN, L1).

Not flipping the default yet: the "readback NaN" comment may describe a state that only appears at other
geometries or on the int8 path, and a bit-identical result at seed 42 / T=37 is one data point, not a
proof for all shapes. `H3_BPP` stays the switch; flip the default after the same check at T=12 and on
the int8 path.

## L2 CLOSED -- REFUTED BY THE CODE'S OWN MEASUREMENT. Cached staging is deliberate and faster.

I spent three patches trying to force staging onto uncached host memory. Every run still reported
`memtype 4 flags=0xe system-RAM host-cached`, and reading the selection function from its start shows
why: `H3_STG_CACHED` defaults to **1**, and its first pass requires HOST_CACHED while rejecting
DEVICE_LOCAL -- so it always wins and my added passes were unreachable.

More importantly, the comment above it records an A/B already run on this exact machine:

    "Default ON: host-cached staging measured 403.87 -> 380.70 ms/block load+upload and cut the
     cumulative CPU memcpy by 88 ms per 2 blocks, with a BIT-IDENTICAL latent (0 of 75264 elements
     differ) - the memory type cannot affect the maths. H3_STG_CACHED=0 restores the uncached
     selection."

and above that: cached RAM memcpys at 13.2 GB/s vs 4.3 GB/s for the staging copy, plus a 193x
BAR/write-combined penalty measured in wubuwizard for CPU writes to device-local memory.

So: **cached is 6% FASTER here (380.70 vs 403.87 ms/block), not the "slowest class" I claimed.** My
reasoning ("cached leaves lines dirty for the PCIe read") is a plausible-sounding story that the
numbers on this box contradict. The lilypad's AGAINST case ("cached memory is faster for repeated CPU
reads") was the right instinct; I overrode it with a story.

Edits reverted (`git checkout -- src/wubumm_vk2.c`); no dead preference passes left behind.

DECIDE: closed as ALREADY OPTIMAL. Not a lever. The remaining weight cost is the *bytes* and the
*dequant*, not the memory class -- which points back to fusing dequant into the GEMM (never
materialise f16) and to adaLN's 39%.

## WHERE THE 944 ms/block ACTUALLY GOES (measured, f16 checkpoint, seed 42)

    LOADSPLIT block 1 read=5.2ms          <- page cache: nothing
    DP block 1 desc=0.5 rec=0.8 submit=1.2 wait=697.1 clean=0.6 ms
    DP block 2 desc=0.5 rec=1.0 submit=2.4 wait=687.2 clean=0.6 ms
    DP block 3 ...                        wait=683.5 ms   (steady 683-697 ms for all 50 blocks)

So of ~944 ms measured for the "weights" phase, **~687 ms is `wait`** -- the GPU queue. Everything the
CPU does (describe 0.5, record 0.8, submit 1.1, clean 0.6) is under 3 ms. Disk is 0-5 ms.

`wait` is the GPU-side work for a block's weights: the transfer into VRAM and, on a quantised checkpoint,
the dequant. 50 blocks x 687 ms = **34 s per step spent inside that wait**, against 34 ms/block of actual
transformer compute (PHASE blocks 1683 ms / 50).

### Why this points at bytes, not FLOPs
On the f16 checkpoint there is no dequant at all, yet the wait is still 687 ms -- so it is dominated by
moving ~400 MB of weights per block, i.e. ~0.58 GB/s effective, which is far below even this box's
measured staging copy (2.9 GB/s) and DMA (3.7 GB/s). Two independent ways to cut it, both exact:

  * **fewer bytes**: int8 is 1 byte/weight instead of 2 -> the same wait for half the weights. Blocked
    today by the int8 upload stall, not by maths.
  * **no materialisation**: with a fused dequant-in-GEMM (gemm_i8_rb.slang, already written) the f16 copy
    is never created, so the 2-byte write + 2-byte read per weight collapse to a single 1-byte read.

### The honest caveat
A 687 ms `wait` that changes little between blocks smells like a serialised transfer rather than
saturating bandwidth. Before rewriting anything: print bytes moved and the effective GB/s inside that
wait. If it is 0.58 GB/s while the hardware can do 3.7 GB/s, the fix is the transfer path (chunking,
one submit for the block, overlapping the next block's upload with this block's compute) -- not the
kernel. Measure the rate first; a kernel rewrite cannot fix a transfer that is 6x under bandwidth.

## THE TRANSFER IS NOT SLOW. My 0.58 GB/s INFERENCE WAS WRONG.

Instrumented run (f16, seed 42):

    TIMING block 1  load+upload=253.19ms  compute=1073.66ms  dispatches=32
      UPLOAD block 1  735.0 MB
      DP block 1  desc=0.5 rec=1.0 submit=1.4 wait=698.6 clean=0.6 ms
    TIMING block 2  load+upload=156.64ms  compute=1062.24ms
      UPLOAD block 2  735.0 MB
    TIMING block 3  load+upload=153.85ms  compute=1056.08ms
      UPLOAD block 3  735.0 MB

735 MB per block in ~154 ms = **4.8 GB/s**, which is at/above this box's measured DMA rate of 3.7 GB/s.
So the upload is already near bandwidth and there is NO 6x headroom to reclaim. The "0.58 GB/s" in the
previous section came from me assuming ~400 MB when the real figure is 735 MB -- a guess, not a
measurement, and the measurement contradicts it.

What this changes:
  * Chunking / overlapping the transfer would buy little: at 4.8 GB/s the 50-block stream of 36.75 GB
    already takes ~7.7 s/step and cannot go much below that on this PCIe link.
  * **The only lever that scales with the remaining wait is BYTES.** int8 halves 735 MB -> ~367 MB per
    block, and since we are AT bandwidth that is a genuine ~2x on the dominant stream, not a rounding
    error. That is the case for finishing the int8 path.
  * Fusing dequant into the GEMM still removes the 2-byte write + 2-byte read materialisation, but on a
    pure-f16 checkpoint there is nothing to dequantise, so this lever applies to the QUANTISED path only.

### Rule added
Never state a bandwidth without printing the byte count next to the time in the same line. My
0.58 GB/s claim was "time divided by a remembered size", which is how a slowdown gets invented.
