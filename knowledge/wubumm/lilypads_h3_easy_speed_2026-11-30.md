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
