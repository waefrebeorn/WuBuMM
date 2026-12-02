# Looping one H3 block 50 times: five kernel/hardware hops

Question under test (the user's thesis): if the same block is executed repeatedly, reuse distance
falls from 50 to 1, so the weights become "resident and free" and the 8 GB RTX 2080 SUPER stops
streaming. These five passes test that on the kernel and hardware side only.

Evidence rungs used below: 1 = source claim/doc, 2 = published measurement on other hardware,
3 = arithmetic on this rig's own measured counters, 4 = reproduced locally, 5 = differential oracle.

## Baseline, and the two numbers that do not reconcile with the briefing

Measured on this rig (from the task brief and `2026-12-02-gpu-gemm-and-take.md`):

| item | value |
|---|---|
| step wall clock | 23,423 ms |
| GPU kernels | 9.6 s |
| of which 7 weight GEMMs/block | 8.63 s measured, 8.05 s implied at 4.06 TFLOP/s |
| `vkCmdCopyBuffer` | 550 copies, 1.55 s, 13.12 GB/s |
| dispatches | 1,554 (= 50 blocks x 31 kernels) |
| GEMM rate | 4.06 of 11.15 TFLOP/s = 36.4% of FFMA roof |

Shape, taken from the engine's own kernel comment (`knowledge/wubumm/gemm_tiled_8x8_EXPERIMENT.slang`):
**M=909, N=K=7168, 7 GEMMs per block**. That gives 93.41 GFLOP/GEMM, 653.9 GFLOP/block, and
32.69 TFLOP per step over 50 blocks. At 4.06 TFLOP/s that is **8.05 s**, which is the "eight of
those seconds". So the brief's arithmetic is self-consistent at M=909, N=K=7168.

Two flags:

1. The older `207 GFLOP/block` figure belongs to the **M=448** take (448x5376x5376), not to the
   shape behind 8.6 s. Do not mix the two when sizing anything. UNVERIFIED which take produced
   which step time; the arithmetic points to M=909 for the 23.4 s step.
2. **12.27 s of the 23.42 s step (52%) is unattributed.** 9.6 s kernels + 1.55 s copies = 11.15 s.
   Nothing in the brief accounts for the other 12.3 s (host dequant at 113 ms/block x 50 would be
   5.65 s, and that was moved to the device). This is the largest single item in the step and it is
   not a kernel and not a copy. UNVERIFIED. Instrument the wall-clock gap before optimizing either.

## The reuse-distance ladder (why "distance 1" only helps one rung)

A 385 MB block, and the four media it could be resident in on TU104:

| level | capacity on this card | bytes between reuses of the same weight | after the loop | verdict |
|---|---|---|---|---|
| L0 i-cache | ~16 KiB/scheduler | code, not weights | unchanged | n/a |
| groupshared | 64 KB/SM, 3.15 MB total | ~8 KB tile (within one GEMM) | unchanged | already hit |
| L2 | 4,096 KiB, ~188 cyc | 385 MB | 385 MB | **96x over; still 0%** |
| VRAM | 8 GiB | 19.25 GB per step | 385 MB | **fits: the real win** |
| PCIe 3.0 x16 | 15.75 GB/s usable | 19.25 GB per step | 385 MB once | **the only traffic removed** |

The loop shrinks reuse distance by 50x and it is still 96x larger than L2. No cache below VRAM
changes state. Everything the thesis can win is on the last two rows, and the last row is worth
6.6% of the step.

---

## Hop 1: Does looping change which operand should be stationary, and does weight-stationary execution win at M=909?

LOCATE: Eyeriss (Chen, Emer, Sze, ISCA 2016) defines weight-stationary as "each PE holds a single
weight in the RF at a time", and reports that its row-stationary dataflow beats existing dataflows
by 1.4x-2.5x on convolutional layers and at least 1.3x on fully-connected layers **for batch size
larger than 16**, on a 168-PE 65 nm chip at 200 MHz — https://dl.acm.org/doi/10.1109/ISCA.2016.40

AGAINST: (a) Geometry. The largest stationary unit on this card is 15.73 MB (12.58 MB of register
file + 3.15 MB of shared memory across 48 SMs). One H3 f16 matrix is 102.8 MB; a block is
360-385 MB. That is 6.5x over on-chip for a *single matrix* and 24.5x for the block, so no
whole-matrix stationarity exists to choose. (b) The engine's own comment already excludes memory as
the limiter: at M=909 the arithmetic intensity is 1,818 FLOP/byte on INT8 weights (909 on f16)
against a 22.5 FLOP/byte ridge (11.15 TFLOP/s / 496 GB/s) — 81x above the ridge — and the kernel
runs at 36.4% of the FFMA roof because it issues 2 FMA per shared-memory load at TM=TN=4. No
dataflow choice repairs instruction issue. (c) Eyeriss's weight-stationary win is an *energy*
result on a 200 MHz systolic array, and its fully-connected advantage is conditioned on batch > 16;
M=909 is already 57x past that condition, so the precondition is not the constraint here.

FOR: At tile granularity, weight-stationary is exactly right and the loop strengthens it. A 64x64
f16 B-tile is 8 KB and serves all 909 rows: 909 MACs per byte loaded, versus 1 MAC/byte if the
weight streamed per token. After the loop the *matrix* is re-read at distance 385 MB instead of
19.25 GB, which is the difference between PCIe and GDDR6 (Hop 3).

DECIDE: The loop makes the block weight-stationary at **VRAM level only**; tile-level
weight-stationarity is already mandatory and is not the missing 64% (rung 3).

RULE: Keep the B-tile in `groupshared` across the entire M walk and size BK so that A-tile +
B-tile + accumulators fit in 64 KB (≤32 KB for B); never design for whole-matrix residency —
the whole on-chip budget on TU104 is 15.73 MB and one H3 matrix is 6.5x that.

---

## Hop 2: Do persistent kernels apply when the same weights are reused across iterations, and does one H3 block fit?

LOCATE: cuDNN `CUDNN_RNN_ALGO_PERSIST_STATIC`: "Recurrent GEMMs ... are handled by persistent
kernels that **require all thread blocks of a grid to run concurrently on GPU** and communicate.
All recurrent weights are stored collaboratively in stream multi-processor (SM) registers and
optionally in shared memory." Limits: hidden ≤384 (RELU/TANH), ≤192 (LSTM/GRU), compute
capability ≥6.0 — https://docs.nvidia.com/deeplearning/cudnn/backend/latest/api/cudnn-adv-library.html
Companion measurement: Baidu's persistent RNN holds a ~1200-unit layer in the TitanX's 6.3 MB
register file and takes a batch-4 layer from 0.099 to 2.8 TFLOP/s (45% of the 6.144 TFLOP/s peak,
30x) — https://svail.github.io/persistent_rnns/

AGAINST: The co-residency clause is the binding constraint, not the arithmetic. A grid must fit in
one wave: ≤48 blocks at one block/SM. To hold weights in registers you spend the register budget,
and at 255 registers/thread a 256-thread block is exactly one block per SM — 8 warps of the 32 a
Turing SM can hold, i.e. 12.5% occupancy. An issue-bound kernel that is already at 36% of roof
loses its latency hiding precisely where the register hoarding is supposed to pay. Capacity is
worse: 15.73 MB on-chip against 385 MB per block is 24.5x over, so no arrangement of registers and
shared memory holds one block. And Vulkan has no device-wide barrier at all — only `Workgroup`
scope barriers are defined (https://docs.vulkan.org/guide/latest/compute_shaders.html), so a grid
barrier must be emulated with atomics plus a spin loop and is only valid when the dispatched group
count is ≤ resident occupancy (Vulkanised 2026, KIT: "both are efficient if the group count is
>= occupancy P") — https://vulkan.org/user/pages/09.events/vulkanised-2026/0900-Reiner-Dolp-KIT.pdf

FOR: Persistent *tile* kernels are proven and portable, and they are what the hardware actually
supports. Stream-K compiles to a single kernel, uses one tile size per precision instead of a
kernel ensemble, and reports up to 14x peak speedup and 5.63x/14.7x on the small-m x n, large-k
regime across 32,824 GEMM geometries versus CUTLASS/cuBLAS —
https://arxiv.org/html/2301.03598

DECIDE: A persistent kernel over a whole H3 block is arithmetically impossible on this card
(24.5x over on-chip), so "persistent" can only mean per-CTA tile persistence — which the tiled GEMM
already does (rung 3).

RULE: Before writing any persistent shader, compute resident weight bytes per CTA and reject the
design if they exceed 32 KB of shared memory or the CTA's register share (regs x 4 B x threads);
a whole-block persistent kernel would need 24.5x the card's 15.73 MB and must not be attempted.

---

## Hop 3: Published cases where reusing the same weights N times removes streaming cost — how much did they measure, and what transfers?

LOCATE: Three measured cases, all at small batch with the reused object on-chip. (1) Diamos:
0.099 → 2.8 TFLOP/s, 30x, batch 4, TitanX, weights in the 6.3 MB register file —
https://svail.github.io/persistent_rnns/ (2) Sparse Persistent RNNs: dense persistent is 4.1x over
dense GEMM at hidden 1792 / batch 4 / 10% density; sparse persistent reaches 7.3x over dense GEMM
and 1.8x over dense persistent — https://arxiv.org/html/1804.10223 (3) Appleyard et al.: 777 → 70
us per LSTM cell (11.1x) from grouped GEMM (1.9x), streamed GEMMs (2.8x), fused point-wise (5.3x)
and overlapped layers (11.1x), with **no on-chip weights at all** —
https://arxiv.org/html/1604.01946v1

AGAINST: Every one of those wins lives where the reused object is a few MB and the baseline is
latency-starved. H3 is neither. Per GEMM the streamed weight bytes are 51.4 MB INT8 (102.8 MB f16);
reading 51.4 MB at 496 GB/s costs **103.6 us against a 23.0 ms kernel, 0.45% of it**. The 30x case
started from a 0.099 TFLOP/s baseline — a small GEMM with no parallelism — and M=909 at 4.06
TFLOP/s is three orders of magnitude away from that regime. Removing weight streaming from the
kernel therefore cannot move the kernel, and this is arithmetic, not opinion.

FOR: The 1.55 s is not a GEMM cost, it is a *link* cost, and that is measurable: 50 x 385 MB =
19.25 GB; 19.25 GB / 13.12 GB/s = **1.467 s, 94.7% of the measured 1.55 s**. And 13.12 GB/s is 83%
of PCIe 3.0 x16's 15.75 GB/s usable rate (8 GT/s x 16 lanes x 128/130 / 8) — no VRAM or L2 medium on
this machine runs at that rate, so the 550 copies are host→device traffic (direction inferred from
the rate, not instrumented per copy: UNVERIFIED). Looping changes the
*medium*: the same 18.0 GB of INT8 re-reads then come from GDDR6 at 496 GB/s = **36.3 ms**. Saving
1.514 s takes the step from 23.423 s to **21.909 s, 1.069x**.

DECIDE: Reuse-N is worth exactly the link it removes — 1.5 s here, pinned to 95% by arithmetic — and
it does not touch the 8.05 s of issue-bound GEMM (rung 3).

RULE: Instrument bytes **and medium** per copy before optimizing residency: if a step moves >15 GB
at ~13 GB/s it is PCIe, and the fix is device residency plus overlapped upload, not a smaller
kernel; conversely, never quote a cache hit rate as the goal when the medium is the whole story.

---

## Hop 4: What do repeated execution and 50 distinct blocks each do to instruction cache and registers?

LOCATE: TU104's instruction hierarchy, measured on the same die family (T4 is TU104, 40 SMs; the
2080 SUPER is TU104, 48 SMs): **L0 i-cache ~16 KiB per scheduler, L1 i-cache ~46 KiB per SM, L2
unified 4,096 KiB with ~188-cycle hit latency**; L1 data 32 or 64 KiB, shared 32 or 64 KiB per SM —
https://arxiv.org/html/1903.07486v1 On registers, cuDNN states its persistent algorithm "is limited
by available register resources so the hidden vector size cannot be very large, for example, up to
192 elements for LSTM/GRU cells and up to 384 elements for RELU/TANH". On fusion at the other end,
Hazy Research reports a Llama-1B megakernel at **<1 ms on an H100, 2.5x vLLM and 1.5x SGLang at
batch 1** — https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles — and separately that the
best composition is **0 to 4 megakernels depending on batch**, with a three-megakernel design
publishing 4.05x sooner than TensorRT and 21.4% sooner than a single whole-model megakernel at
batch 32 — https://arxiv.org/html/2610.35336

AGAINST: Fifty distinct blocks that share one SASS binary already fetch the same code lines, so the
loop does not shrink the code footprint; it only removes re-fetch *between* blocks, which is a
one-time cost per block. Your 1,554 dispatches are 31 kernels/block; at an assumed 4 KB of SASS
each that is ~124 KB of code against a 46 KiB L1 i-cache, a 2.7x oversubscription that looping does
not fix (SASS size UNVERIFIED — measure with `sass__size`). If per-block specialization is used
instead, 50 x 31 pipelines multiply both code and pipeline objects, and the megakernel paper's
"0 to 4" result says the monolithic answer is not automatic either. Register pressure is the other
edge: TM=TN=8 already costs 64 accumulators per thread plus addressing, and adding resident weights
pushes toward 255 registers and one block per SM (Hop 2).

FOR: A loop is the *precondition* for fusing the block's 31 kernels into one persistent pipeline
whose SASS is fetched once and stays in L0/L1 across iterations. The published megakernel numbers
(1.5x-2.5x at batch 1) show that boundary elimination is worth real money — but the money is in the
fusion and the explicit scheduling, not in the repetition.

DECIDE: Looping 31 separate dispatches buys ~0 in i-cache and 0 in launch cost (1,554 dispatches at
24-36 us on Vulkan is 37-56 ms of CPU against 9.6 s of GPU); only a fused pipeline realizes the
loop's code-locality benefit (rung 2 for the fusion gain, rung 3 for the 0).

RULE: One pipeline object for the block, block index passed by push constant (never a per-block
specialized pipeline), and keep hot SASS ≤46 KiB for the TU104 L1 i-cache; if a fused megakernel
exceeds that, budget ~188 cycles per fetch as an L2-resident code stream instead of assuming L0
hits.

---

## Hop 5: How does a recurrent block change optimal batching, pipelining and prefetch depth versus a 50-distinct-block scan?

LOCATE: Decode-side roofline: arithmetic intensity is ≈2B/b FLOP/byte, i.e. ~1 FLOP/byte at B=1 in
bf16, which sits "~300x below the ridge point" and makes single-stream decode bandwidth-bound —
https://link.springer.com/article/10.1007/s10462-026-11651-1 Latency anchors on this die: L2 hit
~188 cycles, L2 miss + TLB hit ~296 cycles, TLB miss ~616 cycles at 1.815 GHz
(https://courses.grainger.illinois.edu/cs433/fa2019/projects/nvidia_turing.pdf). That makes the
latency-bandwidth product 496 GB/s x 163 ns = **81 KB device-wide, 1.68 KB per SM**.

AGAINST: A loop does not change M. Batching headroom is set by M=909 and by how many independent
takes you can run, not by the loop, and loop iterations are sequentially dependent, so pipeline
depth *across iterations* is 1. Batching more tokens only pays a weight-bandwidth-bound kernel, and
this one spends 0.45% of its roofline budget on weight traffic (Hop 3). Deeper prefetch does not pay
either: 81 KB of in-flight bytes is 0.5% of one pair of 64x64 f16 tiles, so depth 2 already covers
the latency.

FOR: With the block resident, the block-prefetch problem disappears — and it was never large:
385 MB at 13.12 GB/s is **29.3 ms against 161 ms of block compute, 18%**, which two 385 MB slots
(770 MB of 8 GiB) can hide completely at k=1. More importantly, a 50-block scan has an obvious
pipeline the loop removes: upload block b+1 while computing block b. At k=1 that overlap is worth
the same 1.5 s as the loop, with byte-identical output.

DECIDE: Two resident block slots plus depth-2 prefetch reproduces the loop's entire 1.5 s at k=1;
the loop's only unique batching effect is that it makes the second slot unnecessary (rung 3).

RULE: Allocate two block slots (2 x 385 MB = 770 MB), record the next block's `vkCmdCopyBuffer`
before the current block's first dispatch, and keep two pipeline stages (~81 KB in flight
device-wide); do not build deeper pipelines for a 4 MB L2 — spend the effort on FMA per
shared-memory load instead.

---

## What the five hops say together

| path | step time | vs 23.423 s | rung |
|---|---|---|---|
| baseline | 23.42 s | 1.00x | 4 (measured) |
| loop the block: 19.25 GB PCIe → 18.0 GB GDDR6 | 21.91 s | **1.07x** | 3 |
| two block slots, overlapped upload at k=1 | 21.91 s | **1.07x** | 3 |
| GEMM to 8.0 TFLOP/s (fix FMA-per-LDS issue) | 19.46 s | 1.20x | 1 (target) |
| GEMM to the 11.15 TFLOP/s FFMA roof | 18.31 s | 1.28x | 1 (target) |
| loop + roof | 16.79 s | 1.39x | 1 (target) |
| close the 12.27 s unattributed gap (unknown) | ≤11.15 s | ≥2.10x | 0 (unmeasured) |

Three conclusions, in order of size:

1. **The thesis is directionally right and one order of magnitude too strong.** Residency converts a
   19.25 GB PCIe stream into an 18.0 GB GDDR6 stream: 1.55 s becomes 36 ms. That is 6.5% of the
   step, not "all of the above". The 0.0% cache hit rate was a symptom of the working set, and
   looping does fix the working set — it just fixes the cheapest 6.5% of the step.
2. **The 8.05 s GEMM is not a memory problem and cannot be made one.** At 1,818 FLOP/byte it is 81x
   above the ridge; it is at 36.4% of the FFMA roof because of instructions per FMA, and the same
   failure would survive every residency scheme in this document. Fixing 4.06 → 8.0 TFLOP/s is worth
   3.96 s, 2.6x more than the entire residency win.
3. **52% of the step is not in the profile at all.** 12.27 s is neither kernel nor copy. Until that
   is attributed, every optimization above is arguing over the smaller half of 23.4 s.
