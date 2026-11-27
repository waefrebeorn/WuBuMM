# H3 code-flow audit — where speed is lost to how the engine is built

Status: research + measurement, nothing restructured yet. Every number here is from this
repo's own runs; every claim about best practice is cited.

## 1. SITREP — what the last arc actually bought

| wall, 2 steps | state | gate |
|---|---|---|
| 80.2 s | baseline | byte-identical `4d106bd7…` |
| 70.4 s | parallel staging copy (8 workers) | byte-identical `4d106bd7…` |
| 67.9 s | pipelined two-region upload | byte-identical `4d106bd7…` |
| **62.4 s** | **f16 FFN default** | **cos 0.999893, PSNR 39.44 dB** |

−22.2%, of which 19.7 points are byte-identical. The three falsified hypotheses (staging
memory type, disk residency, "destination-limited copy") are recorded in LEDGER L32–L36 so
they do not get re-litigated.

**Current per-block budget** (H3_STAGE_TIMING, 50 blocks, f16 path):

| stage | ms/block | note |
|---|---|---|
| load+upload | 106–146 | page-pipelined, DRAM-bound at ~117 ms floor |
| ffn | 115 → ~87 | gateup 70.9, down 35.7; on tensor cores |
| attn | 67.6 | **only ~14.4 is kernel; ~53 is host/interop** |
| adaln | 33.9 | **pure elementwise work — should be ~1 ms** |
| qkv | 18.0 | 11.9 TFLOPS, healthy |
| outproj | 18.1 | healthy |
| norm | 6.4 | elementwise |

**~24 compute dispatches per block** (measured: 1186 dispatches by block 49).

The two red rows are the point of this document: 40 ms/block of elementwise work costing
33.9 + 6.4 ms, and 53 ms/block of attention overhead around a 14.4 ms kernel. Neither is
arithmetic. Both are structural.

## 2. What the ecosystem says — and our code is the documented anti-pattern

Four independent sources describe the exact pattern this engine uses:

> **Vulkan docs, Profiling:** "Calling `vkQueueSubmit` frequently with small amounts of work is
> a major performance killer. Each submission has a high fixed cost. Batch as many command
> buffers as possible into a single submission."
> — https://docs.vulkan.org/guide/latest/profiling.html

> **NVIDIA, Vulkan Dos and Don'ts:** "Don't record tiny command buffers that contain only a few
> small draw calls or small compute dispatches. Each command buffer contains additional GPU work
> inserted by the driver… and **compute work from one command buffer can't overlap with compute
> work in subsequent command buffers, even if there are no barriers**."
> — https://developer.nvidia.com/blog/vulkan-dos-donts

> **Vulkan samples, command buffer usage:** allocate-and-free is "the worst-performing method
> of managing command buffers… significant CPU overhead for allocating and freeing memory
> frequently… Rather than freeing and re-allocating, it is more efficient to recycle."
> — https://docs.vulkan.org/samples/latest/samples/performance/command_buffer_usage/README.html

> **Timeline semaphores in a local Vulkan inference engine:** "Every token in a vanilla Vulkan
> inference engine pays for the GPU to drain, the host fence to wake up, and the next command
> buffer to land before the GPU sees anything to do."
> — https://zolotukhin.ai/blog/2026-05-30-timeline-semaphores-let-zinc-queue-decode-steps-without-a-fence-wait-per-token/

The measurement that makes this concrete for WebGPU/Vulkan generally: submission is ~40% of
CPU time, **12.9 µs per dispatch** purely in the API, 24–36 µs per dispatch end to end
(arxiv 2608.08730, "Dispatch Overhead, Not Kernel Quality"). And a Rust Vulkan backend
reports replacing the per-op submit pattern removed **~30 µs × 9K dispatches = ~270 ms of
pure submit overhead** per run (fuel-vulkan-backend `recorder.rs`).

An open-source project hit our exact symptom and wrote it down: "2819 dispatches ran in the
window, and **each one is `vkQueueSubmit` followed immediately by `vkWaitForFences`**"
(prosper issue #3948). Their fix is the one described in §4.

### What our `wubumm_vk_dispatch` does per call

1. `vkAllocateCommandBuffers` (fresh buffer every dispatch)
2. `vkAllocateDescriptorSets` + `vkUpdateDescriptorSets` (fresh set every dispatch)
3. record, `vkEndCommandBuffer`
4. `vkQueueSubmit` with a freshly created fence
5. **`vkWaitForFences`, blocking the host until the GPU drains** (300 s timeout)

× 24 per block × 50 blocks × 2 steps = **2400 submit+wait round-trips per run**. At the
documented 24–36 µs of pure API cost that is 58–86 ms; the real cost is the fence round-trip,
which on Windows is a kernel-mode wakeup, and the guaranteed loss of any overlap between
consecutive dispatches.

This is why GPU utilisation sits at 47% while every individual kernel is at a healthy
fraction of peak: **the engine is structurally incapable of keeping the GPU fed.**

## 3. The structural insight nobody had noticed

Every block runs the *same sequence* of ~24 dispatches against the *same* VkBuffers, with the
*same* shaders, bindings and pipeline layouts. The only thing that changes between block N and
block N+1 is the *contents* of the weight buffers, which are updated by the upload path, not by
the dispatch path.

**Therefore the block's compute command buffer is invariant across all 50 blocks.** It can be
recorded once at startup and re-submitted per block.

If that holds (it is falsifiable in one run by comparing the recorded push constants across
blocks), the engine becomes:

```
record block plan ONCE  →  for each block: upload weights, submit the same CB, wait once
```

which deletes per-dispatch allocation, descriptor churn, and 23 of 24 fence round-trips, and
lets consecutive dispatches overlap inside one command buffer — the thing NVIDIA says is
currently impossible.

## 4. Proposed restructure, in order of value per unit of risk

**F1 — one command buffer per block, one fence (the big one).**
Record the block's 24 dispatches into a single command buffer with `vkCmdPipelineBarrier`
between dependent ops (compute→compute, SHADER_WRITE→SHADER_READ|WRITE). Submit once, wait
once. Removes 23 fence round-trips and enables intra-block overlap.
Expected: **−25 to −60 ms/block ≈ −1.3 to −3 s/step**. Gate: byte-identical on the
`H3_VK_F16=0` path, cos ≥ 0.999 on the f16 path (same arithmetic, different scheduling — the
byte-identical gate is the strict one and should hold).

**F2 — replay instead of re-record.** If the plan is invariant (§3), record once and submit 50
times. Removes all recording cost; compounds with F1. Cheap to verify, and if the plan turns
out *not* to be invariant, the diff tells us exactly which push constant varies per block.

**F3 — timeline semaphore instead of per-block fence.** Signal a monotonically increasing value
per block; wait on the host only at true observation points (readbacks, end of step). Also
`vkGetSemaphoreCounterValue` is measured at 23 ns vs `vkGetFenceStatus` at 214 ns.
Unlocks overlapping the upload of block N+1 with the compute of block N — the Alpamayo
release/ready pattern — which is what P1b was blocked on.

**F4 — chunked weight prefetch (ChunkFlow).** The literature's newest answer for layerwise
offloading is to chunk each layer's weights and prefetch at chunk granularity with a
communication-aware schedule, reported at **1.28× over SGLang's layerwise offloading**
(arxiv 2605.11335). We already pipeline per tensor (4 chunks/block); smaller chunks with an
explicit budget would smooth the tail. Worth doing after F1–F3, since the transfer is already
near its DRAM floor.

**F5 — kill the attention interop.** 53 of the 67.6 ms is host work around a 14.4 ms kernel.
Either keep attention entirely inside Vulkan (removing the round-trip), or batch the interop
so it costs one crossing per block instead of several. This is the single largest remaining
non-arithmetic block of time after F1.

Explicitly **not** doing: residency (priced at 10% of the stream against a 10× oversubscribed
working set — see H3_STREAMING_PIPELINE.md §3a), and further micro-optimisation of kernels that
are already at healthy TFLOPS.

## 5. Why this ordering

F1–F3 are all scheduling; none changes arithmetic, so all are gated by a hash that already
exists. They attack 24 submits + 24 fence wakes per block, which the ecosystem universally
identifies as the top structural cost, and they unlock the upload/compute overlap that four
earlier attempts could not reach from the transfer side.

Micro-optimising the FFN again would be re-arranging furniture: it is 87 ms of genuine tensor
core work. The 40 ms of elementwise launches and 53 ms of attention handoff are pure overhead,
and no amount of kernel tuning touches them.

## 6. MEASURED RETRACTION — host-side dispatch cost is negligible; the idle time is on the GPU

I instrumented all five phases of every dispatch (descriptor alloc+write, record, submit incl.
fence create, fence wait, teardown) and ran 50 blocks on the f16 path.

```
DPBLOCK 49   desc=0.06  rec=0.56  sub=0.92  wait=138.24  clean=0.47 ms
DPBLOCK 25   desc=0.05  rec=0.50  sub=2.81  wait=142.20  clean=0.48 ms
```

**The entire CPU-side cost of the 24-dispatch structure is ~2.0 ms per block** — 0.3% of a
206 ms compute section and 0.16% of the run. Recording, descriptor churn, submit and the
allocate-and-free teardown are all noise at this dispatch granularity.

So §4's F1 projection (−1.3 to −3 s/step from batching) is **wrong by more than an order of
magnitude**, and §2's headline ("structurally unable to keep the GPU fed") does not survive
contact with these numbers. The citations remain true of the engines they measured — 1144
dispatches per token, 9K per run, one submit per layer — but this engine issues 24 dispatches
whose average GPU duration is 5.8 ms.

**What the numbers actually say.** Compute section 206 ms, of which only 138 ms is inside a
dispatch wait. So:

- 68 ms/block of the compute section is not in a dispatch at all — attention's interop is ~53 ms
  of it, and that is genuine host work.
- GPU utilisation of 47% is consistent with 138 ms busy out of a 312 ms block. The GPU is idle
  ~170 ms per block, and ~106 ms of that is simply the upload, which is serialised against
  compute by construction.

But there is a second reading that the host timers cannot separate, and it matters:
`NUM_PATCHES=784`, so qkv's 18 ms matches ~136 GFLOP at the measured f16 rate — genuine work —
while **adaln costs 33.9 ms for 4.2M elements**, which is roughly 5 ms per small dispatch. At
that size the kernel is sub-millisecond of arithmetic, so either the fence round-trip is
serialising the GPU (≈2–3 ms per submit under WDDM, which would land inside `wait`, invisible to
a host timer) or the per-dispatch full memory barrier is draining the pipeline.

**Deciding that requires GPU timestamps, not host timers** — a `VkQueryPool` around each
dispatch. That is the correct next measurement, and it is cheap.

## 7. Revised ranking (measured, not argued)

1. **Overlap the upload with compute.** Block = upload 106 + compute 206 = 312 ms today; they are
   independent work on independent engines (copy engine vs SMs), so the block should be
   `max(206, 106) = 206 ms` → **~−34%, 62.4 s → ~45 s**. Requires double-buffered weight buffers
   (1.54 GB VRAM, we have 3.88 GB free), a second `VkQueue` (`qinfo.queueCount = 1` today, but
   Turing exposes 16 per family) and an upload thread. No unknown physics; this is what P1b always
   wanted and it no longer needs the compute path to be asynchronous.
2. **Attention interop**, 53 ms/block ≈ 2.6 s/run of pure host handoff around a 14.4 ms kernel.
3. **Per-dispatch GPU latency**, if GPU timestamps confirm it — worth ~60 ms/block.
4. F1/F2 (batching, replay) are demoted: the host cost they remove is ~2 ms/block. They would only
   pay off through #3, which is a different measurement.

F3 (timeline semaphore) survives with a changed justification: it is the synchronisation
primitive #1 needs to make the copy engine's completion visible to the compute queue without a
host round-trip.
