# H3 streaming pipeline — why we wait, and the design that removes it

Status: design, measured inputs, nothing implemented yet. Every number below is from this
repo's own logs (L26/L30 era, RTX 2080 SUPER, PCIe Gen3 x16 = 13.155 GB/s measured).

## 1. The decomposition — we are not compute-bound, we are serialization-bound

Clean 2-step run, `H3_NO_DEBUG=1 H3_UPLOAD_SPLIT=1`: wall **80.2 s**, of which one-time
init ≈ 34 s. Per step:

| component | per step | per block (50 blocks) |
|---|---|---|
| CPU staging memcpy | 8.46 s | **169 ms** |
| PCIe link (submit+wait) | 3.19 s | **64 ms** |
| compute | 13.7 s | **274 ms** |
| **total** | **25.35 s** | 507 ms |

Two independent serialization losses:

- **The 233 ms of transfer per block is on the critical path**, added to 274 ms of compute.
  Nothing overlaps. That is 46% of every block spent waiting.
- **GPU utilisation is 47% median inside the compute phase** (0 of 47 samples above 90%,
  L18). Every `wubumm_vk_dispatch` ends in `vkWaitForFences`, so the engine drains the GPU
  between ~30 small dispatches per block. Roughly half of "compute" is also waiting.

So the step is 25.35 s where the hardware floor is the larger of {compute, transfer} — and
even compute is inflated ~2x by fence draining.

## 2. What the literature says (and where it says we already qualify)

The governing criterion for weight streaming is
**λ = L · M / W** — L the compute latency between successive matrix multiplies, M the
host→device rate, W the layer weight size. λ ≥ 1 means transfers hide completely at zero
added latency; λ < 1 means the reservoir drains and you pay

    Δ = (N − K) · W / M

(arxiv 2609.21849, "The Weight Is Over — Interactive Diffusion on Consumer GPUs").

For us, including the host memcpy in the transfer term (it is on the critical path and most
treatments conveniently omit it):

    λ = 274 ms / (169 + 64) ms = 1.18

**We already clear the bar — with 18% margin.** The transfer fits under the compute. We are
paying for it because nothing is overlapped, not because the hardware cannot do it. Removing
the host memcpy from the critical path (multithreaded staging, ~10 GB/s → 73 ms) lifts λ to
1.9 and makes the hide robust rather than marginal.

The convergent design across every system surveyed:

- **vLLM-Omni layerwise offload**: one or two blocks resident, `copy_stream` separate from the
  compute stream, prefetch block i+1 during block i, pinned host memory, flat contiguous
  per-layer tensors.
- **MegaTrain / MegaSlide-DiT**: three streams (compute, H2D, D2H) with double-buffered
  weight slots; "the transfer time of each layer's parameters must be fully hidden under the
  preceding layer's computation; violating this overlap condition directly serializes
  execution."
- **Alpamayo pipelined demand layering**: double flat buffer allocated once at max layer size,
  DMA-done event on the prefetch stream, compute stream waits on that event, compute-done
  event gates slot reuse. This is the minimal correct scheme and it is what we should copy.
- **DAK**: warns that a naive 2-deep prefetcher develops bubbles when the interconnect idles
  waiting for compute to release a slot; depth > 2 costs VRAM proportionally. For us a
  transfer is 4.3x shorter than a compute block, so depth 2 has ample slack — no need for
  depth 3.

One attractive idea is **rejected by evidence**: `VK_EXT_external_memory_host` would let us
import page-cache pointers and skip the staging memcpy entirely. FFmpeg disables host pointer
imports specifically on the NVIDIA proprietary driver (`avoid_host_import = driverID ==
VK_DRIVER_ID_NVIDIA_PROPRIETARY`), and CUDA interop with imported memory is documented as
expensive. Do not build on it here; note it and move on.

## 3. The design

### P1 — Overlap the upload (biggest single win, no arithmetic change)

Double-buffered VRAM weight slots + async transfer + timeline semaphore.

- Two slots, each sized to the largest block's f16 weight set (qkv 3×IH×H + out H×IH
  + fc1 2×FD×H + fc2 H×FD) = **770 MB → 1.54 GB for both**. Peak VRAM is 4489 MiB today, so
  this lands near 6.0 GB of 8.0 GB. Allocate once at max block size and reuse, per Alpamayo.
- Slot parity by block index. Compute block N reads slot[N&1]; the transfer for block N+1
  writes slot[(N+1)&1].
- Respect the two dependency edges, both required for correctness:
  - *release*: the copy into slot S for block N+2 must not start until compute of block N
    has finished reading S. Gate the copy stream on a compute-done timeline semaphore value.
  - *ready*: compute of block N must not start until the copy into slot[N&1] signals. Gate
    compute on a copy-done timeline semaphore value.
- We already have `VK_KHR_timeline_semaphore` enabled at device creation, so no new
  extension is needed.
- `wubumm_vk_upload_end()` currently submits and waits; it needs an async variant that
  records the copy, signals a timeline value, and returns. The *single* wait per block moves
  to just before that block's first dispatch.

Expected: 25.35 s/step → **~15 s/step** (transfer hidden; residual from the 18% margin).

### P2 — Stop draining the GPU between dispatches

Every dispatch fences. Replace with: record N dispatches into one command buffer, issue
`vkCmdPipelineBarrier` only where a real data dependency exists (these are already known —
they are the stage boundaries), and wait **once per block** (plus once before a host readback).
The existing `H3_SYNC_STAGES` flag exists precisely because people needed per-stage waits for
timing; that becomes a debug-only path.

Expected: compute 13.7 s → **~9 s/step**, GPU utilisation 47% → 80%+.

This is where the "waiting for no reason" actually lives: we fence ~30 times per block to
protect dependencies we already know statically.

### P3 — Take the host memcpy off the critical path

The staging copy is 169 ms/block at ~4.3 GB/s, single-threaded. Options in order of risk:

1. **Multithread the copy** across 4–8 workers into the pinned staging buffer, or use
   non-temporal stores. Measured elsewhere: non-temporal stores reach full DRAM bandwidth at
   ~16 threads; pageable→pinned copies are a known 1.7–4.3 GB/s floor. Target 10 GB/s
   → 73 ms.
2. **Read straight into pinned memory** at load time instead of a two-hop copy. Requires the
   safetensors reader to land in a `VirtualLock`ed (plus `SetProcessWorkingSetSize`) arena —
   the mechanism already proven in this repo for the Strata/tandem work.
3. Only then consider larger prefetch depth. Depth 2 is already sufficient given P1.

Expected once P1+P3: transfer fully hidden with margin, step = compute-bound.

### P4 — Chunk/batch across blocks (the structural win, larger effort)

The per-block pipeline still alternates compute and transfer at block granularity. Because
each block is used exactly once per step, and steps are sequential, the only way past that is
to overlap *across steps*: prefetch block 0 of step N+1 during block 49 of step N. With
50 blocks of ~770 MB this is the same machinery as P1 with the ring index running across the
step boundary — cheap once P1 exists.

Further ahead: **chunking the token dimension** so a smaller resident slice of weights serves
a larger batch of frames, trading VRAM for arithmetic intensity (the DAK/MegaSlide argument
that a bigger prefill chunk makes compute cover transfers). Our token count is already 860;
this only matters if we increase resolution or frame count.

## 4. Gates

- **P1–P3 are scheduling changes and must land on a byte-identical latent**
  (`4d106bd70db5c2bd56fe6468eb9fb56f09822d4733c37590b2a2252564d553a2`). Any hash movement is
  a bug: these reorder copies and overlap fences, never the arithmetic.
- **Measure warm, twice.** A rebuild evicts the 40 GB checkpoint from page cache; the first
  post-build run reads ~96 s and has twice now looked like a 20–26% regression (L26, L30).
- Never A/B with `H3_TIMING=1` on one side — instrumentation itself costs wall time.
- Read the FINAL cumulative line of `VK-UPLOAD-SPLIT`; `head` sampling produced a false
  14x "upload win" claim once already (L27).

## 5. Summary of the expected path

| phase | step time | change |
|---|---|---|
| today | 25.35 s | transfer serialized, GPU drained between dispatches |
| + P1 overlap upload | ~15 s | −40% |
| + P2 single fence/block | ~9–10 s | −33% more |
| + P3 threaded staging | holds | protects the margin |

The tensor-core work bought 5.5%. This is a 2.5x on the same hardware, on the same
arithmetic, with byte-identical output as the gate. That is the correct next investment.
