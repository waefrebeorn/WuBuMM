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

## 1a. Measured since writing this: the 169 ms is DISK, not memcpy

Three findings that redirect the whole plan. Each was measured, not reasoned:

1. **The machine memcpys 735 MB at 13.22 GB/s single-threaded** (numpy `copyto` between two
   anonymous buffers; 2/4/8 threads give 13.9/13.2/13.0, i.e. already DRAM-bound). The
   engine achieves 4.3 GB/s for the same 735 MB. So the copy loop is not the problem and
   threading it would buy nothing.
2. **The staging memory type is not the problem either.** Forcing
   `H3_STAG_CACHED=1` to select memtype 4 (`HOST_VISIBLE|COHERENT|CACHED`) instead of
   memtype 3 gave cpu memcpy **17406 ms vs 16929 ms — no better**. Device memory types on
   this GPU: 3 (host, uncached), 4 (host, cached), 5 (BAR, the 193x trap).
3. **Reading the 37.5 GB checkpoint runs at 2.72 GB/s, identically on three consecutive
   passes** (15.15 / 14.81 / 15.12 s). A cache-warm read would be >10 GB/s and would
   accelerate on pass 2. It does not. **The file is not staying resident: every step re-reads
   37.5 GB from NVMe.**

So the 8.46 s/step of "cpu memcpy" is ~37.5 GB of NVMe traffic at ~4.4 GB/s (partially
cached, hence above the 2.72 GB/s cold rate). It is not CPU work at all.

**RAM can hold it**: 63.9 GB total, **49.0 GB available**, memory load 23%. The checkpoint is
37.5 GB — it fits with 11 GB of headroom.

This reorders the plan: **residency first, overlap second, de-fencing third.** The disk
re-read is the largest single removable cost and the cheapest to implement.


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

### P0 — RAM residency — MEASURED, DOES NOT PAY (kept opt-in, default OFF)

Implemented as `H3_ST_ARENA=1`: `PrefetchVirtualMemory` over the 37.5 GB mapping. It works
(9.0 s cold / 3.8 s warm, 4.47–10.56 GB/s) and the latent stays byte-identical — and it buys
**nothing**:

| run | cpu memcpy (2 steps) | wall |
|---|---|---|
| baseline | 16929.6 ms | 80.2 s |
| + prefetch | 16398.9 ms | 88.2 s |
| + prefetch + HOST_CACHED staging | 16666.2 ms | 82.6 s |

**Why the disk theory was wrong:** the ~4.6 GB/s staging copy is bound by the *destination* —
writes into Vulkan `HOST_VISIBLE` memory — not by the source. Ordinary host memory copies at
13.22 GB/s but the Vulkan host-visible mapping costs ~3x, and that ceiling is the same whether
the file is resident or not, and whether the staging type is cached or not. A partially-cached
2.72 GB/s read and a 4.6 GB/s destination write are simply the same order of magnitude, which
is what made the disk reading look causal. It was coincidence.

**Consequence for the plan:** making the copy faster is not necessary, because
λ = 274 / (167 + 64) = **1.18** already permits the transfer to be hidden. The lever is
overlap, as originally designed. P0 stays available for a long-lived service where a one-time
cost amortises, but it is not part of the critical path.

## 3a. "Keep the heavy pieces on the GPU" — priced, and it loses to overlap

This is the right instinct (it is what accelerate/device_map does for LLMs), so it deserves
arithmetic rather than a preference. Per-block f16 weights, exactly:

| tensor | bytes | share of block | compute (L17) | λ per tensor |
|---|---|---|---|---|
| qkv (3·IH·H) | 231 MB | 30% | 18.3 ms | **0.95 — cannot hide its own transfer** |
| out (IH·H) | 77 MB | 10% | 18.2 ms | 2.8 |
| fc1 (2·FD·H) | 308 MB | 40% | ~58.8 ms | 2.3 |
| fc2 (H·FD) | 154 MB | 20% | ~58.8 ms | 4.6 |
| **block** | **771 MB** | | **274 ms** | |

50 blocks = **38.5 GB of weights against 3.88 GB of free VRAM**. A working set that is 10×
oversubscribed cannot be held. Concretely:

- **Residency holds 5 of 50 blocks = 10% of the stream.** Best case it removes 10% of the
  ~4 s/step transfer, i.e. ~0.4 s/step.
- **Two streaming slots cost 1.54 GB and remove up to 100%** of that same 4 s/step.

The same VRAM buys 10% via residency or ~100% via overlap. Residency loses by an order of
magnitude, and it loses *because* the working set is 10× VRAM — the LLM analogy does not carry
over, since a 70B model's layer weights are held to avoid re-reading hundreds of MB per token,
whereas here every byte is used exactly once per step and then evicted regardless.

Two refinements the pricing does reveal:

1. **qkv is the one tensor that cannot hide itself** (λ = 0.95: 19.2 ms of transfer against
   18.3 ms of compute). If any residency is spent, spend it there — but qkv is per-block, so
   that still only buys 5 blocks' worth.
2. **The lever that actually "picks and chooses" is precision, not placement.** int8 halves the
   stream to 385 MB/block (and Turing runs INT8 tensor cores at 2× fp16), which is worth 2× what
   any placement decision can buy. That needs a cos ≥ 0.999 gate like the f16 work had.

So the order stays: **overlap first (P1b), then precision (int8/Q8) if the accuracy gate holds.**
Residency is a real technique that does not apply to a 10× oversubscribed working set.

### P1 — Overlap the upload, in two instalments

**P1a (cheap, do first): hide the 167 ms CPU staging copy behind compute.** The prefetch
thread already loads block N+1; have it also perform the staging memcpy into a *second*
staging buffer while the main thread computes block N. Then block N+1 only needs the GPU copy
submitted (64 ms), not the host copy. Requires double-buffered **host** staging (2 × 768 MB of
cheap RAM) and a `upload_add_prestaged()` that records a copy from an already-filled staging
offset instead of memcpy'ing. No VRAM change, no new synchronisation primitives.

Expected: 233 ms → 64 ms of serialized transfer per block → **25.35 → ~16.9 s/step (−33%)**.

**P1b (full): also hide the 64 ms GPU copy.** Two VRAM weight slots (1.54 GB) with the copy
submitted one block ahead on the timeline semaphore already enabled, per Alpamayo's
release/ready pattern. Takes the serialized transfer to zero and the step to ~13.7 s.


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
| baseline | 25.35 s | 167 ms host staging copy + 64 ms link + 274 ms compute, fully serialized |
| P0 residency | 25.35 s | **measured: no change** (L33). Opt-in only |
| **P1a parallel staging copy** | **17.7 s** | **DONE, L34: −30%, byte-identical, default 8 workers, no VRAM cost** |
| + P1b hide the GPU copy | ~13.7 s | −23% more; 1.54 GB VRAM for two slots |
| + P2 single fence/block | ~9 s | −34% more; GPU utilisation 47% → 80%+ |

**P1a is landed and measured.** The copy was never destination-limited in the way I assumed:
it was a *single-core* write-combine limit. Threading it took the copy from 16830 ms to
7666 ms (4.6 → 10.0 GB/s, against a 13.22 GB/s ordinary-RAM ceiling) and the wall from 80.2 s
to 70.4 s, with the latent byte-identical at 1/4/8/12/16 threads. Three candidate explanations
were tested — destination memory type, disk residency, per-core write bandwidth — and only the
third was real. The transfer term is now 77 + 64 = 141 ms/block against 274 ms of compute, so
**λ = 1.95** and there is real margin for P1b.

The tensor-core campaign bought 5.5%. P1a alone bought 12.2%, for a few dozen lines. Gate every
remaining phase on the byte-identical latent — none of them changes arithmetic.
