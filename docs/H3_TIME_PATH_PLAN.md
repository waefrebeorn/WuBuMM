# H3 time-path plan — the island, the boats, and the routes

The GPU is an island that must never stop working. Boats are in-flight transfers; routes are
the physical paths a byte can take; the trade plan is the schedule that keeps the island fed.

Nothing here is a metaphor for its own sake: every threshold below is a measured number from
this machine, and the plan is falsifiable at each stage.

## 1. The hardware playfield (measured)

| quantity | value | how |
|---|---|---|
| PCIe H2D link | 13.155 GB/s | Gen3 x16 measurement |
| DMA into VRAM, effective | 770 MB / ~64 ms = 12.0 GB/s | 91% of link |
| host memcpy into staging, 1 thread | 4.6 GB/s | write-combine limit |
| host memcpy into staging, 8 threads | 10.0 GB/s | plateau at 8 on 6c/12t |
| ordinary RAM memcpy | 13.22 GB/s | numpy, 735 MB |
| checkpoint | 37.5 GB, fully page-cached | 106 ms/block implies 7.3 GB/s > cold NVMe 2.72 GB/s |
| RAM | 63.9 GB total, 49 GB free | GlobalMemoryStatusEx |
| VRAM free | 3.88 GB (peak 4489/8192 MiB) | |
| f16 weights per block | 771 MB (qkv 231 / fc1 308 / fc2 154 / out 77) | |
| island capacity (compute) | 206 ms/block | stage timing, f16 |
| transfer today | 106 ms/block, fully serialised | |
| GPU busy | 138 ms/block = the measured 47% utilisation | dispatch phase timers |
| copy engine | **separate VkQueue verified** | family 0 reports 16, 2 requested |

The block today is `106 + 206 = 312 ms` because the two halves never overlap. The island idles
for a third of every block.

## 2. The three laws governing the schedule

**Amdahl on the path.** Block = `max(compute, transfer)` when overlapped, `sum` when not.
Today it is the sum. Nothing else about the engine has to change to collect the difference.

**Little's Law** — `concurrency = latency × throughput`. To hide a transfer of duration `T_t`
behind compute of duration `T_c`, the cheaper side must be strictly faster and one unit ahead:
required depth = `ceil(T_t / T_c) + 1 = ceil(106/206) + 1 = 2` buffer sets. Not 3, not 5. Depth
2 is the arithmetic answer, and it costs 2 × 771 MB = 1.54 GB of the 3.88 GB free.

**The DRAM floor.** Every weight byte currently crosses DRAM twice: the CPU writes it into
host-visible staging, then the DMA engine reads it back out. `770 MB × 2 = 1540 MB` at the
measured 13.22 GB/s = **117 ms/block**, and we measure 122. No scheduling change can go below
this. **Only a route that removes one of the two crossings can.**

## 3. Routes — ranked by bytes removed

- **R1 disk → page cache.** Already free and already happening: the 37.5 GB checkpoint fits in
  49 GB of free RAM, which is why the 106 ms/block transfer implies 7.3 GB/s, faster than the
  cold NVMe read of 2.72 GB/s. `H3_ST_ARENA` looked useless because the OS had beaten us to it.
- **R2 page cache → staging** (CPU memcpy, 8 threads, 10 GB/s). 770 MB of DRAM writes.
- **R3 staging → VRAM** (DMA on the copy queue, 12.0 GB/s). 770 MB of DRAM reads.
- **R4 VRAM → SM.** 448 GB/s, not a constraint.
- **R5 page cache → VRAM direct.** Import the file mapping with `VK_EXT_external_memory_host`
  and `vkCmdCopyBuffer` straight out of it. Kills R2 entirely: 770 MB/block instead of 1540,
  so ~58 ms. **This is the only route that breaks the floor.** Risks: `minImportedHostPointerAlignment`
  (typically 64 KB) versus arbitrary safetensors offsets, and driver behaviour for a large
  cached non-coherent mapping. Earlier we measured a 193× penalty importing *write-combined*
  host memory as a staging pool — that was the wrong memory type, and the file mapping is
  ordinary cached RAM. Must be gated byte-identical.
- **R6 int8 weights.** Halves every route at once (385 MB/block). Gated on cos ≥ 0.999.
- **R7 GDS / cuFile.** NVMe straight to VRAM, bypassing RAM entirely. Practically Linux-only;
  not a route on this machine. Recorded so nobody re-proposes it.

## 4. Boats — how much is in flight

Today: 4 boats per block (qkv, out, fc1, fc2), all sailing **between** computes, on the compute
queue, one after another.

Target: the same 4 boats sailing **during** compute, on the copy queue. Measured per-submit cost
is 0.9 ms for 24 submits (~0.04 ms each), so splitting each block into 8–16 chunks of 48–96 MB
is nearly free and smooths the tail. Boat count is not the constraint; *when* they sail is.

## 5. The trade plan

Two threads, two queues, two timeline semaphores.

```
upload thread (queue 1)                      compute thread (queue 0)
for N in 0..49:                              for N in 0..49:
  wait set[N%2] free   (T2 >= N-2)             wait transfer N landed (T1 >= N)  [device side]
  CPU-stage chunks into staging[N%2]           record + submit the 24 dispatches
  submit copies on queue 1                     wait its fence
  signal T1 = N                                signal T2 = N
```

Steady state: the SMs chew block N while the copy engine carries N+1 and the CPU stages N+2.
The island never idles, the link never idles, the CPU lanes never idle.

**Predicted block: `max(206, 106) = 206 ms`** → step 10.3 s, 2-step run ≈ **45 s** (−28% from
62.4 s). With R5 on top, the transfer drops to ~58 ms and the block is compute-bound at 206 ms
with real headroom, which finally makes the attention interop (53 ms) and the per-dispatch
latency the top of the list.

## 6. Stages, each with its own gate

- **S1 — second queue.** DONE: family 0 reports 16 queues, 2 requested, `copy_queue` obtained,
  latent unchanged (`ecda4cdb…`).
- **S1.5 — prove the boats can sail at all (DONE, 75% efficiency).** A standalone probe: submit ~1 s of compute on
  queue 0, then immediately time a 770 MB copy on queue 1. ~64 ms means the copy engine runs
  beside the SMs; ~1 s means this driver serialises them and the whole plan collapses back to
  the sum. **Cheapest decisive test in the plan; do it before writing the pipeline.**
- **S2 — prefetch thread + double-buffered weights.** Block should approach
  `max(206, 106) + ε`. Gate: latent identical to the current default (`ecda4cdb…`).
- **S3 — chunked boats.** 8–16 chunks per block; tune only if S2 shows tail bubbles.
- **S4 — R5 direct-from-page-cache.** The floor breaker. Gate: byte-identical.
- **S5 — int8.** Gate: cos ≥ 0.999.

## 7. What would falsify this plan

- Copy engine serialises with compute on this driver → S1.5 fails → block stays 312 ms and the
  remaining levers are R5/R6 only.
- 2 × 771 MB of weights plus workspace does not fit 3.88 GB free VRAM. (It does: 1.54 + ~0.5 GB
  workspace = 2.0 GB. Peak today is 4489 MiB, so the ceiling is around 7.5 GB of 8.)
- CPU staging (77 ms) cannot keep ahead. (It can: 77 < 206.)
- The page cache stops holding 37.5 GB under pressure → the disk (2.72 GB/s → 283 ms/block)
  becomes the wall and every schedule in §5 becomes disk-bound. This is the one environmental
  risk, and it is why S2 must be measured with `H3_NO_DEBUG=1` and a repeat run.

## 8. R2X — measured: removing the staging write is worth 75 ms/block

`H3_SKIP_STG=1` records every vkCmdCopyBuffer but never fills the staging region. The latent
output is garbage by construction; the timings are not.

```
load+upload, blocks 10/25/49, staging ON :  141.36  148.21  138.77 ms
load+upload, blocks 10/25/49, staging OFF:   66.15   66.88   67.77 ms
```

**75 ms/block = 3.75 s per 2-step run** sits in route R2 alone, and it is exactly the
`770 MB write + 770 MB read` DRAM cost predicted in §2. Removing it does not need
`VK_EXT_external_memory_host` and does not need double-buffered VRAM: **have
`load_block_weights` read the file straight into the staging mapping** instead of into
malloc'd host buffers that a second pass then copies.

The file read is already off the critical path — the existing prefetch thread loads block N+1
during block N's compute. So merging the load with the staging keeps that overlap and deletes
the copy:

- today: prefetch read (overlapped) → **staging memcpy 75 ms** → DMA 66 ms → compute 206 ms ⇒ 347 ms
- R2X:   prefetch read directly into staging (overlapped) → DMA 66 ms → compute 206 ms ⇒ **272 ms**

That is −13.5% for a contained change to one function plus a deterministic offset table, and it
composes with the queue overlap (§5), which then hides most of the remaining 66 ms.

Sequence that follows: **R2X first** (measured, contained, no new VRAM), then the prefetch
pipeline, then R5 only if the DMA still shows up in the block.

## 9. Correction — HAGS is ON, and always has been

I reported that `HwSchMode` was "not set, therefore HAGS is off". That inference was wrong.
The user pointed at the Settings page showing **Hardware-accelerated GPU scheduling: On**, and
the registry agrees with the UI rather than with me: the `GraphicsDrivers` key carries no
`HwSchMode` value at all on this build (DxgKrnlVersion 0x11007), because HAGS is the platform
default and the value is only written when someone changes it. Absence of the value is not
evidence of the feature being disabled.

Consequence for the plan: **the measured 75% overlap efficiency is the real property of this
platform**, not an artefact of a disabled scheduler, and there is no free system-level lever to
pull. The remaining 25% is genuine bandwidth contention between the copy engine and the SMs, and
the ways to attack it are fewer bytes (R2X, R6) and better chunking (S3) — not an OS toggle.

## 10. S2 design — R2X refactor, written to be mechanical

Why a refactor and not a tweak: `load_block_weights` already gets its F16 weights as **pointers
into the mmap** (`wubumm_st_get_raw`), so the page cache *is* the source and there is no "read"
left to remove. The 75 ms is purely the `mmap -> staging` memcpy in `wubumm_vk_upload_add_off`.
The only way off the critical path is to run that memcpy on the **existing prefetch thread**,
which already runs during block N's compute loading block N+1.

### 10.1 Extract the upload sequence

Move the ~20 `wubumm_vk_upload_add*` calls currently inlined in the block loop (both the
`gpu_dequant && bw.qkv_i8` branch and the F32 branch) into one function:

```c
typedef enum { UPLOAD_IMMEDIATE, UPLOAD_STAGE, UPLOAD_REPLAY } upload_mode_t;

/* mode STAGE  : memcpy every tensor into the R2X staging region, record (dst,off,size,src_off)
 *               into plan[parity]. No Vulkan calls. Safe on the prefetch thread.
 * mode REPLAY : for each plan item, vkCmdCopyBuffer(staging[src_off] -> dst[off]); no memcpy.
 *               Main thread only.
 * mode IMMEDIATE: today's behaviour, the fallback if anything is off. */
int upload_block_weights(wubumm_vk_ctx_t *vk, const BlockWeights *bw, upload_mode_t mode, int parity);
```

This also removes a 60+ line inline block from the block loop, which the creed wants anyway.

### 10.2 The staging region and the plan

- One dedicated host-visible buffer, `r2x_stg`, **800 MB** (a block is 771 MB; the current pipe
  regions cap at 768 and a block straddles them, which is why parity cannot reuse them).
- `stage_item_t plan[2][64]` with `{size_t src_off, size_t size; wubumm_vk_buf_t *dst; size_t dst_off;}`
  — double-buffered by parity so the prefetcher can build N+1 while N is being replayed.
- A single `int plan_ready[2]` gate: the prefetch thread waits for `plan_ready[p] == 0` before
  building, sets it to 1 on completion; the main thread clears it after replay.

### 10.3 Threading and ordering

```
prefetch thread (already exists)                 main thread
load_block_weights(st, bl+1, &prefetch_bw)
upload_block_weights(vk, &prefetch_bw, STAGE)    ... compute block bl ...
  -> memcpy 771 MB into r2x_stg (75 ms, but     at bl+1:
     it lands under block bl's 206 ms compute)     upload_block_weights(..., REPLAY, p)
                                                   -> records ~20 copies, submit, wait 66 ms
```

No new threads, no new VRAM, no external-memory extensions. The weights buffer stays single.

### 10.4 Invariants and gates

1. The `mmap` must stay mapped until the memcpy completes — it already outlives the run.
2. `r2x_stg` is written by the prefetch thread and read by the DMA engine on submission; the
   Vulkan spec requires the host write to be visible. Because the two are separated by a
   thread join (`WaitForSingleObject` on `hPrefetch` at the top of the next block) and the copy
   is submitted afterwards, a plain `vkQueueSubmit` after the join is sufficient — but we keep
   the existing per-dispatch `HOST_WRITE -> SHADER_READ` barrier as belt and braces.
3. Gate: **latent must stay `ecda4cdb…`**. This changes the data path, not one number of
   arithmetic, so anything other than byte-identical is a bug.
4. Fallback: `H3_R2X=0` restores `UPLOAD_IMMEDIATE`, which is today's measured path.
5. Measure as a repeat run, blocks 10/25/49, expecting load+upload ~66-70 ms against today's
   ~141 ms.

### 10.5 Expected

`347 -> 272 ms/block`, i.e. **62.4 -> ~54 s** for the 2-step run, with the latent unchanged.
After that, S3 (queue overlap at the measured 75%) hides most of the remaining 66 ms.
