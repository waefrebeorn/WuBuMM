# H3 hardware flow — tandem planning and batching for max speed

The question is not "what kernel is faster" but **which hardware is scarce for which
operation, and when**. Mismatch the two and no kernel optimisation saves you.

---

## 1. The resource map (measured, this box)

| resource | quantity | what it costs | who is idle when |
|---|---|---|---|
| GPU tensor cores | 7.84 TFLOPS measured (half-rate f32-accum path) | 206 ms/block compute | during every upload |
| GPU SMs | busy **138/312 ms = 47%** | — | 53% of the run |
| PCIe Gen3 x16 | 13.155 GB/s | 66 ms/block weights | during compute |
| **DRAM (host)** | 13.22 GB/s | 75 ms/block staging | shared by copy and DMA |
| CPU (Ryzen 5 3600, 6c/12t) | ~10 GB/s with 8 workers | 75 ms staging | during GEMMs |
| host RAM | 63.9 GB (49 free) | page cache holds 37.5 GB ckpt | — |
| VRAM | 8 GB, **3.88 GB free**, 7.5 GB in use | batch activations | during upload |

**The asymmetry that decides the architecture:**

```
weights per block      770 MB  (f16)   <- the expensive thing
activations per block  ~120 MB (f32)   <- the cheap thing, and it is ALL a request costs
```

A request is ~120 MB of activations against 770 MB of weights. **The weights are 6× the
request.** Everything below follows from that single ratio.

---

## 2. What the serving literature says (and why it applies here)

- *"Running 100 two-second requests one after another makes the 100th user wait over three
  minutes while streaming weights 100 separate times (98% ALU idle)."* — that is our
  current design, exactly, at 62 s per request and weights re-streamed every block.
- *"Advancing b concurrent users together reads the model weights once per step for all b
  users, multiplying throughput 30–50×."*
- The cost model: `t(b) ≈ (B_weights + b·B_activations) / bandwidth`. Batch size amortises
  the **weight** term and only adds the activation term proportionally.
- GEMM efficiency also rises with M: NVIDIA's own guidance notes throughput falls sharply
  when a swept dimension is small, and improves with diminishing returns as `N·P·Q` (our M)
  grows.

We are at **M = 944** and measuring **16.2 TFLOPS** on qkv against a ~40 TFLOPS class
ceiling — i.e. **40% of peak, partly because M is small**. Batching raises M *and*
amortises weights. Two gains for one change.

---

## 3. The plan: make the weights the loop invariant, not the request

**Current loop** (request-major, weights re-read per block per step):

```
for step in 2:
    for block in 50:
        stage 770 MB weights  -> DMA -> compute(M=944, one request)
```
Weight bytes streamed per run: **50 × 2 × 770 MB = 77 GB**.

**Proposed loop** (block-major, one weight stream per block per step, B requests inside):

```
for step in 2:
    for block in 50:
        stage 770 MB weights  -> DMA ->
            compute(M = B × 944, B requests concatenated)
```
Weight bytes streamed per run: **unchanged at 77 GB, but serving B requests instead of 1.**

The loop is already block-major; the change is that **M carries B requests instead of 1**.
That is a `pad_rows`/`total_tokens` change plus per-request row offsets, not a rewrite.

### Why M-batching rather than looping requests sequentially

Looping B requests through one resident weight block would amortise weights but leave the
GEMM at M=944 each time (still 40% of peak). Concatenating them gives **one GEMM at
M = B×944**, which amortises weights *and* improves tensor-core utilisation. The literature
is explicit that batching's GEMM gain comes from raising the effective M, so take both.

### The arithmetic (per block, B requests)

| B | M | compute (est.) | weights | total/block | per request | vs 347 ms |
|---|---|---|---|---|---|---|
| 1 | 944 | 206 ms | 66 ms | 272–347 | 347 | — |
| 2 | 1888 | ~330 ms (1.6×, not 2×) | 66 ms | ~400 | **~200** | **−42%** |
| 4 | 3776 | ~580 ms (2.8×) | 66 ms | ~650 | **~162** | **−53%** |

The `1.6×`/`2.8×` are the point: compute grows **sublinearly** with B because GEMM
efficiency rises, and the weight term is flat. Both effects push the same way.

### VRAM check (the binding constraint)

Activations at B=2: the three FFN buffers go 324 MB → 648 MB, adaLN 101 → 202 MB, latents
are trivial. Against **3.88 GB free**, B=2 fits comfortably, B=4 (~1.3 GB) fits, B=8 (~2.6 GB)
does not leave room for the VAE. **Target B = 2 first, then 4.**

---

### Mechanical spec for B > 1 (the part that would silently break)

`total_tokens` appears **136 times** and `pad_rows` **11 times** in the engine, and nearly all
of those are size computations that scale for free once the token count grows. The audit
found one place where scaling would produce **wrong results rather than slow ones**:

> **Attention must not be batched.** Q·K over a concatenated 2×944 token axis lets request A's
> tokens attend to request B's. The GEMMs may concatenate (that is where the win is), but
> attention has to stay block-diagonal.

So the split is:

| stage | batched? | how |
|---|---|---|
| qkv / out / fc1 / fc2 GEMMs | **yes** — one GEMM at M = B×944 | automatic once `total_tokens` scales |
| attention | **no** — B launches | call the existing kernel B times with `tokens = 944` and a per-request row offset |
| RMSNorm / SwiGLU / gated residual | **yes** | elementwise over the concatenated axis |
| adaLN modulation fill | **yes, but per segment** | `h3_fill_bcast` needs per-request tag boundaries (see below) |
| sampling / timestep | shared | all B requests share the schedule — same step count |

Concrete changes:

1. `int total_tokens = NUM_PATCHES + video_start;` → `total_tokens_per_req` stays as is, and
   `total_tokens = B * total_tokens_per_req`. Every derivative size (`x_bytes`, `qkv_bytes`,
   `adaln_bytes`, `pad_rows`) then scales automatically — **but `pad_rows` must be recomputed
   from the new total**, not multiplied, or M stops being a clean multiple of 64.
2. Add `size_t req_off[B]` = `{0, tokens_per_req, 2*tokens_per_req, …}` and pass it to the
   attention call site, which currently passes one contiguous range. That call site is a
   single statement today (`h3vk2_safetensors_v2.c` L2263):

   ```c
   cuda_h3_attn_device_tiled(gpu_q->cuda_ptr, gpu_k->cuda_ptr,
                             gpu_v->cuda_ptr, gpu_attn_buf->cuda_ptr,
                             total_tokens, HEADS, HDIM)
   ```

   Buffers are `[token][head][dim]`, so request `b` starts at float offset
   `b * tokens_per_req * HEADS * HDIM` (= `b * tokens_per_req * IH`). The batching change is
   a loop over `b` with `tokens = tokens_per_req` and that offset added to all four pointers.
   Nothing in the attention kernel changes; it already takes a token count.
3. `h3_fill_bcast(dst, params, off, add, total_tokens, text_len, video_start, audio_rows, hdim)`
   currently walks `[0,text_len) → [text_len,mid_end) → [mid_end,total)` for one request.
   With B requests the tag pattern repeats per segment, so it becomes a loop over B with
   `dst += seg_len*hdim` and the same three boundaries relative to the segment.
4. Latents: one `gpu_x` becomes B buffers (or one buffer with a per-request offset). Each
   request's output rows are copied back to its own latent at the end.
5. The per-request gate **is the whole safety net**: run the same prompt at B=2 and at B=1 and
   assert each request's latent is **byte-identical**. Any cross-request contamination in
   attention, any wrong tag boundary, and any off-by-one in `req_off` shows up immediately as
   a hash mismatch. This gate is stronger than a cosine and costs nothing extra.

**Deliberately not in scope for the first cut**: continuous batching (requests arriving and
leaving mid-flight). Fixed B is a static batch, which is what an agent pipeline needs and
what keeps the gate simple.

---

## 4. Tandem scheduling — who works when

Four resources, four different natural speeds. Tandem means each is busy in its own window,
and every handoff is a semaphore, never a host wait.

```
block N:   [CPU stage N+1 .........][        idle        ]   <- R2X prefetch (built)
           [DMA weights N ......................]           <- copy queue (built)
           [GPU compute N (B requests) ....................]
block N+1:                       [CPU stage N+2 .....]
                                 [DMA weights N+1 ....]
                                 [GPU compute N+1 ................]
```

Targets per phase:
- **CPU** — staging only (75 ms/block), plus f16 conversions and request prep. It must never
  touch the critical path; today R2X hides it (`LOADSPLIT read=0.0 ms`).
- **DMA engine** — weights only (66 ms/block). Never activations; those stay resident.
- **GPU tensor cores** — GEMMs and attention (f16). Nothing else.
- **GPU CUDA cores** — elementwise, norms, adaLN modulate, SwiGLU. These are bandwidth-bound
  and small; they should be fused (A3) rather than tuned.
- **Host RAM** — page cache (37.5 GB ckpt), the 820 MB INT8/R2X staging, and B latents.
- **VRAM** — one weight block (770 MB), the export buffers for CUDA attention, and B
  activation sets.

**The hard rule**: no `vkQueueWaitIdle` and no `cudaDeviceSynchronize` on the block path.
Today there are three such stalls per block (A2, L44) — they are the largest measured
avoidable cost and they defeat any tandem plan, because a full drain forbids overlap by
construction.

---

## 4b. Concurrency rules for co-scheduling (researched, not assumed)

The tempting move is "run elementwise on CUDA cores while GEMMs run on tensor cores". The
literature says it works, but only under specific conditions, and it lists the traps:

1. **Complementary resource kernels can share an SM.** KerColle's framing is exactly our
   case: *"overlap Tensor-Core-dominant compute-bound kernels with CUDA-Core execution of
   bandwidth-bound kernels"* — GEMMs need tensor cores, norms/adaLN/SwiGLU need ALU and
   bandwidth. They are complementary by construction.
2. **`stream priority` cannot recover missed residency.** Priorities only decide *dispatch
   selection*, not admission: *"if a large compute kernel has already filled the GPU, a
   higher-priority stream still has to wait for SM slots."* The dominant factor is whether
   the light kernel was launched early enough to get residency before the heavy one filled
   the machine.
3. **Big GEMM blocks starve co-residency.** *"GEMM thread blocks consume nearly the full
   register budget and most of the shared-memory budget."* — but **our GEMM is unusually
   light**: `local_size_x = 32`, one warp per 16×16 tile. That is far below a 256-thread
   CUTLASS-style block, which is precisely the condition under which co-residency has room.
   Our 47% GPU-busy measurement is consistent with an SM set that is *not* saturated.
4. **Sharing an SM costs each kernel.** Co-residency reduces tiles/registers per kernel, so
   expect per-kernel slowdown — the win is net throughput, not net latency of either kernel.

**Therefore**: do not start with stream concurrency. The 53% idle is dominated by **three
full stalls per block** (A2: two `vkQueueWaitIdle` plus a device-wide
`cudaDeviceSynchronize`), and concurrent kernels cannot fill time that a drain forbids.
Sequence: kill the stalls → batch M → then co-schedule elementwise behind GEMMs.

---

## 5. Order of implementation

1. **Kill the three stalls** (A2) — two `vkQueueWaitIdle` plus a device-wide
   `cudaDeviceSynchronize` per block. This comes first because a drain forbids overlap by
   construction, so nothing else in this document can take effect until it is gone. Gate:
   byte-identical.
2. **Batch M to B=2** — the biggest single lever in the project (−42% per request), and the
   loop is already block-major. Needs: per-request row offsets, `total_tokens` scaling,
   B latent buffers.
   **Gate: per-request latent byte-identical to the B=1 run.** Batching must not change a
   single bit of any individual result.
3. **INT8 weights (W8A16)** — halves the weight term; with B=2 that term is ~17% of the
   block, so this is now a smaller lever than batching, and it should be sequenced after.
4. **f16 activations** (~19 ms/block) and **attention f16** — compute-side pair.
5. **VAE decode** — measured separately; on 8 GB it may be the largest term of all (A8).

Note the reordering: **batching outranks INT8 and the kernel work.** Weight traffic per
request falls 2× from batching with no precision risk at all, while INT8 buys the same
halving with a numerical gate attached.

---

## 6. What would falsify this plan

- If compute does **not** grow sublinearly (i.e. B=2 costs a full 2×), batching still wins
  on the weight term alone: 347 → (412+66)/2 = 239 ms/request, −31%. The plan survives, just
  with a smaller number.
- If VRAM cannot hold B=2 activations alongside the VAE, B=2 waits for the VAE to be tiled
  or for INT8 activations.
- If per-request latents are not bit-identical at B=2, the batching implementation is wrong
  (row offsets), not the idea.

---

## 7. Sources

- d2l.ai model-serving: serial serving streams weights per request; batched decode reads
  weights once for b users (30–50×); `t(b) = (B_w + b·n·B_kv)/β`
- NVIDIA, "AI Model Co-Design": throughput falls sharply when a swept dimension is small;
  efficiency improves as M grows with diminishing returns
- LiquidGEMM (arXiv 2509.01229): batching's gain is raising effective M; arithmetic
  intensity bounded by tile size
- Optimus / dLLM-Serve / Sangam: continuous and phase-aware batching in diffusion-style
  serving; small batches already saturate when each request carries a block of compute
- This repo's own measurements: 47% GPU busy, 138/312 ms; 16.2 TFLOPS at M=944;
  770 MB weights vs ~120 MB activations per block
