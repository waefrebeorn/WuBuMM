# H3 next angles — research-backed plan (stream-safe)

Written while the owner streams: **nothing in this document requires the GPU to
execute**. Shader authoring, harness building and code reading are all CPU work.

---

## 0. Sitrep — measured, verified

| run | wall (2 steps) | gate |
|---|---|---|
| start of night | 80.2 s | byte-identical `4d106bd7` |
| pipelined upload | 67.9 s | byte-identical |
| f16 FFN | **62.4 s** | cos 0.999893 vs f32 (`ecda4cdb` is the f16 contract) |
| R2X prefetch (opt-in) | 61.7 s | byte-identical `ecda4cdb` |

Cumulative **−22.2%**, all of it byte-identical or cos ≥ 0.999.

**Exhausted as levers (measured, retracted, or refused):**
- dispatch batching — 2.0 ms/block host cost, 0.16% of the run (L38 retraction)
- GDS/cuFile — Linux-only in practice
- GPU DMA from the page cache — `VK_ERROR_OUT_OF_DEVICE_MEMORY` on the file view (L42)
- more overlap — copy-engine probe and R2X both lose the same ~25% to contention (L39, L43)

The pattern across all four: **scheduling is done**. What remains is fewer bytes
and cheaper compute.

---

## 1. Cost map (measured, per block)

```
load+upload   141 ms   staging memcpy 75 (8 threads) + DMA 66 (13.2 GB/s link)
compute       206 ms   GPU busy 138/312 ms  ->  47% utilisation
total         347 ms
```

Compute internals that are actually known:

| item | cost | note |
|---|---|---|
| adaLN | 33.9 ms | 4.2M elements — this is **weight streaming**, not math |
| qkv GEMM | 18.0 ms | 136 GFLOP at f16 — healthy |
| attention kernel | 14.4 ms | but ~53 ms of host interop around it |

---

## 2. Ranked angles

> **Priority note.** A8 (VAE decode) overtook A1 at the top of this list after research:
> on a card below SGLang's 16 GB resident-VAE threshold, decode is published at the
> **150 s** class rather than 13 s. If that is what we measure, decode is ~70% of request
> latency and no kernel optimisation matters until it is fixed. `VAE-TIMING` decides it in
> one run, which is why it is step 1 of §4.

### A1 — INT8: W8A16 passes the gate, W8A8 does not (measured)

**Verdict first, because it changes the target.** Full W8A8 cannot meet this project's
cos ≥ 0.999 gate; the *weights-only* half can, and that is where the bytes are.

**Measured on the real checkpoint** (`tools/i8_weight_error.py`, 7 blocks × 4 linears):
per-channel symmetric INT8 gives per-tensor cos **0.999880–0.999949**, worst
**0.999674** at `blocks.49.mlp.fc2`. All inside the gate.

**Measured for activations** (`tools/i8_act_sim.py`, `tools/i8_alpha_sweep.py`), on
heavy-tailed activations at kurtosis ~900:

| scheme | GEMM cos |
|---|---|
| per-tensor INT8 | 0.9857 |
| per-token dynamic INT8 | 0.9961 |
| + SmoothQuant α=0.5 | 0.9981 |
| + best α found (0.6) | **0.99821** |

No α reaches 0.999. Per-token dynamic is still worth 0.010 over per-tensor — so the
design choice in `quant_act_i8.comp` is correct — but correctness, not efficiency, is
what stops W8A8 here.

**So the target is W8A16**: int8 weights, f16 activations, dequantised on the GPU exactly
as the engine already does. Per block the four big linears are **735 MB at f16 → 368 MB
at int8, precisely 50.0%**, worth roughly 31 ms of link plus 40 ms of staging per block
(~3.5 s/run). The accuracy risk sits entirely on the activation side, and W8A16 does not
touch it.

**Enabling problem, stated plainly**: the checkpoint we run has 1082 tensors —
360 F32, 302 F16, 220 BF16, and 200 U8 that are only 72-byte `comfy_quant` markers,
**zero I8 weights**. The weight loader checks `st_is_i8()` *per tensor*, so every block
falls into the F16 branch and points `bw->qkv_f16` straight at the mmap. That is why we
upload ~770 MB/block.

A trap worth knowing: the startup banner prints `WEIGHT_DEQUANT: CPU + CONVROT UNROTATE`
because `comfy_quant` exists, but that is only the *mode flag*. With no I8 tensors the
dequant code never executes. Reading the banner as "we are already dequantising" is wrong
— the arithmetic says otherwise (770 MB/block at 13 GB/s ≈ 59 ms, and the link measures
66 ms; an int8 block would be ~30 ms).

`tools/quantize_i8_weights.py` therefore produces a file the engine will consume as-is:
same names, `.weight` as I8, `.weight_scale` as F32, and deliberately **no**
`comfy_quant` markers so `convrot` stays off and `gpu_dequant` stays on. Then `st_is_i8()`
is true, the int8 branch runs, and the weights go up the link at half size.
**Validated on block 0** (L46): 735 MB → 367.7 MB, byte-exact round trip, offsets tile
correctly, and the canonical `safetensors` library parses it.

Two open items: the full 50-block conversion (≈9 GB of int8 weights, and either a whole
converted checkpoint or an int8 overlay the loader prefers by name), and the fact that
`gpu_dequant` is still forced off whenever `pi3_adapter` is set.

The three shaders below remain the right artefacts if the gate is ever relaxed or the
activations turn out tamer than the simulation's kurtosis-900 stress case.

**Hardware is confirmed, not assumed.** Khronos' cooperative-matrix deck lists
`A=B=INT8, C=D=INT32` as natively supported on NVIDIA, and gives **RTX 2070
(Turing) = 66.0 INT8 TOPS** — against our measured **7.84 TFLOPS f16**. Independent
corroboration: Vulkbench on a 2080 Ti measures INT8 DP4A at **58.74 TOPS vs 15.76
TOPS generic (3.7×)**.

**The accuracy recipe is published and specific** (do not improvise it):
- per-channel (per-output-row) INT8 weights, **per-token dynamic** activations
- SmoothQuant outlier migration at **α = 0.5**
- protect a small fragile set (~8% of linears, mostly down-projections) in f16
- naive per-tensor INT8 collapses under the outliers — video DiT activations show
  kurtosis up to 2.4e5 and outliers >500σ
- reported: INT8 holds the FP8 quality ceiling; 1.30× latency in Q-ARVD; W8A8
  HiF8 keeps 35 of 40 blocks lossless

**MEASURED on the real checkpoint (CPU only, no GPU) — `tools/i8_weight_error.py`:**
per-channel symmetric INT8 (one scale per output row, [-127,127]) applied to the actual
f16 weights, dequantised, compared against the original:

| block | worst tensor cos in that block |
|---|---|
| 0 | 0.999896 (out_proj) |
| 1 | 0.999892 (qkv) |
| 2 | 0.999880 (qkv) |
| 25 | 0.999915 (fc2) |
| 47 | 0.999877 (fc2) |
| 48 | 0.999878 (fc2) |
| **49** | **0.999674 (fc2)** |

Reading: per-channel INT8 weights are **comfortably inside the 0.999 gate on their own**
(rel_rms 1.0–1.6%, and cosine stays ≥ 0.99988 everywhere except the last block). Block 49's
`mlp.fc2` is a genuine outlier at 0.999674 — consistent with the published finding that
boundary blocks carry different statistics from middle blocks, and it appears here at the
*tail* only, not the head. So the fragile-layer protection should be spent on the final
block(s) rather than spread evenly.

This retires the weight half of A1's risk. What remains is the activation half, which is
what `quant_act_i8.comp` handles and which cannot be tested without real activations from
a GPU run.

**We already have scaffolding**: `gpu_dequant`, `bw.qkv_i8 / out_i8 / fc1_i8 / fc2_i8`.

**STATUS — the kernel set is WRITTEN and COMPILE-VERIFIED (no GPU needed):**
- `shaders/quant_act_i8.comp` — per-token dynamic quantisation, one workgroup per row,
  shared-memory max reduction, `scale = max/127`, clamp to [-127,127]
- `shaders/gemm_coopmat_i8.comp` — int8×int8→int32, same 16×16 tiling as the f16 kernel
- `shaders/dequant_i8_gemm.comp` — `Ci32 * sa[row] * sw[col]` epilogue
- `tools/spv2h.py` — SPIR-V → C header, matching the existing generated form
- headers in `src/vulkan/*_shader.h`, verified **byte-identical round-trip** to the .spv

`spirv-dis` confirms real tensor-core instructions, not emulation:
`OpTypeCooperativeMatrixKHR %char ... ` twice (A and B), `%int` accumulator, and
four `CooperativeMatrixMulAddKHR` per loop body.

The checkpoint already carries per-channel weight scales (`*.weight_scale`), so only
activations need runtime quantisation — which is why `quant_act_i8.comp` is the only
new quantiser required.

**Gate**: cos ≥ 0.999 against `ecda4cdb`.
**Falsify first**: quantize ONE block's qkv, run one step, measure cos. If a
single block at W8A8 falls below 0.999 even with SmoothQuant, the recipe needs
the fragile-layer protection before it goes further.
**Effort**: shader + calibration + gate. Days, not hours.

### A2 — attention interop: two full pipeline drains per block

**The import is NOT the problem.** The 4 exported buffers are imported once at setup
(`for i < 4: export → cuda_h3_import_win32`), and VUDA (arxiv 2605.01352) prices the
export/import path at ~**1 ms at 4 buffers** — a per-buffer ioctl, once. My earlier
"import per block" suspicion is refuted by the source.

**What the source actually does, per block, in the attention section:**

```c
wubumm_vk_queue_wait(vk);              // vkQueueWaitIdle  -- full drain, host blocks
cuda_h3_qknorm_rope(...);              // CUDA launch
cuda_h3_attn_device_tiled(...);        // CUDA launch + cudaDeviceSynchronize (verified at L166)
wubumm_vk_queue_wait(vk);              // vkQueueWaitIdle again -- second full drain
```

Verified, not inferred: `wubumm_vk_queue_wait` is literally `vkQueueWaitIdle` (L2359),
and `cuda_h3_attn_device_tiled` ends with `cudaDeviceSynchronize()` — **device-wide**,
not stream-scoped (L166 of cuda_h3_attn_tiled.cu). So each block pays at least three
full stalls, 100 times per run, and every one of them idles the GPU while the host
round-trips. That is the "53 ms of non-kernel time" — stall, not arithmetic, which is
why the kernel itself is only 14.4 ms.

**Fix, in two tiers:**

*Tier 1 — one line, no protocol change.* `cudaDeviceSynchronize` → `cudaStreamSynchronize`
on the attention stream. Device-wide means "wait for every stream on the card"; we only
need "the attention kernel finished". Cheap, safe, immediately measurable.

*Tier 2 — the documented pattern.* NVIDIA's guidance and the CUDA handbook describe
zero-copy interop: export a **timeline** semaphore from Vulkan, import it with
`cudaImportExternalSemaphore`, and let each side wait on a per-block value with
`cudaWaitExternalSemaphoresAsync` / `vkWaitSemaphores`. The host never blocks at all.
Timeline semaphores are already enabled in this engine. VUDA (arxiv 2605.01352) states
the boundary clearly: the export/import path costs a per-buffer ioctl (~1 ms at 4
buffers, once), and after that *"every subsequent kernel launch proceeds at native speed
with no interception."*

Design (value N = block counter):
1. Vulkan writes q/k/v, signals `sem_vk = N`
2. CUDA waits `sem_vk >= N` (stream-ordered, host never blocks)
3. CUDA runs qknorm+rope then attention on the same stream (no intra-CUDA sync needed)
4. CUDA signals `sem_cuda = N`
5. Vulkan waits `sem_cuda >= N` before reading `gpu_attn_buf`

**Gate**: byte-identical — the kernels and their order do not change, only who waits.
**Expected**: up to ~50 ms/block ⇒ **~2.5 s/step, ~5 s/run (−8%)**.
**Falsify first**: time the two `wubumm_vk_queue_wait` calls separately. If they are
already cheap, the 53 ms is elsewhere and tier 2 is unnecessary — measure before
writing it.

### A3 — adaLN: **already optimised; the 33.9 ms attribution is stale and must be re-measured**

Three of my assumptions died reading this one function, so the honest state is
"measure before touching".

What the source actually says (`h3_fill_bcast`, the per-token modulation fill):

```
/* Expanding with a per-element loop over 944*5376 floats six times per block
 * cost ~98 ms of a 342 ms block; three segment copies do the same in ~2 ms.
 * Tag order inside params is [gate_msa, scale_msa, shift_msa,
 *                              gate_mlp, scale_mlp, shift_mlp] per tag. */
```

So:
- the broadcast is **already fixed** — 98 ms → ~2 ms via three segment memcpys
- `total_tokens` is **944**, not 784 (`NUM_PATCHES` plus text/audio rows)
- the modulation is a **per-modality row lookup** (video/text/audio tags), not a
  per-block projection over a big matrix

Therefore the "33.9 ms of adaLN per block" from an earlier profile cannot be the
fill any more, and it cannot be weight bytes (weights are 1.5 MB). Whatever it is,
**it has to be measured against current code before anything is rewritten**. Any
fusion work done now would risk re-optimising something that is already 2 ms.

**Action**: instrument the adaLN stage only (CPU-side code change, no GPU needed to
write), then run once the card is free.
**Expected**: unknown until measured. The previous 5.5% estimate is withdrawn.

### A4 — persistent process (34 s of init, paid per request)

A server pays init once, not per request. This is the difference between a
65-second request and a ~30-second one for the *first* call, and ~28 s for every
call after — before any kernel work.
**Falsify first**: time init vs inference separately in one run (cheap, host-only).
**Gate**: none needed; it is process lifetime, not numerics.

### A5 — sparse attention (Sol-Attn)

Training-free and calibration-free: query-dependent threshold τᵢ = μᵢ + βσᵢ,
routing folded into the online-softmax pass, rejected blocks approximated by a
Taylor expansion so quality degrades gracefully. **2.1× attention, 3.07× at 86%
sparsity** in later work (Sol³).
**Why now**: it needs an online-softmax attention kernel, which we need anyway for
A2. Build A2's kernel with the block loop structured so A5 can slot in.
**Gate**: this changes results by construction — it cannot be byte-identical. It
needs the perceptual gate (see §3) and the owner's eyes.

### A6 — one step instead of two

The largest algorithmic win available and the least in our control: pi-H3 reports
2-step at 13.3 s on an RTX 5090 where 20-step takes 131.8 s. If a 1-step variant
holds quality, that is a straight −50%. **Research only** — no code angle until a
1-step checkpoint exists for our prompt shape.

### A9 — GEMMs on CUDA, and the GeForce FP32-accumulate half-rate (NEW, from research)

**Our GEMMs are the compute floor and we have never questioned the engine under them.**
Measured: the qkv GEMM does 944×28672×5376 = **291 GFLOP in 18 ms = 16.2 TFLOPS**.
(An earlier note in this project said 136 GFLOP — that was MACs, not FLOPs. Correction.)

**The ceiling is not what it looks like.** Consumer GeForce Turing issues FP16 tensor-core
MMA with **FP32 accumulation at half the rate** of FP16 accumulation — this is a documented
SKU restriction, not a bug: the whitepaper rates the 2080 Ti at 53.8 TFLOPS FP32-accumulate
against 107.6 with FP16 accumulate, and independent measurement on stock cards puts GeForce
at 0.51–0.59 of its 16-bit rate while professional parts on the same silicon run 0.85–1.06.
Our coopmat config is f16/f16/**f32**/f32 — the half-rate path — so ~40 TFLOPS is the real
class ceiling and we are at ~40% of it.

**Two software levers, no firmware modification:**

1. **fp16-accumulate with per-K-tile FP32 promotion.** Accumulate a short K chunk
   (16–64 products) in FP16, add that partial into FP32 accumulators, repeat. This roughly
   doubles the math ceiling while keeping an FP32 total. Measured on an RTX 3080 (the same
   GeForce half-rate rule): 1.26× median over cuBLAS across shapes, up to 1.54–1.63× on
   small-M shapes, with a 1.8–1.9 ms kernel instead of 2.35–2.5 ms. Error budget is FP16
   rounding of each tile's partial sum (2⁻¹¹ relative per tile) on top of normal FP16
   operand rounding — which must be gated, not assumed.

2. **Run the big GEMMs in CUDA instead of our Vulkan shader.** The precedent is already in
   this repo: attention was moved to CUDA and the comment records it as **7.7× faster than
   our Vulkan shader at cos 1.0000000**. We export four buffers to CUDA today for exactly
   this. The same interop could carry qkv/out/fc1/fc2 through cuBLAS or a hand-written
   `mma.sync` kernel, and cuBLAS already uses the fastest mode it can on the installed card.

**What this is NOT:** the `turing-unlock` / `nv-uefi-unlocker` projects that lift the
restriction by writing speed-selector registers from a pre-driver kernel module or a UEFI
payload. Their reported gains are real (+12% to +94% depending on shape, 41.5 → 74.7 TFLOPS
on one card), but they require unsigned code before the driver binds, carry explicit
"may damage your hardware" warnings from their own authors, and **RTX 20-series support is
limited to the 2080 Ti — the tomshardware compatibility table lists 2080, 2080 Ti and
**2080 Super** as failing at boot or handoff.** We have a 2080 Super. This route is closed
for us on compatibility grounds alone, before the risk argument even starts.

**Falsify first**: measure the four GEMMs' actual TFLOPS from the existing per-stage timings
(qkv 18.0 ms is the anchor), then try `H3_ATTN_VK`-style A/B — a CUDA GEMM behind an env var
for one tensor, compared against the Vulkan path at cos 1.0 and in milliseconds.
**Gate**: cos ≥ 0.999 for fp16-accumulate; byte-identical is impossible for a different
kernel but a pure CUDA port of the same arithmetic should hit cos 1.0000000 like attention did.
**Expected**: 1.3–2× on the compute term, which is 206 ms/block — the largest remaining
term after the VAE.

### A10 — two angles checked and closed (no work needed)

- **CFG**: `grep -iE "cfg|guidance|uncond"` finds **nothing** in the engine. We are already
  CFG-free, which the distillation literature confirms is correct for few-step students
  ("our distilled models do not need CFG during inference, further improving the sampling
  efficiency"). So there is no wasted unconditional forward to remove. 2 steps = 2 forwards.
- **Stream-K / split-K**: these exist for tile-starved shapes. Ours is not starved —
  944/16 × 28672/64 = **26,432 workgroups** over 48 SMs, roughly 550 waves of work. Stream-K
  would add a reduction for no occupancy gain. Closed.

### A11a-priority — attention is the worst-utilised kernel in the engine (measured)

Run the arithmetic on the measured 52–57 ms attention call:

```
per block attention = (QK^T + PV) × heads
                    = 2 × (944×128×944 + 944×944×128) × 56
                    = 25.6 GFLOP
```

| measurement | throughput | vs f32 CUDA-core peak (~11 TFLOPS) | vs f16 tensor peak (~40 TFLOPS) |
|---|---|---|---|
| 57.27 ms (measured call) | **0.446 TFLOPS** | **4.1%** | **1.12%** |
| 14.4 ms (older note) | 1.774 TFLOPS | 16% | 4.4% |
| a modest 25% of f16 tensor peak | 10 TFLOPS | — | — |

If attention ran at even 10 TFLOPS it would take **2.56 ms instead of 57.3 ms** — a
**54.7 ms/block saving, 5.5 s over two steps**. That is larger than every GEMM optimisation
in this plan, and 683× the cost of the drains I spent the evening diagnosing (L57).

**Why it is slow, from the source.** `h3_attn_tiled_kernel` gives each warp one query row and
each lane a serial dot product over 128 dimensions, unrolled into only **four accumulators**:

```cuda
s0 = fmaf(qr[i+0], kr[i+0], s0);
s1 = fmaf(qr[i+1], kr[i+1], s1);
s2 = fmaf(qr[i+2], kr[i+2], s2);
s3 = fmaf(qr[i+3], kr[i+3], s3);
```

Four independent chains of dependent FMAs is roughly **1 FMA/cycle/thread**. The hardware
sanity check agrees: 256 threads × ~1.6 GHz ≈ 410 GFLOPS, and we measure 446. The kernel is
**instruction-issue bound, not bandwidth bound and not tensor-core bound** — it simply never
asks the tensor cores to do anything.

**Three fixes in ascending order of payoff:**
1. more accumulators per lane (ILP) — cheap, likely 2–4×
2. `half2` SIMD — 2× more per instruction on Turing's CUDA cores
3. **tensor cores** — the 10×+ route, and the reason A11a exists

So A11a (f16 attention) is not a bandwidth play as first written — it is the single biggest
compute lever in the project, worth up to ~5.5 s/run, and the f16 storage win (~3 ms) is a
rounding error beside it.

**Falsify first**: switch one of the three fixes on at a time and split the 57 ms into
qknorm+rope vs attention vs `cudaDeviceSynchronize` — the call spans all three and the
device-wide sync may be carrying a large share. Instrument before rewriting.

### A11 — f16 adaptation: where the pipeline is still f32

The user's direction is f16, and the code audit says we have only done half of it. We
converted the **weights** to f16 (`H3_VK_F16`) but the **activations and attention are still
f32 throughout**:

| buffer | dtype now | bytes/block | f16 would be |
|---|---|---|---|
| attention q, k, v (3 × 944×7168) | f32 | ~81 MB | ~40 MB |
| FFN gate / up / ff (3 × 944×28672) | f32 | 324 MB | 162 MB |
| adaLN param buffers (6 × 944×5376) | f32 | 101 MB | 50 MB |
| GEMM outputs (`buffer Cbuf { float c[] }`) | f32 | — | f16 |

Two things follow.

**1. Attention is not using tensor cores at all.** `cuda_h3_attn_device_tiled` casts
`(const float *)Q` and runs a float kernel. On Turing there are **no f32 tensor cores** —
f32 matmul runs on CUDA cores at ~14 TFLOPS, against 53.8 TFLOPS for f16 tensor ops. Moving
attention to f16 inputs with f32 accumulate is the standard FlashAttention precision
allocation, and the literature is unusually clear that it is *safe*: FlashAttention-3
validates that "FP16 FlashAttention yields the same numerical error as FlashAttention-2 and
is **better than the standard attention implementation** as intermediate results (softmax
rescaling) are kept in FP32." A separate study of FP16 accumulators for the P·V matmul
measured **identical** cosine similarity between FP32 and FP16 accumulation (99.98% both,
same rel-L1 and RMSE).

**2. f16 activations halve the DRAM traffic on the elementwise chain.** Converting the
three FFN buffers alone removes **162 MB/block** (~12 ms at 13 GB/s), the adaLN buffers
another ~51 MB (~4 ms). Total roughly **19 ms/block ≈ 1.0 s/run** — and it composes with
everything else because it is the same bytes-in-flight argument that priced staging.

**3. f16 accumulate is available in principle.** Khronos' cooperative-matrix deck states
NVIDIA supports `A=B=fp16, C=D={fp16 or fp32}` — both accumulate widths. On GeForce the
f32-accumulate form is the **half-rate** one (A9). Full-rate would mean K=5376 summed in
f16, which drifts; the published compromise is a short fp16-accumulate chunk with promotion
into f32 (1.26× median, 1.54–1.63× small-M). That trick needs register-level promotion,
which Vulkan's `coopmat` type system does not expose cleanly — it is a CUDA `mma.sync` move.
So: f16 **inputs** in Vulkan now; f16 **accumulate** only if we go to CUDA for GEMMs.

**Order of work**, cheapest first:
1. Attention to f16 + f32 accumulate (CUDA, one kernel signature change + conversion shaders)
2. FFN/adaLN buffers to f16 (Vulkan, buffer dtype + shader changes)
3. GEMMs to CUDA with f16-accumulate + promotion (A9) — the only route to full tensor rate

**Gate**: cos ≥ 0.999 for each step. Byte-identical is impossible for a dtype change; the
f16-weights precedent (`4d106bd7` → cos 0.999893, PSNR 39.44 dB) is the standard to match.

**Falsify first**: convert **only** the attention kernel to f16 and A/B it. It is one
signature, one conversion, and it answers whether our attention tolerates f16 at all before
any buffer plumbing changes.

### A7 — VRAM budget is now the binding constraint

Task Manager: **7.5 GB of 8 GB in use (4.9 physical + 2.7 shared)** during a run.
Any plan that adds VRAM residency must first *subtract* something. Note our
staging regions are deliberately host-visible (memtype 3/4, no `DEVICE_LOCAL`) —
that discipline must hold.

### A8 — the VAE decoder is a **separate binary** and had no timing at all

Found by looking for the decode call: there is none in the engine. `vae_decode_main.c`
is its own executable (`build_vae_decode.bat`), invoked as
`vae_decode.exe <safetensors> <input_latents> <output_patches>` — and its decoder
entry point is **`vae_decode_pytorch`**, i.e. it calls out to Python/torch, a different
pipeline from the native C11/Vulkan decoders (`wubumm_h3_vae.c`, `h3_vae_gpu_v3.c`).

So the 62.4 s figure that this whole plan is built on **excludes VAE decode
entirely**. An endpoint's real latency is `init + denoise + decode + encode`, and one
of those four terms has never been measured.

**Done without the GPU**: `VAE-TIMING: decode=<s> cpu=<s>` is now printed by
`vae_decode_main.c` (built successfully, `BUILD SUCCESS: build\vae_decode.exe`),
so the number exists on the next run.

**What the number should be, from published H3 measurements — and the 8 GB problem:**
- Diffusers reference implementation: **6.5–9 s** for video+audio decode
- SGLang on a 16 GB+ card: **~13 s** *with VAE layers resident* (`--layerwise-resident-layers video_vae=36`)
- SGLang on the same model **streamed**: **150 s** of decode
- SGLang, 1× RTX 4090 24 GB: taking the VAE out of the stream "cut decode **7.5×** and the
  request 76 s → 29 s, at the cost of 5.8 GB of peak"
- Sol-Engine's fast decoder: 14.99 s → **1.58 s**; TileShare: 1.4–2× over batched tiling

So the range is not 6–15 s for us. **We have 8 GB with 7.5 GB already in use**, which is
below the 16 GB threshold SGLang states for keeping the VAE resident. If our decode
streams, the published figure to expect is the **150 s** class, not the 13 s class — which
would make decode ~70% of total request latency and dwarf everything A1–A7 can win.

**That makes A8 the top of the list, not the cheap afterthought it was written as.**
`VAE-TIMING` answers it in one run.

**Mitigations, in order of leverage:**
1. Spatial tiling with feathered overlap (both SGLang and TileShare do this; TileShare is
   1.4–2× faster than batched tiling at 1.3–2.5 GB *less* peak)
2. VAE tiling's own eviction trap: intermediates that exceed VRAM spill to system RAM at
   ~100× slowdown, documented elsewhere as "40–80 minute decode hangs" on 8 GB cards
3. A tiny autoencoder replacement (TAE/TAEHV) — 20× faster decode in the literature, but
   needs a model that reconstructs H3 latents, which is a training problem, not a port

**Also worth knowing for the DiT itself**: SGLang reports resident DiT layers remove
**1.23 GiB/step each**, but only while the streamed set exceeds the pin budget — once the
read fits under the step's compute time, more residency buys nothing. With ~3.88 GB free
on this card we could pin perhaps 5 of 50 blocks (770 MB each), saving ~3.85 GB of
transfer per step ≈ 0.3 s/step. Real but small, and it competes with the VAE for the same
VRAM — so it loses to A8 on priority.

**Still open**: which decoder an endpoint should use — the torch call or the native
`h3_vae_gpu_v3` — and what each costs on this card.

---

## 3. The gate policy needs one amendment

Byte-identity is the correct gate for **scheduling** changes; it is the wrong gate
for **precision** changes — f16 scored cos 0.999893 / PSNR 39.44 dB and is
obviously correct, and INT8 will never be byte-identical to f16 by construction.

Proposed split, to be confirmed by the owner:
- **plumbing/scheduling** → byte-identical hash (unchanged)
- **precision** → cos ≥ 0.999 **and** PSNR ≥ 38 dB against the f32 reference
- **algorithmic** (sparse attention, 1-step) → perceptual review + owner eyeball

---

## 4. Execution order

1. **A8** measure VAE decode — one instrumented run, cheapest fact we lack
2. **A4** init vs inference split — host-only timers
3. **A2** time `cuda_h3_import_win32` and count sync points per block (needs the card)
4. **A3** count adaLN dispatches and confirm the 101 MB/block of modulation traffic
   — **static analysis, do it now, no GPU needed**
5. **A1** single-block INT8 cos probe, then decide
6. **A5** only after an online-softmax attention kernel exists

---

## 5. Corrections made while writing this (kept visible on purpose)

Three of my own first-pass claims were refuted by reading the source before any code
was written:

- **adaLN, round 1** — I claimed 330 MB of weights re-read per block. It is **1.5 MB**
  (`ADALN_GROUPS 18 × H × TE 8`).
- **adaLN, round 2** — I then blamed the per-token broadcast traffic. That was
  already fixed in-tree: a comment in `h3_fill_bcast` records **98 ms → ~2 ms** after
  replacing a per-element loop with three segment memcpys. Had I not read it, I would
  have spent a session "optimising" a solved problem.
- **Attention** — I proposed moving attention off CUDA to remove interop. CUDA
  attention is the **default precisely because it is 7.7× faster** than our Vulkan
  shader at cos 1.0000000. The fix must reduce interop cost, not remove the kernel.

The lesson is the same one that has held all night: read the constant, and read the
comment above the function, before doing the arithmetic or the design.

---

## 5. Sources

- Boundary-Protection W8A8 HiFloat8 for video DiT — arxiv 2606.00957
- Ideogram 4.0 INT8 W8A8 recipe (per-channel + per-token + SmoothQuant α=0.5,
  8% fragile layers protected) — arxiv 2606.12280
- ViDiT-Q — arxiv 2406.02540 · Q-ARVD — arxiv 2605.21072 · DMQ — ICCV 2025
- Vulkbench INT8 DP4A on 2080 Ti, 58.74 vs 15.76 TOPS — github.com/EdgeBites/Vulkbench
- Khronos Cooperative Matrix deck: NVIDIA INT8 coopmat, RTX 2070 = 66.0 INT8 TOPS
- SGLang diffusion fused kernels + AdaLN timings — docs.sglang.io
- FlashInfer PR #5491 — MiniMax-H3 fused RMSNorm + AdaLN + FC1 + SwiGLU
- Sol-H3 (AdaLN batched, 11.8 → 0.8 ms) — ar5iv 2609.35110
- Sol-Attn — arxiv 2607.24027 · Sol-Engine H3 3.95× — nvlabs.github.io/Sana
- pi-H3 2-step 13.3 s vs 20-step 131.8 s — erogol.substack.com
