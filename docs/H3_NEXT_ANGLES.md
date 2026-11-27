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

### A1 — INT8 W8A8 on cooperative matrices (largest single lever)

**Why it wins three ways at once.** It halves weight bytes, so it halves the
staging memcpy (75 → 37 ms), halves the link (66 → 33 ms) *and* roughly doubles
compute. Nothing else on the list attacks all three.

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

### A2 — the attention interop, but in the opposite direction to the obvious one

Attention's kernel is 14.4 ms; the surrounding non-kernel time is ~53 ms per block.

**Correction from reading the source:** CUDA attention is the *default* path
(`use_cuda_attn ? ... : (getenv("H3_ATTN_VK") ? 0 : 2)`), and the comment on it says
tiled CUDA attention **matches the Vulkan shader at cos 1.0000000 and is 7.7×
faster**. So "just do attention in Vulkan" is wrong — it would be a large
regression. The Vulkan path exists behind `H3_ATTN_VK=1` and lost by 7.7×.

**Real angle**: keep CUDA attention, attack the interop around it. The import runs
per block (`cuda_h3_import_win32` inside a buffer loop at the attention site); if
buffers are stable across all 50 blocks and both steps, import once and reuse.
**Falsify first**: count sync points and import calls per block; time
`cuda_h3_import_win32` separately. The 53 ms is still tagged ❓ until measured with
GPU timestamps.
**Gate**: byte-identical, since the CUDA kernel itself does not change.
**Expected**: up to ~53 ms/block = 2.65 s/step = 5.3 s/run if the overhead is
import, not sync. If it turns out to be synchronisation, the answer is different
(pipeline the attention across blocks).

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
**Still open**: which decoder an endpoint should use — the torch call or the native
one — and what each costs. Measure both.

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
