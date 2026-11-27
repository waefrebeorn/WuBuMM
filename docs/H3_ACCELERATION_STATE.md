# H3 Acceleration — verified state, refutations, and ordered plan

Last updated: 2026-11-27 (session with ledger entries L63–L95).
Purpose: everything measured this session in one place, **including what was disproved**, so it
can be rechecked without re-deriving it. Every number below came from a command in this document.
If a number has no command, treat it as unverified.

---

## 1. The one-sentence summary

A 2-step MiniMax-H3 run was **62.4 s**; the engine's own block timing only ever explained
**29.8 s** of it. The missing ~32 s was measured this session — it is **one CPU transformer**
(the prompt/token refiner), 88–90% of setup. Fixing that plus caching took setup from **24.0 s to
2.7 s** (cache hit) or **8.5 s** (fresh prompt), so a run is projected at **~42–45 s**.

---

## 2. Verified wins (with numbers and how to reproduce)

### 2.1 The CPU token refiner was the hidden 32 s

`H3_SETUP_ONLY=1` stops after setup and prints the phase table. It is **CPU/disk-bound**, so it
costs ~2 s of device time instead of 62 — that is what made this measurable during a stream
(encoder 43%→36%, VRAM flat at 2.9 GB).

```bash
H3_TIMING=1 H3_SETUP_ONLY=1 ./build/h3vk2_pi_tiled.exe \
  "C:/AI_NVMe/models/h3/minimax_h3_pi2step_f16.safetensors" 2 build/out.bin
```

| phase | time | share |
|---|---|---|
| weights mapped (st_open) | 0.00 s | 0.0% |
| vulkan device ready | 0.47 s | 2.0% |
| **text conditioning done** | **20.69–22.61 s** | **88.5–89.2%** |
| rest of setup (weights, adaln, buffers, uploads) | 2.04 s | 8.8% |

### 2.2 `linear_t` was DRAM-bound; blocking beats SIMD

The plain loop re-streams the whole weight matrix **once per token** — for ffn-up
(N=14336, K=5376, M=76) that is **23 GB per call** at ~13 GB/s.

```bash
build_bench_linear.bat && ./build/bench_linear_t.exe     # CPU only, 12 threads
```

| variant | speedup vs naive |
|---|---|
| AVX2 8-wide only | **1.23–1.66×** |
| MB=4 (block tokens) | 3.63–6.11× |
| **MB=8** | **5.23–9.46×** |
| MB=16 | 3.75–8.49× (unpredictable; worst case worse than MB=8) |

In the engine (`H3_TEXT_PROFILE=1`), the matmul itself improved **6.48×** (20.292 → 3.128 s).
`H3_TEXT_FAST=1`, **still opt-in** — gate in §4.

### 2.3 Refiner cache

`H3_TEXT_CACHE=1` wraps the refiner. Miss computes+stores; hit loads and skips.

| | text conditioning | setup total |
|---|---|---|
| miss | 21.28 s | 24.04 s |
| **hit** | **0.01 s** | **2.71 s** |

`sha256` of `build/c_text_refined.bin` identical between miss and hit. Key = magic+version+tokens+
hidden+source size+mtime+**FNV-1a content hash**. The hash exists because mtime has 1-second
granularity: same-second, same-size prompt rewrites would otherwise be a **stale hit** (wrong
prompt, no numerical symptom). Any mismatch falls through to the real refiner, so a bad cache can
only cost time.

### 2.4 TAE decode (CPU and Vulkan)

CPU `conv_apply` rewritten (pad once, accumulate over contiguous x): 73.4 → **35.9 s** at 512².
Vulkan ladder for 64→64 3×3 @128²: plain 318 GFLOPS → tiled4 594 → tiled8 852 → **tiled8w 973**.
Whole-chain GPU vs CPU oracle: **cosine 1.000000000**; on a real 448×256 frame byte-domain
**0.999999997**, max 1 LSB, 29/344064 bytes differ.

---

## 3. Refutations — do not re-attempt without new evidence

Each of these was a plausible, textbook-correct optimisation that **lost** on measurement.

1. **Output-channel blocking on the CPU TAE conv.** 35.9 → 42.9 s with in-loop guards, 40.4 s
   branch-free. Bound by destination read-modify-write, not input reads. Comment in the source
   says do not re-add. (L73)
2. **x-coarsening / dispatch fusion on the GPU conv chain.** Predicted then measured as a
   regression; the chain is dispatch-bound at small latents. (L82 retraction)
3. **`tiled8w` as the universal kernel.** Wins per-kernel (973 GFLOPS) but loses end-to-end at
   8²/16² latents — gated to `h>=32 && w>=32`.
4. **AVX2 alone on the refiner matmul.** 1.23–1.66× — the loop is DRAM-bound. (L91)
5. **SIMD bf16→f32 widening as a speedup.** 2.389 → 2.037 s, inside noise. The cost is memory
   traffic and page faults (850 MB mmap read + 1.7 GB fresh malloc), not the shift. Kept only
   because it is exhaustively proven, **not** as a win. (L95)
6. **Cost model built without reading the dispatch map.** I claimed "DiT ≈ 500 ms/block × 100 ≈
   50 s of GEMM". Only the FFN is on coopmat; qkv/out_proj still use shader 33; the measured block
   is ~298 ms. (L89)

**Meta-lesson:** four of these six were caught by asking *what is the binding constraint*
(bytes/call, barriers, fence count) instead of *what is the textbook optimisation*.

---


### 3.9 The attention stage has ~36 ms/block that is not the attention kernel

Recovered from logs already on disk — no GPU work needed:

| evidence | value |
|---|---|
| `STAGE ... attn=` | 66.4–69.9 ms/block |
| `CUDA_INTEROP: attn call` (mode=2) | 30.3–33.2 ms |
| `ATTN-SYNC: drain1 / drain2` | **0.04 ms / 0.04 ms** |
| `ATTN-SYNC: cuda_span` | 50.4–61.2 ms |

Drains are free, so the gap is not synchronisation. `cuda_h3_attn_device_tiled` ends in
`cudaDeviceSynchronize()`, so its ~31 ms already includes pending qknorm work; the ~61 ms span
leaves **~30 ms of host time inside `cuda_h3_qknorm_rope`**. That function re-uploads the **entire
330 KB rope table on every block** (synchronous pageable H2D), while the `_fast` variant already
guards the same upload. 100 blocks × 330 KB per run.

**Root cause found, and it was NOT the upload.** Per-kernel CUDA events (`H3_KERNEL_TIMING=1`)
settled it in one 10 s run:

| kernel | device time |
|---|---|
| `qknorm_rope(default)` | **31.2–34.1 ms** |
| `attn_tiled` | 20.8–22.2 ms |
| `qknorm_rope(fast)` | **0.92–1.11 ms** |

So the ~30 ms is the **qknorm kernel**, not the 330 KB copy (my first hypothesis — refuted; the
content-hash guard I added is neutral and kept only because it is provably safe). The in-tree
`_fast` kernel is **34× faster and bit-identical**: q and k after qknorm+rope differ in
**0 of 6,164,480** elements each, max|diff| 0.000e+00.

**Now default on** (`H3_QKNORM_FAST=0` restores the old kernel, verified 34.1 ms).
Saving **~3.0 s per run** (30 ms × 100 block-evals).

Also fixed: the engine tested `H3_QKNORM_FAST` with `getenv() != NULL`, so `=0` silently *enabled*
it — the same presence-vs-value defect that had made every qknorm A/B compare fast with itself.

Two instrumentation traps this exposed:
- `attn call X ms` is **host-side submit time** around a synchronising call, so it silently
  includes whatever was queued before it. It is not a kernel time.
- `grep -iE "A2 "` matches hex dumps; the `ATTN-SYNC` lines sat unread because of a loose pattern.
  Grep for the exact marker.


### 3.10 Vulkan device timing exists now, and the patch projection is 400x off

`H3_VK_TIME=1` wraps every `wubumm_vk_dispatch` in a `VkQueryPool` timestamp pair. This is the
first device-side attribution available for these shaders — `ncu` reports "No kernels were
profiled" for Vulkan compute, so every earlier claim was inferred from CPU fences (the exact trap
that made a 31 ms host wait look like a 31 ms kernel).

2 blocks / 1 step, 54 timed dispatches:

| shader | dispatches | total ms | mean ms | max ms |
|---|---|---|---|---|
| 33 (tiled GEMM) | 9 | 201.77 | 22.42 | 27.30 |
| 55 (coopmat FFN) | 6 | 142.46 | 23.74 | 25.72 |
| **20 (patch proj)** | **1** | **39.55** | 39.55 | 39.55 |
| 43 | 4 | 35.27 | 8.82 | 9.88 |
| 49 | 8 | 6.15 | 0.77 | 1.68 |
| 8 / 9 (elementwise) | 8 each | 0.99 / 1.00 | 0.124 | 0.125 |

**428.65 ms of device time inside a 3820 ms diffusion loop = 11%.** The other 89% is host-side
upload/fence/record. (Caveat: 2 blocks does not overlap weight streaming the way a 50-block run
does, so 11% is not the full-run ratio.)

**Anomaly worth acting on:** patch projection is M=784, N=5376, K=96 → 0.81 GFLOP in **39.55 ms =
20 GFLOPS**, while the engine's own coopmat path measures 7.72 TFLOPS. That single dispatch should
be ~0.10 ms — it is ~400× off, and it was invisible to every previous measurement.


### 3.11 (CORRECTED) Per-block device budget — GEMM is 97.8% of the block

**The earlier version of this table was wrong**: `ts0` was written at the top of the command buffer,
before the memory barrier, so a dispatch absorbed whatever the queue had not finished. That inflated
the 2-block device total from **355.83 ms to 428.65 ms** and invented an rmsnorm cost of 8.82 ms when
its true cost is **0.13 ms**. `ts0` now sits immediately before `vkCmdDispatch`.

| component | ms/block | share |
|---|---|---|
| **qkv (shader 33, ×3)** | **78.0** | **44.0%** |
| FFN up/gate (shader 57, ×2) | 49.6 | 28.0% |
| out_proj (shader 33) | 23.1 | 13.1% |
| FFN down (shader 57) | 22.6 | 12.8% |
| FFN elementwise (×4) | 2.4 | 1.4% |
| everything else | 1.5 | 0.8% |
| **total** | **177.2** | |

**GEMM is 97.8% of the block.** There is no hidden elementwise or norm cost to find — the
"target 2: rmsnorm" entry below is **withdrawn** as an artifact, and `rmsnorm_wide` measures
0.10 ms against the generic 0.13 ms, i.e. nothing. The one real target is GEMM, and inside it
**qkv at 78 ms/block (7.8 s/run)** at 2.96 TFLOPS against coopmat's 5.6.

### 3.11b (WITHDRAWN) The original, artifact-contaminated ranking

From `H3_VK_TIME=1` on a 2-block/1-step run, per DiT block:

| shader | what | dispatches | ms/block | rate |
|---|---|---|---|---|
| 33 | tiled GEMM (qkv ×3, out_proj ×1) | 4 | **90** | 2.96 TFLOPS |
| 55 | coopmat FFN | 3 | **71** | 5.6 TFLOPS |
| 43 | rmsnorm_generic | 2 | 17.6 | 8.82 ms/call |
| 49 | elementwise | 4 | 3.1 | 0.77 ms |
| 8/9 | elementwise | 2 | 0.5 | 0.124 ms |

**Target 1 — qkv/out_proj at 2.96 TFLOPS vs 5.6 TFLOPS coopmat** (1.9× on 90 ms/block ≈ 4.3 s/run).
Not a free swap: `wubumm_vk_gemm_coopmat_v6` is **f16-only** (f16 A, B and out), so converting qkv is
a precision change needing the cosine gate — and this path has previously produced two sessions of
zeros. Gate it, do not assume it.

**Target 2 — rmsnorm_generic at 8.82 ms/call**, 860 rows × 5376, twice per block. Both existing
alternatives are *worse*: `h3_rmsnorm3` loops all of `hidden` in every thread (256× redundant), and
`rmsnorm_v2` hardcodes shared memory for ≤4096 elements — which is why the generic shader exists.
Its per-element rate (~98M elem/s) matches the tiny 75k-element shaders, so the block is
**latency/occupancy-bound**, not bandwidth-bound: only 860 workgroups ≈ 2 waves on 48 SMs with a
21-deep dependent accumulation chain per thread.


### 3.12 Split-f16 (two registers per number): verified precision, and why it waits

`tools/split_f16_check.py` (CPU, K=5376 — the engine's real inner dimension):

| scheme | input rel err | GEMM max rel err |
|---|---|---|
| plain f16 | 3.4e-4 | 2.4e-4 |
| **hi + lo/2^11, 3-term** | **8.2e-8** | **4.0e-7** |
| 4-term (adds lo·lo) | — | 4.0e-7 (no gain) |

So two f16 registers recover ~f32 accuracy (f32 eps ≈ 1.2e-7) — **~600× better than plain f16**, and
cos ≥ 0.999 in every regime tested. Prior art: SGEMM-cube (arXiv 2507.23387) reports ~22 mantissa
bits for this same decomposition; the Ozaki-scheme tensor-core GEMM work covers the analysis. Both
note tensor cores accumulate with **round-toward-zero**, an error source a CPU emulation does not
model.

**The catch is cost, and it is decisive:**

```
3 f16 GEMMs vs 1 f32 GEMM  ->  break-even at f16 >= 8.88 TFLOPS
today:   f32 2.96 | f16 5.6   = 1.9x   ->  3-term split is 1.6x SLOWER
rated:   f16 34-41 TFLOPS     ->  effective 11.3-13.7 = 3.8-4.6x faster WITH f32 accuracy
```

So the split is **not** a drop-in win: at today's measured coopmat throughput it loses to the plain
f32 path. It is the payoff at the end of getting the f16 kernel from 5.6 toward its rating. Order
matters: fix throughput first, then the split converts accuracy from a liability into a free bonus.

Endianness only enters if the hi/lo pair is packed into one `uint32`; this design keeps them in
separate f16 buffers so the packing hazard never arises.


### 3.13 Why the coopmat f16 GEMM sits at 5.6 TFLOPS: 336 staging instructions per MMA

Counted from `shaders/gemm_coopmat_v6.comp`, per K-chunk of 32 and per workgroup of 128 threads:

| stage | per thread | per workgroup |
|---|---|---|
| global `uvec4` loads | 4 | 512 |
| `unpackHalf2x16` | 16 | 2,048 |
| `float16_t()` conversions | 32 | 4,096 |
| 2-byte shared stores | 32 | 4,096 |
| **staging total** | | **10,752** |
| cooperative-matrix MMAs | | **32** |

**336 staging instructions per MMA**, plus 336 barriers over K=5376. Over 99% of the instruction
stream is converting f16→f32 and back and doing 2-byte shared stores — the instruction-bound
behaviour the shader's own v4 comment recorded at ~100 GB/s effective against 496 GB/s peak.

**Why the conversion exists at all:** glslang 16.4 has no `float16BitsToFloat16`, so each half must
round-trip through f32 via `unpackHalf2x16` before it can be stored.

**REFUTED BY MEASUREMENT (L105).** I built exactly that as `gemm_coopmat_v7` and it is **33%
slower**: v6 24.4 ms / 5.66 TFLOPS vs v7 32.5 ms / 4.25 TFLOPS on the fc1 shape — though
**bit-identical** (0 of 75264 elements differ). Instruction count was not the binding constraint.
The staging was doing two things the analysis ignored: coalescing global reads into 128-bit loads
once per workgroup, and giving the two warps that share each tile cross-warp reuse. Without it every
warp cooperative-loads from DRAM itself, doubling A/B traffic and exposing full latency. `v7` stays
in the tree as an exact-but-slower control, opt-in via `H3_CMAT_V7=1`, default off.

**The original (now refuted) reasoning, kept for the record:** delete shared staging and let `coopMatLoad` read straight from the storage
buffers. Their offsets are already 16-byte aligned (`row*K` halves, K=5376 → 10,752 B per row;
`k0` a multiple of 32 halves = 64 B), so nothing blocks it. That removes the unpack, the conversion,
the 2-byte stores **and** the barriers in one move. Predicted 5.6 → 20–30 TFLOPS if staging is
essentially the whole cost, as 336:1 implies. **Unverified — no v7 shader written yet.**

This is the gate the split-f16 scheme (3.12) is waiting behind: past 8.88 TFLOPS, the 3-term split
beats f32 *and* carries f32 accuracy. One kernel rewrite lights up both.


### 3.14 Next task, fully specified: qkv on the coopmat path (~4.0 s/run)

**Why it is the target:** qkv is 78.0 ms/block = 44% of the block and 7.8 s of a run, running at
2.96 TFLOPS on the f32 tiled shader. The same cooperative-matrix kernel (v6) already measures
5.57 TFLOPS at the FFN-up shape and 6.11 TFLOPS at FFN-down — both bracketing qkv's N=7168.

**Projection:** 34.5 GMAC per qkv GEMM → 12.3–12.8 ms vs 25.99 ms today. Three GEMMs: 37–38 ms vs
78 ms ⇒ **save ~40 ms/block ≈ 4.0 s per run.** Precision: f16 *inputs* only (the coopmat
accumulator and the C buffer are f32), measured at 2.4e-4 relative / cos 0.99999988 in
`tools/split_f16_check.py`; two-f16 registers (3.12) would take that to 4.0e-7 once throughput
allows, but 5.6 TFLOPS is still below the 8.88 break-even.

**Steps:**
1. `pad_rows = ceil(total_tokens/64)*64` (860 → 896) must be computed before the qkv buffers are
   created; today it is computed 200 lines later.
2. Size `gpu_q/k/v` at `pad_rows * IH * sizeof(float)`.
3. Allocate f16 device views of the Q/K/V weight slices (raw `bw->qkv_f16` already exists for the
   widen path — no re-conversion needed).
4. Convert `gpu_x` → f16 (`x16` already exists, sized `pad_rows*H`) before the qkv stage.
5. Three `wubumm_vk_gemm_coopmat_v6` calls, M=pad_rows, N=IH, K=H, writing f32 into `gpu_q/k/v`.
6. Gate: latent cosine vs the shader-33 path ≥ 0.999 on a 1-block run, then the full-depth gate.

**Hazards, in order of how badly they bite:**
- **`qkv_bytes` is shared** by the CUDA-interop exports, `sla_precompute`, and several readback
  sizes. Enlarging it changes all of them at once; a padded allocation with an unpadded download is
  fine, but the reverse is a silent overrun. Change it in one place and re-check every use.
- **Coopmat stores full 16×16 tiles**, so it writes rows 860–895 unconditionally. Without step 2
  that is a 1.03 MB write past the end of each of `gpu_q/k/v`.
- The attention kernels are called with `total_tokens` and only touch 860 rows, so padding is inert
  downstream — but that must be verified, not assumed.
- This is the path that produced two sessions of zeros before; the gate is not optional.

**Not started.** Steps 1–2 change a size variable shared by the attention path, and every remaining
step needs GPU measurement to converge. This is the point where the work needs a quiet window rather
than another blind edit.

## 4. Open gates — what is NOT yet proven

| item | gate needed | cost |
|---|---|---|
| `H3_TEXT_FAST=1` (blocked8) / `H3_TEXT_BF16=1` | full 100-block latent, cos ≥ 0.999 vs `=0` | ~20 s GPU ×2 |
| refiner cache | **passed** (byte-identical) | — |
| bf16-fused matmul | **passed** (bit-identical to blocked8) | — |
| im2col implicit GEMM conv | algebra proven on CPU (`tools/im2col_check.py`), no shader | build + verify |

Current evidence for blocked8: conditioning cosine **0.999999940**; 4-of-100-block end-to-end
cosine **1.000000000000** (rel 3.99e-05). Strong, but **not** the full-depth gate — so it stays
opt-in and must be described that way.

```bash
./tools/gate_text_fast.sh            # gates H3_TEXT_BF16 vs naive
./tools/gate_text_fast.sh --fast     # gates H3_TEXT_FAST (f32 copy) vs naive
```

One command, 1 step × all 50 blocks (full model depth, one Euler step) per arm, prints cosine and
PASS/FAIL against 0.999. **It refuses to run when the GPU encoder is busy** (exit 2) because it
needs ~20 s of full GPU per arm — override only with `H3_GATE_FORCE=1`. The guard and the
comparison logic are both verified: the guard returns exit 2 at 45% encoder, and the cosine code
reproduces 1.000000000000 on the existing 4-block pair.

---

## 5. Ordered next steps

1. **Run the full-depth gate above** (~40 s GPU total). If cos ≥ 0.999, make `H3_TEXT_FAST`
   default and delete one env var from the workflow.
2. ~~Fuse bf16 into the matmul~~ **DONE and verified bit-identical** (`H3_TEXT_BF16=1`): refiner
   5.47 → **2.26 s**; against naive 22.4 → 2.26 s (**9.9×**). sha256 of the refined conditioning
   identical to the f32-copy path, 0/408576 elements differ. The 1.7 GB copy is gone, which is
   what the SIMD-conversion attempt (§3 refutation 5) was actually chasing.
3. **Then** the 29.8 s of block compute: ffn 12.3 s, attention 7.2 s, adaLN 6.5 s. Attention still
   has ~40 ms/block of interop + qknorm that is not isolated — that needs a timing probe, not a
   kernel.
4. **im2col only if decode latency matters** — it does not move generation time.

---

## 6. Reproduction index

```bash
./tools/run_tests.sh            # 4 CPU suites, exit 0
./tools/run_tests.sh --gpu      # + conv, TAE ops, whole-chain oracle
build_bench_linear.bat && ./build/bench_linear_t.exe
H3_TIMING=1 H3_SETUP_ONLY=1 H3_TEXT_PROFILE=1 H3_TEXT_FAST=1 <engine> <model> 2 <out>
```

Ledger: read `docs/LEDGER.md` directly (`tools/record_ledger.py` only appends — it has no
`--list`; the format is `**Lnn** | value | command | date | commit | note`). Entries **L63–L95**
cover this session; the last verified id is **L95**.
