# WuBuMM H3 — measured performance ledger (TU104 / RTX 2080 SUPER, sm_75, 8 GiB)

Every number below came from a run on this machine. Anything that failed is kept, with the measurement
that killed it, so it does not get re-attempted.

## Geometry
LATENT_T=107 / H=16 / W=28 → 11,984 patches, `pad_rows = 12032 = 47×256`, H=5376, IH=7168, FD=14336,
HEADS=56, HDIM=128. Attention work per block: T=11,984, H=56, D=128 → 2.06e12 MACs ≈ **4.1 TFLOP**.

## Block time, fp32 reference → now

| stage | ms/block | note |
|---|---|---|
| fp32 baseline | 21,727.6 | the origin |
| v10 (128×128 coopmat) | ~1,023–1,036 | session start |
| v11 (256×128, 32 warps) | ~917–946 | +9%, bit-identical |
| **v13 (256×128, shared stride 32→40)** | **773.98–791.83** | **+16.4%, bit-identical — DEFAULT** |
| full 2-step run, mean | 884.0 | 100 block-computes, min 762.3 (block 0 pays context creation) |
| `H3_ATTN_FAST=1` | 596.23 | −23.8%, correct but NOT byte-identical |

**Default is 28× the fp32 baseline.** All defaults keep `cos 1.000000000 / maxabs 0.000e+00` against `a26`.

## Where a 782 ms block actually goes (VKPROF + CUDA_INTEROP)

| component | ms | share | runs on |
|---|---|---|---|
| CUDA flash attention (mode 3) | 392.5 | 50% | CUDA — invisible to VKPROF |
| gemm_coopmat_v13 (7 calls @50.6) | 353.9 | 45% | Vulkan |
| convrot_i8_f16 (7 calls) | 29.4 | 4% | Vulkan |
| readback_shader (2 calls @10.33) | 20.7 | 3% | Vulkan |
| gemm_tiled (shader 33) | 7.6 | 1% | Vulkan |
| elementwise / swiglu / rmsnorm / add_rows | ~22 | 3% | Vulkan |
| weight upload | ~30 | — | PCIe, wire speed |

The tell that attention was CUDA: VKPROF reports `TOTAL gpu 437 ms` against a 782 ms block. The ~345 ms it
cannot see is the CUDA kernel. `H3_CUDA_INTEROP=1` prints `attn call 392.46 ms (mode=3)`.

## Attention: the tile sweep (standalone bench, PARITY line first, TIMING second)

`bash build_flash_attn2.sh` → `./build/bench_attn_flash.exe 11984 56 128 3`

| BM | BN | shared | blocks/SM | ms | GFLOP/s | verdict |
|---|---|---|---|---|---|---|
| 64 | 64 | 51,456 B | 1 | 370.3 | 11,120 | exact, current default |
| 64 | **16** | 25,344 B | **2** | **201.2** | **20,470** | **1.84× — correct, not exact** |
| 32 | 32 | 25,728 B | 2 | 552.2 | — | correct, 49% slower |
| 128 | 64 | 68,096 B | — | fails | — | launch fails, PARITY cos 0 |

Lesson that cost two attempts: the occupancy lever is **resident bytes**, not rows of Q. Shrinking the K/V
block keeps the 64-row tile and the warp count, and doubles occupancy.

## VRAM / low-VRAM mode (`H3_GEMM_I8RAW=1`)

- frees **588 MiB** per slot, resident allocations that fail: **5 → 3**, dequant 30.3 → 18.3 ms/block
- costs about +2 s/block; this is a **memory** feature, not a speed feature
- 49 blocks × 367.8 MB = 18 GB of int8 weights cannot be resident in 8 GiB — the ring must stream
- level 2 (also dropping fc2) segfaults rc=139 at 588.0 MB slots; root cause still unknown, disabled in source

## Hardware ceilings, measured not assumed

- shared memory: **48 KB usable per compute workgroup** (64 KB total) — v14's 54.0 KB request returned
  `VK_ERROR_DEVICE_LOST` (submit rc −4)
- stride ≤ 64 halves at 384 staged rows, and 64 halves = 32 dwords = gcd 32 = 32-way bank conflicts → on
  this card you can have a conflict-free stride **or** a halved barrier count, never both
- **no `cp.async` on Turing** (sm_80+ only); the substitute is register-prefetch double buffering, which
  keeps summation order and therefore keeps bit-identity
- PCIe 3.0 ×16 practical ≈ 12–13 GB/s; measured 367.8 MB ÷ 29.7 ms = **12.4 GB/s** → upload is at wire
  speed and the DMA line of inquiry is closed

## Falsified, with their numbers

| idea | result |
|---|---|
| K chunk 64 (v14) | 54.0 KB shared > 48 KB ceiling → DEVICE_LOST |
| 256×256 tile (v12) | 4,469 ms, 4.8× slower — 8 accumulators = 64 C registers, spill |
| BM=128 attention | 68,096 B shared → launch fails |
| BM=32/BN=32 attention | 552.2 ms, 49% slower |
| async double-buffered staging | upload 0.0 ms but block +79 ms — defers, does not overlap |
| fused i8 dequant into GEMM | bit-identical but 3× slower (93 re-reads) → low-VRAM only |
| `f16vec4` staging | slower; and the GPU implements 4-wide vectors as three scalar ops |
| single-copy readback | slower (memory overdraw), 10.33 ms/call stands |

## The int8 lever, mapped (where the code already is)

Hardware ceiling: **INT8 tensor = 178.4 TOPS** vs FP16-with-FP32-accumulate 44.6 — a **4x** headroom, and
the GEMM is 45% of a block at 41% of the FP16 ceiling. The kernels are already in the tree:

| what | where |
|---|---|
| `wubumm_vk_gemm_cmat_i8raw()` fused dequant, 128x128 | `src/wubumm_vk2.c:2173` (dispatch `N/128 x M/128`, 6 buffers) |
| `wubumm_vk_gemm_cmat_i8()` **native int8, i32 accumulate, 16 warps** | `src/wubumm_vk2.c:2349` — **never dispatched** |
| `wubumm_vk_gemm_cmat_i8cm_probe()` 16x16 correctness probe | `src/wubumm_vk2.c:2339` |
| registration | `src/wubumm_vk2.c:3827` |
| shader includes | `src/wubumm_vk2.c:93, 116, 117` |

`i8raw` is already characterised: bit-identical but **3x slower** (93 re-reads, dequant per call) — that is
why it is a low-VRAM feature and can never be a speed feature.

`i8cm` is the real lever and it takes `a_i8`: **quantised activations**. The engine produces f16 activations,
so the work is not "turn it on" — it is quantise activations, run the int8 MMA, and measure the drift, then
ship it as a precision mode beside `H3_ATTN_FAST` if the numbers hold.


## Env-switch audit (2026-12-03) — the default path was healthy, the alternates were not

Rule adopted: **a path that is both slower and less correct is refused out loud; a path that is merely
slower but correct stays available and labelled.**

| switch | measured | verdict |
|---|---|---|
| `H3_QKV_CMAT=0` | 8,774 ms (11.1x slower) AND cos -0.079 | refused (f44b2a2) |
| `H3_CONVROT_GPU` | cos -0.0053 at the same 786 ms; also presence-tested, so =0 turned it ON | refused (e2ff927) |
| `H3_ATTN_VK=1` | 38.7 s/block (49x) AND cos 0.9857 | refused (8664c68) |
| `H3_CUDA_ATTN=2` | 2,401.95 ms, attn 2,010.52 ms (5.1x), maxabs 0.918 but correct | kept, documented |
| `H3_GEMM_I8RAW=1` | 2,957.62 ms (3.75x slower), cos 1.000000000, maxabs 0 | kept: VRAM relief only |
| `H3_GEMM_F16=0` | 777.16 ms, cos 1.000000000, maxabs 0 | clean |

Two defects of the same shape: **presence-tested env vars**, where setting `=0` to disable a path enabled
it. `H3_ATTN_FAST` had the same bug on the fast attention path (it made both A/B arms run the same kernel
and report identical cos). Parse the VALUE, never the pointer.

## Reproduce

```
bash build_tiled.sh 107 16 28 _aNN          # builds (nvcc objects + cl engine)
H3_NO_DEBUG=1 H3_NBLOCKS=1 H3_TIMING=1 H3_CUDA_INTEROP=1 ./build/h3vk2_pi_tiled_aNN.exe \
    C:/HOT/models/h3/minimax_h3_pi2step_i8.safetensors 1 C:/HOT/cache/out.bin
```
Compare against `C:/HOT/cache/a26.bin` with cos + maxabs; **cos must be 1.000000000 and maxabs 0.000e+00**
for anything on `main`.

## int8 cooperative matrices: FALSIFIED on TU104 (2026-12-03)

The int8 speed path is dead on this card, and three independent controls say why.

**What was claimed, then measured.** A first version of `H3_GEMM_BENCH` reported the int8 coopmat GEMM at
2048x2048x1024 running in 0.06 ms = **143 TFLOP/s** (80% of the INT8 ceiling) against f16 v13 at
15.5 TFLOP/s. That number was fake. The kernel crashed the GPU, `vkWaitForFences` returned
`VK_ERROR_DEVICE_LOST` immediately, and the timer measured the failure. The f16 arm in the same run was
genuine, which is exactly what made the fake look credible. The bench now aborts on any non-zero launch or
wait result and prints `ABORT rc=... (no timing)` instead of a number.

**Falsification ladder** (all on the same binary, every launch result checked):

  shape/arm                                   result
  int8 SSBO read, 2048 workgroups              OK      0.126 ms, 16.7 GB/s
  int8 coopmat PROBE 16x16x512  (1 wg)         OK      0.134 ms
  int8 coopmat PROBE 16x128x32  (8 wg)         OK      0.127 ms
  int8 coopmat PROBE 128x128x512 (64 wg)       DEVICE LOST
  int8 coopmat PROBE 256x128x32  (128 wg)      DEVICE LOST
  int8 coopmat PROBE 512x512x32  (1024 wg)     DEVICE LOST
  int8 tiled GEMM 128x128x32 (1 wg)            OK      exact vs CPU int32 (0/16384)
  int8 tiled GEMM >1 wg or K>32                DEVICE LOST

`gemm_i8cm_probe.comp` is the minimal case: 32 threads, one 16x16 tile, no shared memory, no barrier. It
crashes the same way, so the fault is not the 16-subgroup staging in `gemm_coopmat_i8.comp`.
`i8ssbo_probe.comp` contains no cooperative matrix and no int8 arithmetic and survives 2048 workgroups, so
int8 **storage** is innocent too. What is left is the int8 cooperative-matrix path itself on this driver.

**Consequences.** int8 is not the lever for speed here, whatever the peak arithmetic says. The int8 work
stays for the reason it was originally asked for - memory - via the dequant-on-read path
(`H3_GEMM_I8RAW=1`), which is correct to cos 1.000000000 and costs 3.75x the time to save 588 MiB.
Anything that assumed "int8 = 4x the TOPS, therefore a 4x faster FFN" is now measured, not assumed.

**Kept, not deleted.** The per-row activation quantiser and the scale epilogue are correct and gated
(`I8QUANT`: worst dequantisation error 0.004094 on a [-1,1] row, half-step bound, 0/4096 violations;
`I8PIPE` composes quantise -> int8 GEMM -> scale against a CPU reference). They are the pieces a future
driver - or a future card - would need, and deleting them would mean rediscovering the same three traps.

## The reference was stale — every parity verdict is re-derived (2026-12-03)

`C:/HOT/cache/a26.bin` was the gate for weeks. It is wrong. Re-running the *original* producing
binary (`_b19`) with its original arguments scores **cos 0.227981612 / maxabs 8.180e+02**
against a26, and so does every later build. A reference the producer cannot reproduce is not a
reference.

Measured matrix over the f32 latents (pairwise cosine, 4,601,864 B each):

    def19  def42  lv1_ctl  ->  1.000000000 (maxabs 0.000e+00, bit-identical)
    fast   (H3_ATTN_FAST=1) ->  1.000000000 vs default, maxabs 3.036e-02
    lv2d   (hive level 2)   ->  0.615875542 vs default, maxabs 1.626e+01
    *  vs a26                 ->  0.227981612 for ALL of the above

Two earlier verdicts died with a26:

- `H3_ATTN_FAST` is **not broken**. 591.73 ms/block against 775.99/777.53 for the exact build
  (23-24% faster), cos 1.000000000, maxabs 3.0e-02 — the online-softmax partial sums
  re-associating, exactly as the original comment said. The "cos 0.228, falsified" note was an
  artefact of the stale gate.
- Level 2 is **still wrong**, but by 0.6159, not 0.102 (that 0.102 was lv2 *against the stale
  reference*, a number with no meaning).

New gate file: `C:/HOT/cache/ref_default.bin` (== def42 == def19). Rule going forward: before
reporting any parity, require the producing binary to reproduce its own reference at cos
1.000000000 / maxabs 0.

## Hive levels, measured (2026-12-03)

    default / f16      2 x 735.0 MB = 1470.0 MB   bit-identical to reference
    level 1            2 x 441.0 MB =  882.0 MB   bit-identical (drops the fc1 f16 expansion)
    level 2            2 x 294.0 MB =  588.0 MB   runs, WRONG (cos 0.6159) - under bisect

Level 2 reads fc2 straight from int8 through `wubumm_vk_gemm_cmat_i8raw`, a call that never
existed before because level 1 always used the f16 `coopmat_v6` path. Enabling it by value
(`atoi(H3_GEMM_I8RAW) >= 2`) exposed four separate bugs, all fixed: a `printf` argument-order
segfault, an allocation guard that demoted the engine to FP32 because a *deliberately* absent
tensor looked like a failure, a guard that silently skipped the QKV/out_proj f16 widen (this one
alone produced cos 0.082 while every stage printed OK), and a branch selected on a tensor the
mode deletes. What remains is numerical, not structural.


## VRAM measured, not assumed (2026-12-03)

`nvidia-smi` polled every 0.3 s during a one-block run of the default path:

    idle floor      624 MiB / 8192 MiB
    peak on the run 7633 MiB / 8192 MiB      -> 559 MiB headroom

Engine-side census from the same build:

    HIVE slots  2 x 735.0 MB = 1470.0 MB (f16)      -> 735.0 MB if stored as i8
    FFN weights 441 MB f16 resident                 -> ~220 MB if stored as i8

So the low-VRAM prize is ~950 MB, and it is the whole prize: the card is at 93% occupancy on a one-block
run, which is why "just add another buffer" has never been an option in this engine. Storing the slots as
i8 is only worth it together with a GEMM that consumes i8 without a dequantise round trip - and the int8
coopmat route is falsified above, so today that means the `H3_GEMM_I8RAW` dequant-on-read path at 3.75x
the time. Measured trade, not a preference.

## Attention is at DRAM roofline; the waste is fp32 K/V (2026-12-03)

T-sweep of `flash_attn_cm2_shader` through `attn_replay.exe`, one binary, real engine tensors:

    T=2048   19.59 ms   7.5 GB   383 GB/s
    T=5992  141.34 ms  64.0 GB   454 GB/s
    T=11984 509.67 ms 258.0 GB   506 GB/s     <- 496 GB/s peak on TU104

K/V bytes = ceil(T/BR) x HEADS workgroups x T x HDIM x 4 B x 2 streams. That arithmetic made the
kernel look bandwidth-bound (506 GB/s "against" a 496 GB/s peak — note that it exceeded the peak,
which should have been the tell). **Measured directly on 2026-12-03 with packed input, it is not
bandwidth-bound:** same tensors, same geometry, same harness, halving the bytes on the wire

    flash_attn_cm2_shader   f32 K/V, 344 MB/tensor   604.55 ms
    flash_attn_cm2h_shader  f16 K/V, 172 MB/tensor   531.43 ms     (-12%)

and both give `gpu_vs_ref = 1.000000` on every sampled head, i.e. **packed f16 is numerically
identical to the fp32 path** (the tiles were already f16). 12% for half the bytes means the kernel at
2 workgroups/SM is issue/latency-limited, not DRAM-limited; the earlier "102% of peak" conclusion is
withdrawn. Do not re-derive it from the traffic table — measure the two widths.

`flash_attn_cm1` (BR 64) halves that traffic and *loses*: 48,128 B shared -> 1 workgroup/SM -> 128
threads = 12.5% occupancy, measured 591.45 ms vs cm2's 509.67 ms. Parity is unaffected (cos 1.000000 vs
CUDA, 4/4 heads). Byte reduction only pays below 24 KB shared, where two workgroups still fit.

The lever that does not disturb occupancy is the storage width: the staging tiles are `float16_t`
either way, so fp32 in global is pure overhead. `shaders/attn_kv_decl.glsl` now serves the bindings and
`kv_fetch()` for both widths (`-DKV_HALF=1` reads packed halves, 8 B per 4-element fetch instead of
16 B), and `shaders/h3_pack_f16.comp` fills them once per block for ~2 ms. Bit-exact: f16 -> f32 -> f16
is identity and `packHalf2x16` rounds ties-to-even like the conversion it replaces.

Cost of the first implementation: two extra buffers, 2 x T x IH x 2 B = **344 MB against 559 MiB of
headroom**, i.e. it fits a one-block run and leaves 215 MiB. That is too thin to default on for an 8 GB
card. The proper fix is to have `qknorm_rope_v1` emit K and V as f16 directly (a second entry point,
f32 Q + f16 K/V), which removes the f32 K/V buffers instead of duplicating them: net -172 MB, not +344.
