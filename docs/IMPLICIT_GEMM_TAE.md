# Implicit GEMM for the TAE conv — feasibility note (not implemented)

Status: **design only, nothing built.** Written after the f32 direct conv reached 973 GFLOPS
(7.5% of this card's f32 peak) with no profiler available for Vulkan shaders, and after
confirming the engine already runs cooperative-matrix GEMMs at **7.72 TFLOPS**. The question is
whether the conv should stop being a conv.

## The formulation

`conv2d(x, W)` with a 3×3 kernel is `C[M,N] = A[M,K] @ B[K,N]`:

- `M` = output pixels (`h*w`, one output position each)
- `N` = output channels `co`
- `K` = `ci * 3 * 3` (every input channel × every tap)

`B` is the weight matrix in the `[tap][co]` layout the kernels already use — **no repacking
needed**. `A` is the im2col patch matrix, which is the only new cost.

## What the shapes allow

| layer | N = co | K = ci·9 | N%16 | K%16 | coopmat 16×16×16 |
|---|---|---|---|---|---|
| module 1 24→96 | 96 | 216 | 0 | 8 | **pad K to 224** |
| conv 7 96→96 | 96 | 864 | 0 | 0 | fits |
| conv 12 96→96 | 96 | 864 | 0 | 0 | fits |
| block out 96→64 | 64 | 864 | 0 | 0 | fits |
| conv 17 64→64 | 64 | 576 | 0 | 0 | fits |
| final 64→3 | **3** | 576 | 3 | 0 | **N too small — keep the direct kernel** |

Four of six shapes line up with a 16×16×16 cooperative matrix with no padding at all. Two need
special handling, and both are single layers rather than the hot path: module 1 pads K by 8
(waste 3.6% of that GEMM), and the final 64→3 conv should simply stay on `conv2d_tae` since N=3
would waste 81% of a 16-wide tile.

## Cost of the patch matrix

Explicit im2col, `M×K` floats, at the sizes this chain actually runs:

| output size | ci=64 | intensity |
|---|---|---|
| 8×8 | 0.14 MB | 7.58 MAC/byte |
| 32×32 | 2.25 MB | 7.58 MAC/byte |
| 128×128 | 36.0 MB | 7.58 MAC/byte |
| 256×448 | 252 MB | 7.58 MAC/byte |

7.58 MAC/byte is above the ~5 MAC/byte needed to stay compute-bound at 4 TMAC/s against
~400 GB/s of effective bandwidth, so an explicit materialisation is defensible. At ci=96 the
figure is better still: **11.37 MAC/byte**. At 256×448 the buffer is 252 MB — it fits in 8 GB
but it is the one size where a fused/implicit gather would be preferable to materialising.

**The algebra is already verified on the CPU** — `python tools/im2col_check.py` (numpy, float64)
reproduces the direct conv for 96→96, 96→64, 64→64 (with and without bias) to max|diff| 3e-14,
confirms module 1's K=216 works both raw and padded, and proves that **zero-padding K from 216 to
224 changes nothing** (5.8e-15). Do this before writing the shader: a wrong tap order or padding
convention yields a kernel that looks plausible and is subtly wrong, which is exactly the class of
bug that cost a session at L82.

Two implementations, in order of effort:

1. **Explicit im2col + existing coopmat GEMM.** Reuses `wubumm_vk_gemm_coopmat` unchanged; adds
   one gather shader. Lowest risk, proves the win, costs a 36–252 MB buffer.
2. **Implicit gather inside the cooperative-matrix shader.** `coopMatLoad` wants a strided
   matrix, not a gather, so this needs either a manual per-fragment gather (compute the 9 tap
   offsets per K element) or the vendor "global cooperative operand load" paths (QCOM's
   extension; ncnn ships 13 such conv shaders). More work, no buffer.

## Expected gain, and the honest ceiling

Reference points measured on this machine: direct conv **973 GFLOPS**; cooperative-matrix GEMM
**7.72 TFLOPS** on the engine's FFN shapes. The TAE GEMMs are much smaller (M up to 16k, N = 64
or 96, K = 576–864), so they will not reach 7.72. A realistic band is **3–4 TFLOPS**, i.e. a
**3–4× speedup on conv-bound work**, taking a 448×256 frame from ~100 ms to roughly
**30–50 ms** if the decode stays conv-bound.

### Correction: the engine is not GEMM-bound, so this is not where the time is

An earlier draft of this note said the DiT is ~500 ms/block ≈ 50 s and implied GEMM dominates.
That was wrong. The measured block (from the engine's own stage timings) is **~298 ms**, split:

| stage | per block | over 100 block-evals |
|---|---|---|
| ffn (coopmat, 7.72 TFLOPS) | 123.0 ms | 12.3 s |
| attention | 72.0 ms | 7.2 s |
| adaLN | 64.6 ms | 6.5 s |
| qkv (shader 33) | 19.0 ms | 1.9 s |
| out_proj (shader 33) | 19.0 ms | 1.9 s |
| **block compute total** | **297.6 ms** | **29.8 s** |

So **GEMM is 54% of a block but only ~16 s (26%) of a 62.4 s run**. The other ~32 s sits outside
block compute entirely — init, weight uploads and staging. That reframes everything: the largest
single item in a 2-step run is probably **setup, not any kernel**, and the phase timing added in
`805dcbb` (setup / diffusion / teardown) has never been run. Measure that before optimising
another kernel of any kind.

Implication for this document: implicit GEMM would improve a decode path that is already
~100 ms/frame. It would not touch a run whose remaining 32 s is unmeasured setup. Build it for
decode latency if that matters; do not build it expecting generation time to move.

## Prerequisite that has nothing to do with kernels

The f16 standing direction applies here too: f16 halves the patch matrix, the weight traffic and
the shared-memory footprint, and Turing has **no bf16 hardware** while f16 runs on tensor cores.
The TAE chain is f32 throughout today. A f16 im2col path is the version worth building, with the
existing `cos >= 0.999` chain gate against the f32 oracle as the acceptance test — a precision
change, not a plumbing change, so cosine is the right gate rather than bit-identity.

## References consulted

- CUTLASS, *Implicit GEMM Convolution* — the standard formulation and why im2col is folded in.
- ncnn PR #7269 — 13 QCOM cooperative-matrix shaders for convolution/deconvolution/GEMM/INT8/
  Winograd/attention, i.e. this is done in Vulkan in production.
- ggml releases — `CONV_2D` moved to an implicit GEMM path for F32 kernels.
- Khronos Vulkanised 2026, *Enhancing Usability of Coop Matrices* (Qualcomm) — notes that
  convolution with cooperative matrices requires im2col.
