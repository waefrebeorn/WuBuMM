# H3 f16 adaptation — what to convert, and the part that must stay f32

The direction is f16, and it is right: our GEMMs sit on the GeForce f32-accumulate
half-rate path, attention never touches tensor cores at all, and every activation buffer is
4 bytes when 2 would do. But "convert everything to f16" would produce **inf on the first
block**, and there is a measured, model-specific reason why.

---

## 1. The hard constraint, measured on MiniMax-H3 itself

The `ComfyUI-MiniMaxH3-FP16Safe` project ported exactly this model and opened with:

> **fp16 is not supported.** The root cause is that activation dynamic range far exceeds
> fp16's representable range.

Their measurements on the real model at an extreme timestep:

| tensor | measured magnitude | fp16 limit (±65504) | verdict |
|---|---|---|---|
| **residual stream** | up to **~5×10⁵** | 65,504 | **OVERFLOWS 7.6×** |
| **fc2 (MLP output)** | ~**5×10⁵** | 65,504 | **OVERFLOWS 7.6×** |
| gated-silu product | ~5.9×10⁴ | 65,504 | marginal (90% of range) |
| fc1 (MLP activation) | ~5.85×10² | 65,504 | safe (112× headroom) |
| P@V (attention output) | ~7×10² | 65,504 | safe (93× headroom) |

fp16 has 5 exponent bits. The residual stream is a running sum across 50 blocks, and on
this model it grows past 65504 — so the failure is not one bad tensor, it is
`x = x + f(x)` overflowing and poisoning everything downstream with inf/NaN.

**Our engine is safe today only because every activation buffer is f32.** That is a real
asset, and it is the thing a careless f16 conversion would destroy.

---

## 2. The recipe that works

The FP16Safe port converged on: **matmuls in f16, residual path in f32, and fixed
power-of-2 scaling on the ops that overflow.** Their allocation:

| component | precision | note |
|---|---|---|
| residual stream (`DiTBlock`, `RefinerBlock`) | **fp32 accumulate** | the non-negotiable one |
| RMSNorm (210 instances) | **fp32 compute**, I/O dtype preserved | norm statistics need range |
| attention | **fully fp16** SDPA, fixed **÷2⁸** input scaling | P@V peak is only ~700 |
| MLP | **fully fp16** + fixed scaling: **gate ÷2⁴, fc2 input ÷2³** | keeps gated-silu under the limit |
| text path (`condition_proj`) | fp32 | real-context overflow risk |
| video VAE | untouched — native fp16 path measured finite | |

With the scalings applied, they measured the attention/MLP input peak at **78.5** against
the 65504 limit — **830× headroom**. The overflow is entirely in the residual path, and it
is removable by keeping *that* path wide while the matmuls stay narrow.

Power-of-2 scaling is the right mechanism because it is exact in binary floating point:
multiply by 2⁻⁸, run the f16 op, multiply back, and no mantissa bits are lost — only the
exponent shifts.

---

## 3. What this means for each angle in the plan

| angle | f16 verdict |
|---|---|
| **A1 INT8 weights** | W8A16 already agreed; f16 compute path unchanged |
| **A2 attention interop** | interop cost is sync, not dtype — f16 does not fix it |
| **A11a attention kernel** | **convert** — f16 operands are safe here (peak ~700) and it is currently f32 SIMT with no tensor cores |
| **A11b FFN buffers** | **convert with scaling** — gate ÷2⁴ and fc2 input ÷2³, else gated-silu sits at 90% of range |
| **A11c residual stream** | **DO NOT convert** — 5×10⁵ overflows by 7.6×; keep fp32 |
| **A11d norms** | **DO NOT convert the statistics** — compute in f32, store I/O in f16 if the buffer type requires it |
| **A9 GEMMs on CUDA** | f16 inputs yes; f16-accumulate with promotion is the 2× lever |
| **A8 VAE decode** | already fp16 natively; the problem there is VRAM residency, not dtype |
| **A3 adaLN** | modulate buffers can be f16 (values are small), but the residual it feeds cannot |

---

## 4. Order of work, cheapest and safest first

1. **Attention to f16** — built and compile-verified already
   (`cuda_h3_attn_device_tiled_f16`, f16 operands / f32 compute). Peak there is ~700, so
   headroom is ~93× and this is the lowest-risk conversion in the pipeline.
   Gate: cos ≥ 0.999 against the f32 attention output.
2. **FFN buffers to f16 with the fixed scalings** — gate ÷2⁴, fc2 input ÷2³. Still loses
   ~162 MB/block of traffic (~12 ms). Gate: cos ≥ 0.999 end-to-end.
3. **adaLN modulate buffers to f16** — another ~51 MB/block (~4 ms). Low risk.
4. **Residual stream stays f32, permanently.** Any proposal to convert it must first show
   this model's residual peak is under 65504, and the published measurement says it is
   5×10⁵.

---

## 5. The gate

f16 operands cannot be byte-identical by construction, so the gate is cos ≥ 0.999 against
the current f32 path, with the f16-weights precedent (`4d106bd7` → cos 0.999893,
PSNR 39.44 dB) as the standard to beat.

**A NaN/Inf check belongs in the gate**, not just a cosine: an overflowed residual can
produce a plausible-looking cosine on the surviving elements while the tensor is poison.
Check `isfinite` over the whole latent before computing cos.

---

## 6. Bit layout, not arithmetic — and why bf16 casts lose on Turing

fp16 is a 16-bit **word**. Converting it is a bit-layout operation (sign / 5-bit exponent /
10-bit mantissa), and the layout is identical on x86, ARM and every Vulkan/CUDA device.
Endianness only enters if code reads or writes the two bytes separately; nothing in this
tree does. What actually breaks converters is treating the pattern as a number.

I audited every f16/bf16 conversion in the tree against IEEE over **all 65,536 patterns**
(`tests/test_f16_exhaustive.c` + a numpy reference):

| implementation | before | after |
|---|---|---|
| `h3_conditioning_bridge_v2.c :: f16_to_f32` | **63,488/65,536 (96.9%)** | **65,536/65,536** |
| `wubumm_clipproj_textenc.c :: bf16()` | **1/65,536 (0.002%)** | **65,536/65,536** |
| `wubumm_clipproj_textenc.c :: fp16_to_fp32()` | 65,536/65,536 | unchanged |

The two real bugs:
- **`f16_to_f32`** multiplied the subnormal mantissa by `6.1e-5f` instead of the exact
  2⁻¹⁴, putting ~0.06% error on all 2,046 subnormals; and it mapped inf to `±1e30` and then
  applied the sign **again**, so **−inf came back as +1e30** — a silent finite value where a
  finite value must never appear.
- **`bf16()`** was `(float)((uint32_t)x << 16)` — a *numeric* cast of the bit pattern. bf16
  `1.0` (0x3F80) decoded to `1.065×10⁹`. Only 1 pattern in 65,536 happened to be right.

Both are fixed and both now pass exhaustively. Note that I made the same mistake in my own
reference implementation first (a numeric cast instead of a bit reinterpretation), which is
a fair illustration of how easy this error is to write.

**On bf16: Turing has no BF16 hardware at all.** The research for this project states it
plainly — *"Turing hardware lacks dedicated BF16 circuitry, so gains are FP16-only"* — so
any bf16 matmul on this card is software-emulated while f16 runs on tensor cores at
53.8 TFLOPS. Casting bf16 is therefore the wrong direction here: f16 should be over-used,
not avoided.

Where the bf16 actually is: the checkpoint is **98.4% f16 by bytes** (302 tensors,
36.8 GB) and 4% bf16 (220 tensors, **1.52 GB**) — and every one of the nine large bf16
tensors belongs to `token_refiner.blocks.{0,1}`. `h3vk2_safetensors_v2.c` contains **zero**
references to `token_refiner`, so the main engine never reads them; the bf16 cost is in
adjacent text/flow paths (`wubumm_flowmodel.c` calls `wubumm_gemm_bf16`). If those paths are
ever put on the request path, convert their weights to f16 rather than running a bf16 GEMM:
on this card that is the difference between tensor cores and emulation.

---

## 7. Sources

- `ComfyUI-MiniMaxH3-FP16Safe` DEVELOPMENT_EN.md — the measured magnitudes and the
  fp32-residual + power-of-2-scaling recipe for this exact model
- FlashAttention-3 (arXiv 2407.08608) — FP16 attention keeps softmax in FP32 and measures
  no worse than the f32 reference
- FP16-accumulator study (arXiv 2410.02367) — P·V with an FP16 accumulator: identical cos
- mlinterviewnotes numerics — fp16 range/eps table and why bf16 won for residual streams
- "The Weight Is Over" (arXiv 2609.21849) — on GeForce, FP16/BF16 with FP32 accumulation is
  half of peak FP16 throughput; FP16 quality within noise of BF16
- Khronos cooperative-matrix deck — NVIDIA coopmat supports A=B=fp16, C=D={fp16 or fp32}
