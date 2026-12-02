# RESEARCH_LOOP_5 — our hand-written GEMM kernels against reference implementations

Date: 2026-12-02. Subject files (read in full before any hop):
`src/vulkan/gemm_i8_rb.slang`, `src/vulkan/gemm_tiled.slang`, `src/vulkan/convrot_i8_f32.slang`.

Hardware, from the tree's own probe (`tools/probe_int8_dot.c` → `FUSED_INT8_VS_F16_DECISION_2026-12-01.md`):
NVIDIA GeForce RTX 2080 SUPER, TU104, 48 SM, 3072 FP32 lanes, 1815 MHz boost → **11.15 TFLOP/s FP32**,
**495.9 GB/s**, 4 MB L2, 64 KB L1/shared per SM, f16-in/f32-accum tensor peak ≈ **43 TFLOP/s** (the figure the
tree's benches already use). Specs cross-checked at
https://www.techpowerup.com/gpu-specs/galax-rtx-2080-super.b7051 (3072 shading units, 495.9 GB/s, FP32 11.15 TFLOPS).

Reference code read for this loop (paths are the citation):
- https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-vulkan/vulkan-shaders/mul_mm.comp
- https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-vulkan/vulkan-shaders/mul_mm_funcs.glsl
- https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-vulkan/vulkan-shaders/dequant_funcs.glsl
- https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-vulkan/vulkan-shaders/mul_mm_cm2.comp
- https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-vulkan/ggml-vulkan.cpp

Measured baselines used throughout (all from this tree, not estimated):
`gemm_i8_rb` 534 GFLOP/s at 448×5376×5376 and 400 GFLOP/s at 128×2048×2048; f16 coopmat `gemm_coopmat_v6`
12 205 GFLOP/s kernel-only / 3 589 end-to-end at 448×5376×5376, 14 966–16 490 GFLOP/s at FFN shapes;
`convrot_i8_f32` pre-fix 3.3 GB/s (327 ms/H3 block for 1.08 GB of stores).

---

## Hop 1: What does llama.cpp's Vulkan quantised matmul actually do differently from gemm_i8_rb.slang?

LOCATE: Subject is `gemm_i8_rb.slang` (TILE 64×64, BK 16, RB 4×4, 256 threads of 16×16, `shared float As[64][16]`/`Bs[64][16]` = 8 KB, scalar unpacks, two barriers per BK step, per-N scale folded at store) against llama.cpp `mul_mm.comp` + `mul_mm_funcs.glsl` + `dequant_funcs.glsl` at master (HEAD 7d58ebd, 2026-12-02); success criterion is a list of differences that (a) exist in the cited lines and (b) can be measured in our file, not a list of "they are better tuned".

AGAINST: Three differences people assume do not exist, and asserting them would be a false claim: (1) BK is **also 16** for quantised A in llama.cpp — `layout (constant_id = 3) const uint BK = 16; // Assumed to be 32 if working with a quant` with `#define BK_STEP 2` (mul_mm.comp:190-196), and the NVIDIA large config passes BK=16 (ggml-vulkan.cpp:2189); (2) they **also take two barriers per BK block** and are **single-buffered** in master — `barrier();` at mul_mm.comp:419 and mul_mm.comp:479 with no second stage buffer, so "two barriers per step" is not by itself a defect and removing barriers without adding work per barrier would change nothing; (3) their B is **also [N][K] with k contiguous** (`pos_b + col * p.stride_b + row * 2`, mul_mm_funcs.glsl `load_b_to_shmem`), so our B layout is not the difference either. Any hop that "fixes" these three and expects a speedup is measuring a no-op.

FOR: The differences that are real, each with its line: (1) **accumulators per thread**: ours 16 (RB=4×4, gemm_i8_rb.slang:68-71,97-104); theirs 128 = `TM*TN*WMITER*WNITER` = 4×4×2×4 from the NVIDIA large warptile `{128, 128, 128, 16, 64, 64, 2, 4, 4, 1, 32}` = {BLOCK_SIZE, BM, BN, BK, WM, WN, WMITER, TM, TN, TK, WARP} (ggml-vulkan.cpp:2189), i.e. a 128×128 block tile with a 64×64 warp tile. Shared-load instructions per FMA: ours 8 scalar LDS per 16 FMA = **0.5** (gemm_i8_rb.slang:97-104); theirs 24 vector LDS per 256 FMA = **0.094** (mul_mm.comp:444-474) — 5.3× fewer. (2) **bank conflicts**: our `Bs` rows are 16 floats = 64 words apart, and `64 mod 32 = 0`, so the 16 lanes of a half-warp that read `Bs[lx*4+j][kk]` all land in one bank — a **16-way** conflict (4 such loads per k); `As` costs 2-way (the two half-warps differ by 64 words = same bank). Per k per warp: 4×2 + 4×16 = **72 bank-transaction cycles against 16 FFMA issue slots**. Their shared arrays are declared `shared FLOAT_TYPEV2 buf_a[BM * SHMEM_STRIDE]` with `#define SHMEM_STRIDE (BK / 2 + SHMEM_STRIDE_PAD)` and `SHMEM_STRIDE_PAD` = 1 (non-coopmat) or 4 (coopmat) (mul_mm.comp:208-224) — i.e. **vec2 along k plus an explicit pad**, which is exactly the aliasing break we lack; the same repo's commit 16f80bd0c0fa6b27e7d0ec7fcb5a0e0dc5f3fd47 carries the message "fix shmem bank conflict bottleneck", so this is a bug class they hit and fixed, not a theory. (3) **vector width on the global side**: they define `A_TYPE_PACKED16` / `A_TYPE_PACKED32` buffer aliases and `LOAD_VEC_A` of 8/4/2 per quant type (`mm_load_vec_a()`, mul_mm.comp:56-75), so one thread consumes 16 bytes; we load **one 4-byte word per thread and four threads re-read the same word** (gemm_i8_rb.slang:83-94: 16 consecutive `kk` per row resolve to 4 distinct words), i.e. 4× the load instructions and 4× the L1 requests for the same bytes. (4) **shared dtype**: they dequantise into `FLOAT_TYPE` = f16 when `FLOAT16` is defined; we dequantise into f32, doubling both shared footprint and LDS bytes (int8 → f16 is exact here: |v| ≤ 127, and the per-column scale is already folded at store, gemm_i8_rb.slang:114). What we already match: dequantisation fused into the load path, no widened matrix in memory (`dequant_funcs.glsl` `dequantize4`, ours line 91-93), per-block scale handled outside the inner loop.

DECIDE: The three differences that matter, in order, are **accumulators per thread (16 vs 128)**, **shared-memory bank layout (16-way conflict on Bs vs padded vec2)**, and **load vector width (4 B vs 16 B, with 4× redundant word reads)**. BK=16, the two barriers, and the B row layout are *shared* properties, so they are excluded from the change list; the barrier count only matters as work-per-barrier, which the tile change already fixes (4× more FLOPs per barrier at 128×128×16 vs 64×64×16).

RULE: A difference is only admissible if its source line and its arithmetic are both shown; when the reference has the same BK, the same barrier count and the same B layout, the defect is register blocking and bank layout, not "their tile is bigger".

**Evidence — shared-memory cost model for our inner loop** (32 banks × 4 B, Turing):

| access | address (words) | lanes per warp | bank = addr mod 32 | transactions |
|---|---|---|---|---|
| `As[ly*4+i][kk]` | 16(4·ly+i)+kk | 2 distinct (one per half-warp) | identical for both halves (64 ≡ 0) | 2 (2-way) |
| `Bs[lx*4+j][kk]` | 64·lx+16j+kk | 16 distinct | all identical (64 ≡ 0 mod 32) | 16 (16-way) |

Per k per warp: 4 As loads × 2 + 4 Bs loads × 16 = 72 shared cycles for 16 FFMA issues. Padding to stride 17 only reaches 2-way on Bs (`68·lx mod 32 = 4·lx`, 8 distinct banks); conflict-free needs the transposed `[BK][TILE]` layout, because `RB·stride ≡ 2 (mod 32)` has no solution for RB=4.

---

## Hop 2: How much better is a 32×32 or 64×64 register tile with a 16-wide K step and vectorised loads than our BK=16 with two barriers per step?

LOCATE: Claim under test: "a 64×64 register tile (or a 32×32 warp tile) plus vec4 loads is worth 2–4× over our 4×4/BK=16 form". Falsifiable against a published, measured, same-class experiment (SGEMM on an A6000, FP32, i.e. FFMA-bound like ours) and against our own 534 GFLOP/s, whose FFMA roof is 11.15 TFLOP/s (21× headroom).

AGAINST: The published ladder does **not** support "big register tile = 5×" as one step, and a naive reading over-credits it. Simon Boehm's worklog measured, for the same 4092² FP32 problem: naive 309 GFLOP/s; GMEM coalescing 1986; SMEM caching **2980**; 1D blocktiling (TM=8) **8475** (2.8×); 2D blocktiling 8×8 = 64 results/thread **15971** (1.9× over 1D, 5.4× over SMEM-only); vectorised loads **18237** (only 1.14× over 2D blocktiling) (https://siboehm.com/articles/22/CUDA-MMM, results table). So the 64-accumulator tile alone buys **1.9×**, vec4 loads buy **1.14× on top**, and the 5.4–6.1× figure is only reachable *from* the 2980 GFLOP/s baseline that also lacks register blocking. Second AGAINST: tile size is device-dependent, not monotone — the same author's autotuner picked `BM=BN=128, BK=16, TM=TN=8` on the A6000 (19→20 TFLOP/s, +5%) but `BM=BN=64, BK=16, TM=TN=4` on an A100 (12.6 vs 12.0 TFLOP/s), i.e. the smaller tile won on the newer part. Third AGAINST: the vec4 shared load (LDS.128) in that kernel is only obtainable **because As is transposed**; transposing a shared tile makes the global→shared store strided, so the win is conditional on also fixing the store path — a detail that turns "add vec4" into a two-sided layout change.

FOR: The mechanism is instruction count, and it is countable in our file. Ours: 8 scalar LDS per 16 FMA (0.5 LDS/FMA) at 4×4. Kernel 5: `BK*TM*2 = 128` SMEM accesses for `BK*TM*TN = 512` FMA = 0.25 LDS/FMA. Kernel 6 with transposed As: 32 LDS.128 instructions for the same 512 FMA = 0.0625 LDS/FMA, i.e. **8× fewer LDS instructions than ours**, and the measured 6.1× total (2980 → 18237) is the fraction of that headroom the hardware actually returned. Our own ceiling check: at 534 GFLOP/s we are at 4.8% of the 11.15 TFLOP/s FFMA roof, so a 6× improvement to ~3.2 TFLOP/s is still far below the FFMA roof and therefore not blocked by anything else (Hop 3 shows bandwidth is irrelevant at these shapes). Independently, llama.cpp's shipping numbers put the same conclusion on the table: 128 accumulators/thread and 0.094 LDS/FMA (Hop 1) is the configuration a mature Vulkan matmul chose for this exact problem class.

DECIDE: Sweep centre is **8×8 (64 accumulators/thread) with a 16-wide K step and vec4 shared loads**, not 4×4 (too few FMAs per LDS) and not 16×16 (256 accumulators/thread cannot coexist with 32 operand registers inside the 255-register budget). Expected band from evidence: **1.9× (tile alone) to 6.1× (tile + transposed shared + vec4)**, with the two barriers per BK step retained — they are not the cost, and removing them without more work per barrier is unmeasurable. A 32×32 warp tile with a 16-wide K step is the same choice at warp granularity and should be one of the sweep points, because the A100 result shows the optimum can move down a size.

RULE: Attribute gains to the counter they move — LDS instructions per FMA, bank-conflict transactions, accumulators per thread — and quote the baseline each multiplier is relative to; "5× from a bigger tile" is a claim about kernel 3→5, not about 2D-blocktiling alone.

---

## Hop 3: At M=1889, N=7168, K=5376, how many GFLOP and how much weight traffic is there, and which of our kernels is memory-bound?

LOCATE: Exact arithmetic for the shapes in scope, then a per-kernel classification: `gemm_i8_rb` (fused int8, scalar FFMA), `gemm_tiled` (f32 shared-tile), `convrot_i8_f32` (streaming dequantise), `gemm_coopmat_v6` (f16 tensor). Criterion: FLOP/byte against the machine balance of the *instruction class each kernel uses*, not against DRAM alone.

AGAINST: "These are big-M shapes, so the GEMM is memory-bound and we should optimise traffic" is false here and the numbers are not close. At M=1889, N=7168, K=5376: 2·M·N·K = **145.6 GFLOP**; INT8 weights N·K = **38.5 MB**; A = M·K·4 = 40.6 MB; C = M·N·4 = 54.2 MB. Arithmetic intensity = 145.6e9 / 133.3e6 B = **1092 FLOP/B**, against a machine balance of 11.15e12/495.9e9 = **22.5 FLOP/B** for FFMA and 43e12/495.9e9 = **86.7 FLOP/B** for f16 tensor cores. The kernel is 13–49× on the compute side of the ridge. Total unavoidable traffic is 133 MB = **0.27 ms** at 495.9 GB/s, versus **273 ms** measured for `gemm_i8_rb` at its own 534 GFLOP/s — traffic is 0.1% of runtime. Even the worst-case A re-read of our dispatch order (`gl_WorkGroupID.x` = M tile, so the x-sweep streams all of A once per N tile of 64: 40.6 MB × 112 = 4.55 GB = 9.2 ms) is 3.4% of runtime. A second AGAINST, aimed at the opposite error: `convrot_i8_f32` is *not* bandwidth-bound either, despite being a pure streaming kernel (AI ≈ 0.25 FLOP/B by construction, so memory-class) — it measured **3.3 GB/s** against a 495.9 GB/s roofline and a 0.39 ms floor for 1.08 GB of stores, i.e. it was **latency**-bound on 1-byte loads, which is why the vectorised `rot == 0` path (32 elements/thread, two uint4 in, eight float4 out, convrot_i8_f32.slang:49-69) was the fix and not a traffic reduction.

FOR: The classification is unambiguous once each kernel is compared to its own roof, and the spread is the whole story: `gemm_i8_rb` 145.6 GFLOP in 273 ms = 534 GFLOP/s = **4.8% of the 11.15 TFLOP/s FFMA roof**, i.e. issue/LDS-bound (Hop 1's 72 shared cycles per 16 FFMA is the mechanism); `gemm_tiled` at ~2 TFLOPS (the 221 ms/block FFN figure in its own header comment) = **18% of the FFMA roof**, also compute-bound but 3.7× closer; `gemm_coopmat_v6` at 15–16.5 TFLOP/s = **35–38% of the 43 TFLOP/s tensor roof**, compute-bound and the only kernel near a roof; `convrot_i8_f32` is the single genuinely memory-class kernel and is now vectorised. The per-token consequence: this one layer costs 273 ms on the int8 path and 9.4 ms on the coopmat path (145.6/15.5), while the weight bytes are identical (38.5 MB) in both cases — only the compute path moved.

DECIDE: `gemm_i8_rb` = compute-bound (specifically issue-bound, 21× off its roof); `gemm_tiled` = compute-bound (5.5× off); `gemm_coopmat_v6` = compute-bound (2.6–2.9× off, the only realistic tuning target); `convrot_i8_f32` = memory-class, measured latency-bound before the vectorised path. Therefore no optimisation in this loop targets DRAM traffic except deleting the widen pass, and Hop 5's ranking excludes split-K and cache-blocking for traffic reasons.

RULE: Classify with AI against the balance of the kernel's own instruction class, and report GFLOP/s against that class's roof (FFMA 11.15, tensor 43) — for AI > 100 FLOP/B a bandwidth story is arithmetically excluded, and a kernel at 3 GB/s is a latency bug, not a bandwidth ceiling.

**Evidence — arithmetic table (2·M·N·K; bytes at f32 for A and C):**

| M | N | K | GFLOP | W int8 | A | C | AI (int8 W) | mem floor | @534 GFLOP/s | @15.5 TFLOP/s |
|---|---|---|---|---|---|---|---|---|---|---|
| 909 | 7168 | 5376 | 70.1 | 38.5 MB | 19.5 MB | 26.1 MB | 833 | 0.17 ms | 131 ms | 4.5 ms |
| 1889 | 7168 | 5376 | 145.6 | 38.5 MB | 40.6 MB | 54.2 MB | 1092 | 0.27 ms | 273 ms | 9.4 ms |
| 1889 | 14336 | 5376 | 291.2 | 77.1 MB | 40.6 MB | 108.3 MB | 1288 | 0.46 ms | 545 ms | 18.8 ms |
| 1889 | 5376 | 14336 | 291.2 | 77.1 MB | 108.3 MB | 40.6 MB | 1288 | 0.46 ms | 545 ms | 18.8 ms |

Barriers for the 5376-deep shapes: K/16 × 2 = **672 per workgroup**; the 14336-deep shape: **1792**.

---

## Hop 4: Is f16 or bf16 tensor cores with INT8 weights dequantised on the fly the standard approach for this shape?

LOCATE: Question is which operand path a mature implementation uses for quantised weights at AI ≈ 850–1300 FLOP/B on Turing, judged against (a) llama.cpp's coopmat2 matmul, (b) MARLIN's published design, (c) what our own device and driver actually expose. Success = a decision that is executable on TU104 with this driver, not the state of the art on Ampere.

AGAINST: On *this* card the full "standard" recipe is partly unavailable, and three of its parts would be dead code: (1) the decode-fused tensor load that makes on-the-fly dequant cheap is `VK_NV_cooperative_matrix2` (`coopMatLoadTensorNV` + `DECODEFUNCA` + `tensorViewTranspose`, mul_mm_cm2.comp:501-522), and ggml gates cm2 on that extension (ggml-vulkan.cpp:4845) while gating plain cm1 on `VK_KHR_cooperative_matrix` (ggml-vulkan.cpp:4835) — TU104 reports the latter only. (2) bf16 is not a Turing tensor format: ggml skips every bf16 coopmat pipeline unless `device->coopmat_bf16_support` (ggml-vulkan.cpp:2498, 2789, 2943), and TU104 does not report bf16 cooperative-matrix shapes. (3) int8 cooperative matrix is advertised by this driver and **unusable**: our own `bench_i8cm` produces 254/256 wrong elements and then `VK_ERROR_DEVICE_LOST` at 256×256×512 (tree doc `FUSED_INT8_VS_F16_DECISION_2026-12-01.md`), so "just use int8 tensor cores and skip dequant" is a verified negative on this machine, not an option to schedule.

FOR: With those three excluded, the answer is still yes, in the f16 form, and the evidence is measured rather than argued. llama.cpp's design is: keep weights in packed quant blocks, dequantise **into the tile that feeds the tensor-core load**, and never materialise a widened matrix — `dequant_funcs.glsl` provides `dequantize1/dequantize4` per quant type and `load_a_to_shmem` writes `FLOAT_TYPEV2` (f16 pairs when `FLOAT16` is defined) straight into `buf_a` (mul_mm_funcs.glsl, `store_a`). MARLIN states the same thesis for 4-bit weights and batch 16–128: dequantise on the fly into the exact tensor-core register layout (offline weight repack so "the 16-byte vector read by each thread contains precisely its necessary 8 quantized weights"), which is how a compressed weight beats dense fp16 cuBLAS (https://arxiv.org/abs/2408.11743, §3 "Dequantization and Tensor Cores"). Our tree already has the measurement that closes the argument on this card: `gemm_coopmat_v6` (f16 in, f32 accumulate) does 12 205 GFLOP/s at 448×5376×5376 and 14 966–16 490 GFLOP/s at the FFN shapes, with `cos 0.999999956` against a double-precision reference from the same INT8 bytes — 29–31× the fused int8 kernel on identical inputs, and f16's 11 mantissa bits beat the 7 bits an int8 activation quantisation would carry. The one thing we do *not* yet do is MARLIN's step: our pipeline still materialises a 77 MB f16 mirror of a 38.5 MB int8 layer (23.2 ms per 28.9 MB on device), which at AI 847 FLOP/B is pure waste.

DECIDE: **f16 tensor cores with INT8 weights dequantised on the fly — yes; bf16 — no (not a TU104 tensor format, and ggml itself gates it off); int8 cooperative matrix — no (verified device-lost on this driver).** The executable form on cm1 is: dequantise int8 → f16 directly into the shared tile that `coopMatLoad` reads (no f16 mirror in VRAM), f32 accumulators, per-column scale applied once at store. This is the direction with a measured 29× on the table, and it is the top-ranked item in Hop 5.

RULE: Choose the operand path from the extensions the *target* device actually reports and from a measured gate on that device; report "standard practice" only after the local negatives (bf16 shapes, int8 cm) are checked, because a recipe that needs cm2 or bf16 is unimplementable on Turing regardless of how standard it is elsewhere.

---

## Hop 5: Which concrete changes do we make, ranked by expected gain, and what must the tuning sweep measure?

LOCATE: Ranked change list for M ∈ [909, 1889], N ∈ {5376, 7168, 14336}, K ∈ {5376, 7168, 14336} on TU104 (495.9 GB/s, 11.15 TFLOP/s FFMA, 43 TFLOP/s f16 tensor), where each entry names the counter it moves, the evidence for its multiplier, and the gate that would falsify it.

AGAINST: The ranking cannot be "tune `gemm_i8_rb`", and saying so plainly is the point of this hop: its ceiling is the FFMA roof, 11.15 TFLOP/s = **21× its measured 534 GFLOP/s**, while the coopmat path already delivers 15.5 TFLOP/s = **29×** on the same bytes. A perfect scalar int8 kernel still loses to the f16 tensor path by ~1.4×, and no amount of bank-conflict fixing closes that — it only recovers the 21× that FFMA allows. Equally, three plausible items must be struck: **split-K** is unnecessary (M=909 gives ceil(909/64)=15 M-tiles × 112 N-tiles = 1680 workgroups over 48 SMs = 35 waves, no tail-wave problem, and split-K would add a reduction pass over 54 MB of C); **DP4A** is not the win (4 MACs per instruction, so its instruction-issue ceiling is ~4× 534 ≈ 2.1 TFLOP/s, still 7× below the cm1 path, and it additionally requires quantising activations per row); **int8 cooperative matrix** is a verified negative on this driver (Hop 4).

FOR: Ranked, with the multiplier each item is entitled to:

1. **Route int8 weights through dequant→f16 shared→coopmat cm1, and delete the f16 mirror.** Measured, same bytes, same card: 534 → 12 205–16 490 GFLOP/s (**23–31×** kernel); the same path end-to-end is only 3 589 GFLOP/s because 4.4 ms of its 7.22 ms is host staging, which item 5 removes. Counter moved: instruction class (FFMA → tensor). Gate: `bench_gemm_gpu_chain` at M=909/1889 with cos ≥ 0.999999 vs double, and a negative control that keeps the old FFMA kernel compiled in.
2. **If `gemm_i8_rb` stays as the accuracy tool, repack B offline to `[K/4][N]` uint32 (4 n per word) and transpose shared to `Bs[BK][TILE]`.** This is the only change that fixes all three Hop-1 defects at once: 16-way → conflict-free (lanes read consecutive words), 4 scalar B-LDS per k → 1, 4-byte global loads → 16-byte `uint4`, and the 4× redundant word reads disappear because one word now serves the 4 accumulator columns a thread owns. Modelled cost per k per warp: 72 bank cycles → ~6, against 16 FFMA issues (**3–6×**, bounded by the 21× FFMA headroom). This is MARLIN's offline-repack trick applied to int8. Gate: conflict-transaction counter must fall by ≥8× or the change is not doing what it claims.
3. **f16 shared tiles instead of f32** (int8 → f16 is exact for |v| ≤ 127; per-column scale stays folded at store). Halves LDS bytes and shared footprint, which is what makes a 128-wide tile fit; expected **1.2–1.8×** on the SIMT kernel and a prerequisite for item 4. Gate: identical `cos` to the f32-shared build (bit-exact is not expected, cos must not move).
4. **Tile 64×64 → 64×128 with an 8×8 register tile (64 accumulators/thread), 16-wide K step.** Published analogue: 1.9× (2980 → 15 971 GFLOP/s) for 2D blocktiling plus 1.14× for vec4 (https://siboehm.com/articles/22/CUDA-MMM). **Keep BM=64 on purpose**: M=909 = 7.10 × 128, so BM=128 pads to 1024 rows and wastes 12.6%, while BM=64 pads to 960 and wastes 5.6% and needs no padding of the A stage; the sweep must confirm this rather than assume it (the A100 result in Hop 2 shows the optimum moving down a size).
5. **Keep the vectorised `convrot_i8_f32` `rot == 0` path and never reintroduce a per-element widen** (327 ms → the 32-elements-per-thread path); and run `wubumm_gemm_gpu_run_dev()` in the block loop so the activation never leaves the device between qkv → attn → mlp (1.5–2.5× end-to-end, from the 4.4 ms staging gap already measured).
6. **Do not** add split-K, DP4A, int8 coopmat, or a bf16 path on this card (reasons above).

DECIDE: Execute in the order 1, 5, 2, 3, 4 — item 1 is the only one whose multiplier is already measured on our hardware, item 5 is free, and items 2–4 only matter if `gemm_i8_rb` is retained for accuracy, in which case they must be applied together (repack + transposed shared + f16 + 8×8) because each alone is a partial fix of one counter.

RULE: Rank by measured multiplier against the roof of the instruction class being used, delete any item whose ceiling is below the best already-measured alternative, and require every change to name its counter and carry a negative control on the old kernel.

**What the sweep must measure (and nothing else):**

| dimension | values | why |
|---|---|---|
| shape | M ∈ {909, 1024, 1889}, N ∈ {5376, 7168, 14336}, K ∈ {5376, 7168, 14336} | covers the tile-quantisation worst case (909) and both FFN orientations |
| tile | BM ∈ {64, 128} × BN ∈ {64, 128, 256} | BM=128 vs BM=64 is the 12.5% tail question at M=909 |
| K step / stages | BK ∈ {16, 32, 64} × stages ∈ {1, 2, 3} | BK=16 is shared with llama.cpp; stages is where our single-buffer form differs |
| register tile | TM×TN ∈ {4×4, 8×8}, WM/WN ∈ {32×32, 64×64} | Hop 2's 0.5 → 0.0625 LDS/FMA ladder |
| shared dtype | f32 vs f16 | item 3; must not move `cos` |
| B layout | `[N][K]` bytes vs `[K/4][N]` uint32 | item 2; the only way to get 16-byte weight loads |

Per variant, record: **GFLOP/s against both roofs** (11.15 FFMA / 43 tensor); **LDS instructions per FMA** and **shared bank-conflict transactions** (`smsp__inst_executed_op_shared_ld`, `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum`); **registers/thread and achieved occupancy**; **bytes materialised per GEMM** (must be 0 widened bytes above the packed weights); **tile waste** = ceil(M/BM)·BM/M; **kernel-only vs end-to-end gap** (the 4.4 ms staging term); and **accuracy** (`cos`, `max|d|`, `rms`) against a double-precision reference computed from the same INT8 bytes. Every variant ships with the pre-change kernel rebuilt with **only that change disabled** — a variant that wins with the mechanism off is measuring noise, not the change.
