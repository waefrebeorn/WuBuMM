# Lilypad: "no workaround" is an assumption, not a law

> **RETRACTED (same session, measured).** This document's conclusion — that the Turing
> cooperative-matrix miscompile was the cause of our cos 0.227981612 outlier — is **false
> for our shaders**. With the tiled register-stacked GEMM forced, `b44` is
> **bit-identical** to the coopmat_v10 build: cos 1.000000000, maxabs 0.000e+00
> (`b44.bin` vs `ref_default.bin`). The outlier `a26.bin` was produced at 03:53, two
> minutes before `2a3cb6b "attn: the flash kernel was async, not fast; sync it and make
> it the default"` — it is a **race artifact**, not a kernel difference. The commits that
> follow also record `a8daba9 "label: the PATHS line was claiming the f32 shader33 GEMM on
> every default run"`, so a26's own label cannot be trusted either.
>
> Passes 1–5 below remain valid as precedents (ncnn does default coopmat off, ggml does
> keep an f32-accumulator fallback), but the DECISION they produced here was wrong and the
> guard has been reverted. The transferable lesson is Pass 2's: a comparison that holds
> every input constant and varies only the suspect is the only one that can convict it —
> and a reference produced before a race fix is not a reference at all.


Thread chain studied 2026-12-03 on the Turing cooperative-matrix miscompile. Method:
`lilypad-thread-study` step 10 — when a claim says a mechanism cannot be avoided,
hunt the same mechanism proven working somewhere with fewer resources, extract the
condition, then test that condition here.

Rig: RTX 2080 SUPER (TU104, CC 7.5, 8 GiB, 48 SMs).

## Pass 1 — "There is no workaround for the Turing miscompile"

LOCATE: `ggml-org/llama.cpp#19075`, comment by jeffbolznv (NVIDIA), 2026-01-29:
*"It has similar characteristics to an internal compiler bug we're working on…
As far as we know, the bug only affects Turing, but I don't have any suggestions
for a workaround at the moment. The coopmat2 path doesn't appear to be affected,
though I think that's just by luck. … I would suggest to disable the coopmat1
path for Turing."* Restated downstream as "no workaround" (`zortos293/Lichii#1694`,
which also records: *"The self-test passes there, so it cannot catch this."*)

AGAINST: The sentence is self-contradictory as an absolute — the same paragraph
gives a workaround ("disable the coopmat1 path for Turing") and names a second
path that is not affected. What is missing is not a workaround but a *replacement*
fast path, and the engineer is judging inside one implementation's option set.

FOR: A miscompile in the vendor's compiler is real and out of our control; the
instruction sequence it emits cannot be trusted on this chip.

DECIDE: **CLOSED as stated — false as generalised.** There is no *shader-level*
workaround for the miscompiled intrinsic. There is a well-established
*architecture-level* workaround: do not emit the intrinsic. Rung: vendor statement
(no local control) + our own A/B below.

## Pass 2 — "coopmat is the fast path, so Turing must use it"

AGAINST: On this rig the tiled path is 2× slower (1469 ms/block vs 777) but the
coopmat path produces a different answer. A fast wrong answer is not a fast path.

FOR: cooperative matrices are the only way to reach tensor cores on Turing.

DECIDE: **Rejected as a rule.** Speed only ranks after the number is right. The
correct question is "what is the fastest *correct* path", which is exactly the
tiled register-stacked GEMM until/unless a coopmat shader is verified per-shape.

## Pass 3 — Precedent: ncnn never turned coopmat on by default

LOCATE: `Tencent/ncnn` `src/layer/vulkan/convolution_vulkan.cpp`:
`use_cooperative_matrix = false;` with per-shape opt-in (`if (coopmat_M == 0)`),
and PR #6573 *"implement vulkan gemm packed"* — ncnn's acceleration story is its
own packed tiled GEMM.

MECHANISM: a portable packed/tiled kernel is the product; vendor matrix units are
an optional accelerator gated per architecture and per shape.

CONDITION: the fallback must exist, be maintained, and be the default.

## Pass 4 — Precedent: ggml keeps an explicit f32-accumulator tiled pipeline

LOCATE: `ggml/src/ggml-vulkan/ggml-vulkan.cpp` — creates `{f16,f32}` accumulator
pipeline variants and keeps `pipeline_matmul_f32` as the fallback when a coopmat
variant is unavailable or unwanted.

MECHANISM: correctness variants are first-class pipelines selected at dispatch
time, not a compile-time bet.

CONDITION: the selector keys on *device properties*, not on a build flag alone.

## Pass 5 — Local measurement (this rig)

Same checkpoint (`minimax_h3_pi2step_i8`), same geometry (LATENT_T=107, H=16, W=28),
same simple schedule (sigma 0.9965), same attention, 1 step, final f32 latent:

    gemm=gemm_tiled(f32,shader33)   -> C:/HOT/cache/a26.bin   (the verified reference)
    gemm=coopmat_v10(128x128,16w)   -> cos 0.227981612, maxabs 8.180e+02 vs it

The only difference between those two runs is the GEMM backend line in `H3: PATHS`.
Both are "self-consistent": v10 reproduces v10 bit-for-bit across four full runs —
which is why the v10 adoption note could honestly say "BIT-IDENTICAL" while the
backend was wrong. A gate that compares a path with itself cannot fail.

DECIDE: **VERIFIED — coopmat_v10 is the problem child on TU104.** The tiled
register-stacked GEMM is the correct path on Turing. Next: `_b44` with the guard,
expect cos 1.000000000 against a26.

## Rules extracted for this project

1. **Architecture-gate every tensor-core path.** On Turing, the tiled
   register-stacked GEMM is the default; `H3_COOPMAT_TURING=1` is the only way back.
2. **Never accept a parity gate that cannot fail.** Comparing a path against itself,
   or against a reference produced by the same path, is not a gate. The reference
   must come from a different implementation of the same math.
3. **When a vendor says "no workaround", read the next sentence.** The workaround is
   usually "stop emitting that instruction", which is an architecture decision we own.
4. **A miscompile that passes the self-test is the default assumption on unknown
   hardware.** The self-test exercises the kernel with synthetic shapes; the model
   exercises it with the real shapes, real padding and real data. They are different
   experiments.
5. **Speed claims are only admissible after the number is right** — and the tiled
   path's 2× cost is the honest price of correctness on this card until a verified
   coopmat variant exists.

## Not doing

- Not disabling all of Vulkan for Turing (attention already runs on CUDA flash).
- Not shipping a "fast mode" that is silently wrong; the override is explicit and
  logged by name at startup.
- Not treating a26 as gospel beyond what it is: the output of the tiled path, which
  is the path that was verified against the Python reference in November.
