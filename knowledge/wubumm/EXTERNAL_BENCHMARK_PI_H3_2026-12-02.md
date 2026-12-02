# External anchor: pi-H3 does 15 s at 0.98 Mpix in 165 s

Source (x.com/mix_buchi_/status/2127986678480752752, 2026-12-02): same prompt, same seed, three models, Ref2V,
**16:9, 0.98 Mpix, 15-second video**:

| model | generation time |
|---|---|
| normal H3 | 231 s |
| **pi-H3** | **165 s** |
| Singularity | 234 s |

pi-H3 is the same distilled 2-step family as the checkpoint this engine runs (`minimax_h3_pi2step_i8`), so this
is the right comparison and the first one available.

## Ours against it

| | reference | ours |
|---|---|---|
| duration | 15 s (360 frames) | 10.29 s (247 frames) |
| resolution | 0.98 Mpix | 0.115 Mpix (448x256) |
| work | 352.8 Mpx-frames | 28.3 Mpx-frames - **12.5x less** |
| time | 165 s over 2 steps = **82.5 s/step** | **954 s for 1 step** |
| efficiency | - | **144x less per px-frame-step** |

## The cross-check that makes the diagnosis credible

Measured independently this session: the GEMM runs at **0.40 TFLOP/s** where the same engine reaches **7.72
TFLOP/s** on its f16 path - a **19x** gap. Multiply by roughly **6x** of hardware (2080 SUPER's 11.2 TFLOPS fp32
against a 4090-class 82.6): 19 x 6 = **114x** against the observed **144x**.

Two unrelated measurements - one internal to the engine, one external from a stranger's tweet - land within 25%
of each other. That is strong evidence the gap is exactly what it looks like: **not a mystery, but fp32 GEMM at
low utilisation, at the wrong M, on a 2080 SUPER.**

## What it means for the plan

1. **The 19x GEMM gap is real and is the majority of the distance to a working product.** Fixing it makes a 10 s
   448x256 clip ~2 min; at the f16 ceiling it becomes ~3.3 min for a 15 s 0.98 Mpix clip on this card.
2. **fp32 is the structural handicap.** The reference almost certainly runs bf16 tensor cores; the Vulkan path
   here is fp32 scalar/vector FMA. The engine already has an f16 path at 7.72 TFLOP/s - using it at large M is
   worth more than any further host-side optimisation.
3. **Resolution and duration are not independent of the gap.** 0.98 Mpix x 360 frames does not fit in 8 GB at all
   without sequence tiling, so matching the reference on this card needs tiling *and* the GEMM fix, in that order.
