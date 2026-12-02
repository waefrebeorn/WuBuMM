# CORRECTION: the f16 tensor-core FFN is ON - e2fabb0's headline was wrong

`e2fabb0` claimed "H3_VK_F16=1 is a no-op: the tensor-core GEMM never executes" and "no f16 or tensor-core shader
in the 97 dispatches". **That is false.** The run's own startup lines, which my grep did not match because it only
searched for two fallback strings:

    VK: tensor-core GEMM (f32_to_f16=57, khr=58, nv=73)
    TEXT_BF16: ON (bf16 weights in matmul)
    H3: f16 tensor-core FFN ON (pad_rows=3648, f16 weights in VRAM, 441 MB)
    H3: GPU widen ON (F16 scratch 735 MB)

So on this INT8 checkpoint the tensor-core path **is** active: it pads rows to 3,648, holds **441 MB of f16 weights
in VRAM**, and allocates a **735 MB F16 scratch** for the widen. The mechanism I invented - "the f16 kernel expects
f16 and gets int8, so it is never dispatched" - does not exist. It dequantises and pads.

## What is actually true, and is still a real finding

With the f16 FFN explicitly on, the T=32 block costs **912.68 / 912.27 ms**, against **904.37 / 904.47 ms** in the
earlier T=32 run. **The tensor-core FFN buys no measurable time at this geometry**, while costing 441 MB + 735 MB
= **1,176 MB of VRAM**.

And `gemm_tiled_shader` remains **96.1% of profiled GPU time** with 23 dispatches over 3 blocks. The CM/khr/nv
kernels (ids 57/58/73) **do not appear in the VKPROF table at all** - which now means something different from what
I claimed: **the cooperative-matrix path is not VKPROF-instrumented**, so its cost is either folded into the block
compute or invisible to the ledger. It is not absent; it is unmeasured.

## The lesson, which is the reusable part

I concluded a feature was absent because no *error* was printed and no *row* appeared in a profiler that was never
built to cover it. Absence of a diagnostic is not evidence of absence. The startup banner states what is on; read it
before claiming anything is off.

## Revised position

- f16 tensor-core FFN: **ON**, 441 MB weights + 735 MB scratch, **no speedup measured at T=32**.
- The remaining question is not "is it reachable" but "**why does it not reduce the block time**" - candidates:
  the pad_rows=3648 padding overhead at small M, the 735 MB widen scratch displacing other resident data, or the
  FFN not being the dominant GEMM at this geometry.
- Memory plan unchanged and still correct: f16 **slots** (verified, `b5bd8fd`) would remove the 1,540 MB F32 dequant
  regardless of whether the CM kernel is fast, because the dequant's F32 destination is what spills at M=9,309.
