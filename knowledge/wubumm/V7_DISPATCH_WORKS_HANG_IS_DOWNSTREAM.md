# v7 dispatch returns in the engine; the hang is downstream of out_proj

Instrumentation before each call, one T=32 3-block run:

    GEMM16 T1 widen A elems=26055680
    GEMM16 T2 widen A done
    GEMM16 T3 widen W done, dispatching 42x29
    GEMM16 T4 dispatch returned        <- and then nothing

## What this corrects

I twice reported that the run "hangs at the out_proj dispatch". **It does not.** Both widens complete and the v7
dispatch returns. My previous conclusion was an inference from the position of the last log line, not a measurement -
the same failure mode as reading a banner as proof of execution.

## What is now established

1. `gemm_tiled_v7_shader` is numerically exact at 128x128x16 (cos 1.000000000, worst rel 3.66e-06) and at the exact
   engine shape 3712x5376x7168 (cos 1.000000000, worst rel 5.8e-05).
2. It runs **inside the engine** at 42x29 tiles without hanging.
3. The 26.1M-element widen of the attention buffer and the 38.5M-element widen of the weight buffer both complete.

So shader, shape, bindings, allocation timing, offsets and the interop read are all cleared by measurement.

## Where the hang actually is

After out_proj the block still has the residual path and the block-end work before `TIMING block 1` can print. The
next probe belongs there: instrument the tail of the block (residual add, any queue wait, the block-end flush) and
the log will name the call that never returns.

A likely mechanism worth testing rather than assuming: the v7 dispatch's completion is signalled on a fence the
engine consumes later, so a *subsequent* wait may be the thing blocking - i.e. the work was queued, the fence was
taken, and the next sync waits on a signal that was already consumed. That would explain a hang strictly after a
returning dispatch.

## Unchanged

Default path still produces `a2f7fd129f165975995d1b5f907e9b4e` at T=32. v7 remains opt-in via `H3_GEMM_KERNEL`.
