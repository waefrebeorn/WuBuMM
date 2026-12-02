# v7 works in the engine. The hang is the host readback that follows it.

## Measured, with fence waits

    GEMM16 T1 widen A elems=26055680 (reading CUDA-exported attn buf)
    GEMM16 T2 widen A RETIRED
    GEMM16 T3 widen W done, dispatching 42x29 | bytes A=52297728 W=77070336 C=78446592
    GEMM16 push M=3635 N=5376 K=7168 (IH=7168 tokens=3635 H=5376)
    GEMM16 T4b GEMM RETIRED          <- the GEMM retires
    GEMM16 T4 dispatch returned
    After out_proj: never printed
    after_out_proj=0

Push constants arrive correct (M=3635, N=5376, K=7168), the widened operands are in place, and the v7 GEMM
**retires under a forced fence**. So the kernel works in the engine, not just in the bench - nine hypotheses were
wrong, and only a fence proved it.

## Where the hang actually is

Immediately after the GEMM the block does:

    if (do_debug) {
        wubumm_vk_buf_download(vk, gpu_o, dbg, x_bytes);     /* <- blocks here */
        ... fprintf("After out_proj: ...");                  /* never runs */
    }

`x_bytes` = tokens*H*4 = 78,167,040 and `gpu_o->size` = 78,446,592, so the copy itself is in range. The device
reports **"VK-QUEUES: family 0 reports 16, requested 2 (copy queue separate)"** - the download runs on a *separate
copy queue* against a buffer the compute queue just wrote. A missing ownership transfer or semaphore between the two
queues after that write would stall the copy forever, which matches a hang strictly after a retiring GEMM.

## Why the default path never showed it

Shader 33 writes `gpu_o` via the same path, so either its dispatch leaves the buffer in a state the download's
synchronisation expects, or the difference is timing-dependent and v7's much larger tile shifts it. Either way this
is now a synchronisation question about `buf_download`, not a kernel question - and it is measurable by fencing
inside the download.

## Next

1. Print before and after `wubumm_vk_buf_download`, and fence inside it around the copy submit to see whether the
   copy or the wait is the blocker.
2. Confirm whether `gpu_o` carries `VK_SHARING_MODE_CONCURRENT` or needs an explicit acquire from the compute queue.
3. Only then decide if v7 needs anything at all - it may already be correct.

## Status

v7: numerically exact standalone at 128x128x16, 3712x5376x7168 and 3635x5376x7168 (the engine's exact dimension),
and it retires inside the engine. Default path byte-identical at `a2f7fd129f165975995d1b5f907e9b4e` throughout.
