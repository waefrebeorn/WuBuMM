# Every other call retires; the v7 GEMM dispatch itself never does

## Measured, with forced fence waits (not submission returns)

    GEMM16 T1 widen A elems=26055680 (reading CUDA-exported attn buf)
    GEMM16 T2 widen A RETIRED                     <- fence returned
    GEMM16 T3 widen W done, dispatching 42x29 | bytes A=52297728 W=77070336 C=78446592
    GEMM16 T4 dispatch returned
    After out_proj: never printed
    after_out_proj=0

Both widens now carry `wubumm_vk_queue_wait` immediately after them and **both retire**. So the CUDA-exported
attention read, the 26.1M-element widen and the 38.5M-element weight widen are all cleared by fence, not by
inference. By elimination the **v7 GEMM dispatch is the call that never retires.**

## Everything cleared, by measurement

| # | hypothesis | result |
|---|---|---|
| 1 | shader wrong at small size | bench 128x128x16: cos 1.000000000 |
| 2 | shader wrong at engine shape | bench 3712x5376x7168: cos 1.000000000 |
| 3 | partial M tile (engine uses 3635) | bench 3635x5376x7168: cos 1.000000000, GATE PASS |
| 4 | scratch over maxStorageBufferRange | dedicated 77 MB buffer, offset_B=0: still hangs |
| 5 | alloc mid-record deadlock | moved to startup: still hangs |
| 6 | buffers too small | sizes printed: all sufficient |
| 7 | offsets in wrong units | g_out_src = sc_elem (elements): correct |
| 8 | widen reading CUDA-exported memory | forced fence: RETIRED |

## The one mechanism that fits

A kernel that is submitted and never retires, while being **numerically exact and terminating standalone at the same
shape**, behaves exactly like a **loop bound read from a wrong push constant**. v7's outer loop is

    for (uint k_tile = 0; k_tile < K; k_tile += BK)

with `K = params[2]`. If `params[2]` arrives as garbage (a huge value rather than 7168), the loop runs for an
astronomically long time: no fault, no error, no retirement. That is precisely the observed signature, and the
recorded hazard for this engine - "register_shader push_size must equal .slang param count (silent zeros)" - is the
same class of defect one step further along.

The bench passes `K` as a compile-time 7168 through the identical `wubumm_vk_dispatch(vk, sid, bufs, 3, push, 6, ...)`
path, and works. The engine passes it through `pf[]` in an expression:

    uint32_t pf[] = {(uint32_t)total_tokens, (uint32_t)H, (uint32_t)IH, 0u, 0u, 0u};

## Next, one run

Print `pf[2]` immediately before the dispatch and compare with `IH`:

    fprintf(stderr, "GEMM16 push M=%u N=%u K=%u (IH=%u)\n", pf[0], pf[1], pf[2], (uint32_t)IH);

If `K` is not 7168 the bug is found and the fix is in the call, not the kernel. If `K` is correct then the push
constant is being delivered wrong for this pipeline and the next test is a 1x1 grid in-engine to separate
workload-size effects from descriptor/state effects.

## Unchanged

Default path byte-identical at `a2f7fd129f165975995d1b5f907e9b4e`. v7 remains opt-in via `H3_GEMM_KERNEL`.
