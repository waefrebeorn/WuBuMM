# v7 hangs in the engine and survives four fixes; what is now ruled out by measurement

## Cleared by standalone measurement (not inference)

| hypothesis | test | result |
|---|---|---|
| shader bug at small size | `GEMM_V7=1 bench 128 128 16` | **cos 1.000000000, worst rel 3.66e-06, GATE PASS** |
| shader bug at real size | `GEMM_V7=1 bench 3712 5376 7168` | **cos 1.000000000, worst rel 5.8e-05, GATE PASS** |
| binding a ~770 MB scratch exceeds maxStorageBufferRange | gave out_proj a **dedicated 77 MB f16 buffer**, `offset_B = 0` | **still hangs** |
| buffer created mid-record stalls on device idle | moved allocation to startup beside `x16` | **still hangs** |

Each engine attempt at T=32, 3 blocks, `H3_GEMM_KERNEL=gemm_tiled_v7_shader`:

    ... After attention: first 100 vals range=[-1.6177, 1.9189]
    <no GEMM16 line, no TIMING block, no output file>

**The kernel is not the problem.** It is numerically exact and terminates at both the bench shape and the exact
engine shape, with dedicated buffers. The default path is untouched and still byte-identical at
`a2f7fd129f165975995d1b5f907e9b4e`.

## What actually remains different

The engine reaches the out_proj call **immediately after the CUDA-interop attention**, and the code I added does two
things shader 33 never does:

1. **`wubumm_vk_widen_f16(vk, x16, gpu_attn_buf, tokens*IH, 0, 0)`** - a compute dispatch *reading the
   CUDA-written attention buffer*, before the GEMM. Shader 33 reads that buffer directly as its A operand with
   whatever barrier the existing code already establishes; my widen is a new consumer of the same external memory
   at a different point in the recording.
2. **`wubumm_vk_widen_f16(vk, bo16, bo, H*IH, 0, 0)`** - 38.5M elements, the largest widen in the engine.

Neither has ever executed in this configuration. The hang sits somewhere in those two calls or in the dispatch that
follows them, and the absence of the post-dispatch print narrows it to "before the print returns".

## Next, without guessing

Move the print **before** the dispatch and add one before each widen. Three lines, one run, and the log says which
call never returns instead of me ranking suspects. That is the same discipline as the dispatch trace: make the code
report where it stopped rather than inferring it from an aggregate.

If it is the widen of `gpu_attn_buf`, the fix is to keep the existing interop barrier path and let the GEMM consume
the f32 buffer directly - i.e. do not introduce a new consumer of CUDA-written memory.
