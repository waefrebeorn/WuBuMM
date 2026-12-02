# IH arena landed; gemm_tiled_v7 hangs the device

## Build discipline fixed first

The two background results that arrived late were **stale attempts**, and one carried the real answer I had
misread: `run=139` is **SIGSEGV (128+11), a host crash**, not a device loss. The out-of-bounds widen segfaulted the
host process. I labelled that failure "device loss" twice before getting the mechanism right.

This build was captured properly - exit code, full error scan, fresh-binary timestamp - instead of grepping for
error text: **BUILD OK, 0 error lines, exe 1,192,448 bytes at 16:26:11.**

## The arena change took effect

With `x16` sized `pad_rows * IH` instead of `pad_rows * H`, the size guard **no longer fires**. That is positive
evidence the change is in the running binary: the guard is the same check that previously reported
`39223296 < 52111360`.

## What happens now

`H3_GEMM_KERNEL=gemm_tiled_v7_shader` at T=32, 3 blocks:

- log reaches line 562, `After attention: first 100 vals range=[-1.6177, 1.9189]`
- then **no further writes for over nine minutes** (last write 16:27:08)
- no `GEMM16` line, no `TIMING block`, no output file

A fallback would have printed the skip reason and continued on shader 33. It did not. So the dispatch is issued and
never completes: **a hung fence wait**, meaning the kernel faults or does not terminate.

## Geometry was checked, not assumed

| operand | index range | buffer bound |
|---|---|---|
| A read `grow*K + gk`, K=IH | `< tokens*IH` | arena `pad_rows*IH`, pad_rows >= tokens |
| B read `g_out_src + row*K` | `H*IH` from `g_out_src` | scratch_f16 holds the block's weights |
| C write `grow*N + gcol`, N=H | `< tokens*H` | `gpu_o` |

So the fault is not an obviously out-of-range index, and guessing at one is not diagnosis.

## Next: bisect the kernel, not the engine

A one-block harness in the `h3vk2_convrot_gpu_parity` pattern - M=128, N=128, K=16, CPU reference - separates the
two possibilities cleanly:

- **hangs on a 1-block dispatch** -> shader bug (barrier divergence, loop bound, groupshared footprint)
- **runs standalone but hangs in the engine** -> binding or push-size mismatch at the call site

Do not touch the default path while doing it: it still produces `a2f7fd129f165975995d1b5f907e9b4e` at T=32.
