# The DMA window: never allocate M-sized transients at all

User's instruction: "you can dance what's in gpu and ram with dma faster than holding, it's the same Wii virtual
console caching principle just dma sys ram."

That is the correct architectural response to the measured collapse, and it is better than what I was about to
build, because it removes the cause instead of shrinking it.

## What was wrong

The block allocates its transients **sized by M**:

    x_bytes  = total_tokens * H * 4          9309 * 5376 * 4 = 200 MB
    fc1 out  = total_tokens * FD * 4         9309 * 14336 * 4 = 534 MB
    and x, x_staging, rms_out, res, temp  = 200 MB each

At M=9,309 that is ~1.5 GB of transients against 408 MiB free, so buffers land in WDDM-managed host memory and the
GEMM becomes PCIe-bound: **0.40 TFLOP/s, measured**. At M=3,991 the same code gets **3.06 TFLOP/s**, because the
buffers fit. Nothing about the kernel changes between those two points - only whether its operands are resident.

## The fix, in the Wii VC idiom

1. **Expand once** - already done: the 19.55 GB INT8 checkpoint resident in committed RAM (7.6 s), weights
   streamed into a staged ring at 10.86 GB/s memcpy / 13.12 GB/s copy-engine, 32 ms per block.
2. **Never size a buffer by M.** Allocate one fixed working set - e.g. **2,048 rows**: x 2048*5376*4 = 44 MB,
   fc1 out 2048*14336*4 = 117 MB, five such buffers = ~380 MB total, permanently resident, never reallocated.
3. **Dance the tiles through it**: for each M-window, `vkCmdCopyBuffer` the rows in from the resident image /
   host ring, run the GEMM for that window, `vkCmdCopyBuffer` the result out. The copy engine is the DMA
   controller; the host never touches the pixels. Two windows in flight, so transfer overlaps compute - the same
   double-buffer that already works for the weight ring.

Because a window is a fixed size, the GEMM's M is always 2,048 - the point on the curve where this shader
delivers its best measured rate - and VRAM use is flat regardless of duration or resolution. **Duration and
resolution stop being constrained by 8 GB at all.** That is the Wii VC property exactly: the cartridge is bigger
than the console's memory, and it does not matter.

## Where this meets attention (the one constraint)

Chunking M is free for every linear layer. It is **not** free for attention, which needs all tokens in the
window to be visible at once. So:

- attention must either stay inside a window whose M already fits (that is what temporal windows give us:
  T=17 at 1312x736 with 2x2 spatial tiles is M ~ 4k), or
- be a genuinely local/windowed attention, in which case M-chunking is valid for it too.

Either way the engine stops needing an M-sized allocation anywhere, and the 408 MiB wall disappears.

## The two numbers this has to hit

- **1,024-2,048 row windows** to stay at or above the measured 3.06 TFLOP/s knee.
- **>= 42.9 TFLOP/s** to beat the reference's 165 s for 15 s at 0.966 Mpix (60% of this card's fp16 tensor peak;
  3.06 TFLOP/s is 4% of it, so the kernel - not the memory plan - is the remaining lever once the DMA window
  lands).

## Order of work

1. Fixed-size DMA window for the M-sized transients (removes the collapse; makes VRAM flat in M).
2. Re-measure the T=82 ledger: GEMM should go 0.40 -> ~3.0 TFLOP/s with the 534 MB buffer gone.
3. Tensor-core GEMM (fp16 HMMA or INT8 DP4A - Turing's INT8 dot-product path) toward 42.9 TFLOP/s.
4. Temporal windows + spatial tiles for the 15 s / 0.966 Mpix standard.
