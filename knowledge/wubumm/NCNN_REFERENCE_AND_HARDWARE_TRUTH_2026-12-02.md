# h3-ncnn-vulkan: the real reference implementation, the real gap, and what "beating 165 s" actually requires

Source: github.com/nihui/h3-ncnn-vulkan (nihui, creator of Tencent ncnn), README benchmark table, model
MiniMax-H3, **BF16** text encoder and DiT, FP32 vision and VAEs, Vulkan, no CUDA/PyTorch/Python/FFmpeg.

## The published benchmark

minimax-h3 text-to-video **832x480, 124 frames**, 14 GiB RAM budget, DiT transformer **2nd step, s/it**:

| implementation | RX9060XT | RTX3060 |
|---|---|---|
| stable-diffusion.cpp (vulkan) 20261127 | 83.81 | 375.59 |
| **h3-ncnn-vulkan 20261201** | **51.15** | **101.46** |

And the commit at HEAD: **"Tile DiT FFN, AdaLN and attention with full sequence context (#16)"** - tiled FFN and
AdaLN, attention keeping full sequence context. That is the DMA window I designed two hours ago, already shipped
by somebody else, which is a good sign for the design and a bad sign for the schedule.

## Normalised against ours

    ours, T=82   277 x 448 x 256 = 31.8 Mpx-frames in 953.9 s/step -> 30.03 s per Mpx-frame
    ncnn, RTX3060 124 x 832 x 480 = 49.5 Mpx-frames in 101.5 s/step ->  2.05 s per Mpx-frame

**We are 14.7x slower per unit of work**, against a card that is *slower* than a 2080 SUPER. At ncnn's rate our
T=82 step would take **65 s instead of 954 s**.

That is the real, reachable target: **ncnn parity, i.e. ~2.0 s per Mpx-frame.** Not 165 s.

## And what "beat the reference" actually needs

At ncnn's measured rate, the standard output (15.08 s, 362 frames, 0.966 Mpix, 2 steps) costs

    350 Mpx-frames x 2 steps x 2.05 s = 1,433 s = 24 minutes

on RTX-3060-class hardware. The pi-H3 figure of 165 s for the same output therefore implies **4.24 Mpx-frame/s**,
which is **8.7x the 3060's rate** - i.e. RTX-4090/5090-class hardware, not a 2080 SUPER.

So: **beating 165 s on this GPU is not a software problem and will not be solved by any optimisation we write.**
The honest targets, in order, are

1. **ncnn parity**: 2.0 s per Mpx-frame - a **14.7x** improvement on today, and reachable because the reference is
   also a Vulkan implementation with tiled FFN/AdaLN and streamed weights.
2. **The 15 s standard on this card**: ~24 minutes, windowed.
3. **Beat 165 s**: requires 4090-class silicon; state it as a hardware fact, not an engineering one.

## What ncnn does that we do not

- **BF16 weights and activations**, not F32 storage with INT8 dequant. No dequant pass, half the bytes of F32,
  and the tensor cores consume BF16 natively.
- **Weight streaming from SSD**: 128 GB of weights, **3 GB VRAM**, 1.6 GB system RAM for a 5 s 640x352 clip.
  Their SSD is the model, exactly the Wii-VC principle.
- **Tiled FFN and AdaLN with full-context attention** - the M-tiled compute with the only M-global operation left
  global.
- **`rough-mode` 0-3**: 25.50 / 23.54 / 22.53 / 19.43 s/it on RX9060XT, a graded quality/speed ladder rather than
  one setting.

## Consequence for our plan

Everything measured today still applies - the GEMM at 0.30 TFLOP/s when starved, the 1,540 MB F32 dequant, the
M-sized transients - and the fixes are the same. But the *target* is now set by a working open implementation one
directory over, and it is 2.0 s/Mpx-frame, not a stopwatch race against a 4090.
