# TAE-H3 decoder — verified topology and cost model

Two different files called `taeh3` exist on this box and they are **not** the same architecture.
This page records which one works, what it costs, and why the answer differs from the
transformer VAE in a way that matters for an 8 GB card.

## The two files

| | `C:/AI_NVMe/models/taeh3.safetensors` | `build/taeh3_kijai.safetensors` |
|---|---|---|
| size | 22.7 MB | **9.79 MB** |
| key layout | `decoder.N.*` | bare `N.*` |
| first conv | 24 -> 256 | 24 -> **96** |
| blocks | `512 -> 256`, **no skip weight** | `96 -> 96`, **identity skip** |
| upsample stages | 3 (8x) | **4 (16x)** |
| output channels | 12 | **3 (RGB)** |
| chains under the reference builder | **NO** — blocks want 512 in, 256 arrives | **YES** |

The local 22.7 MB file does not chain: its blocks 3/4/5 expect 512 input channels while the
preceding layer emits 256, and it has no `skip` tensors, so it cannot be a plain TAESD-style
block. It is a different variant (probably one that consumes encoder-side features, which is
why `encoder.*` tensors are present too). Do not build a decoder for it.

The Kijai file is the one the reference (`h3_tae.py`, following ComfyUI's TAESD blocks) builds,
and its channel chain is consistent end to end.

## Verified module sequence (Kijai file)

Reference semantics, all confirmed against `h3_tae.py`:

- index 0 (absent) -> `Clamp` = `tanh(x / 3) * 3`
- index 2 (absent) -> `ReLU`
- other absent indices -> `Upsample(scale_factor=2)`, nearest
- an index with `conv.0.weight` is a `_Block`:
  `ReLU( conv3x3 -> ReLU -> conv3x3 -> ReLU -> conv3x3  +  skip(x) )`,
  where skip is `Identity` when channels match and a 1x1 conv otherwise
- an index with only `weight` is a plain conv3x3 (padding 1)

| idx | module | channels | scale |
|---|---|---|---|
| 0 | Clamp tanh(x/3)*3 | 24 | 1x |
| 1 | Conv 3x3 24->96 | 96 | 1x |
| 2 | ReLU | 96 | 1x |
| 3,4,5 | Block 96->96 (identity skip) | 96 | 1x |
| 6 | Upsample x2 | 96 | 2x |
| 7 | Conv 3x3 96->96 | 96 | 2x |
| 8,9,10 | Block 96->96 | 96 | 2x |
| 11 | Upsample x2 | 96 | 4x |
| 12 | Conv 3x3 96->96 | 96 | 4x |
| 13 | Block 96->64 (1x1 skip) | 64 | 4x |
| 14,15 | Block 64->64 | 64 | 4x |
| 16 | Upsample x2 | 64 | 8x |
| 17 | Conv 3x3 64->64 | 64 | 8x |
| 18,19 | Block 64->64 | 64 | 8x |
| 20 | Upsample x2 | 64 | 16x |
| 21 | Conv 3x3 64->64 | 64 | 16x |
| 22 | Block 64->64 | 64 | 16x |
| 23 | Conv 3x3 64->3 | 3 | 16x |

Four upsamples = **16x spatial**, matching H3's spatial compression ratio. Each latent frame is
decoded independently: there is **no temporal mixing** in this decoder, which is why it previews
a frame at a time.

## Cost model

Area-normalised over the whole stack: **1,008,583 MAC per output pixel** (~2 MFLOP/pixel).

| output | pixels | per frame | 76 frames |
|---|---|---|---|
| 384x384 | 0.15 MP | 297 GFLOP | 22.6 TFLOP |
| 512x512 | 0.26 MP | 529 GFLOP | 40.2 TFLOP |
| 768x768 | 0.59 MP | 1.19 TFLOP | 90.4 TFLOP |

On CPU at 30 GFLOPS that is **39.7 s per 768x768 frame, ~50 minutes per 76-frame clip** — TAE
on CPU is not a win at all.

## Why this inverts the transformer VAE

| | 36-block transformer VAE | TAE |
|---|---|---|
| FLOPs, whole clip | **5.96 TFLOP** | **90.4 TFLOP** (76 x 768x768) |
| weights | 12.08 GB | **9.79 MB** |
| bottleneck | weights (memory) | compute |
| CPU | 100-400 s | ~3000 s |
| 8 GB GPU | must stream 12 GB | fits entirely |

TAE does **15x more arithmetic** than the transformer VAE and wins anyway, because the
transformer spends its life waiting on 12 GB of weights while TAE's 9.8 MB stays resident.
On an 8 GB card that flips the whole question: the transformer VAE cannot fit, and TAE can
decode in sub-second bursts.

So: TAE is the **GPU** answer, not the CPU answer, and its cost is small enough to run as
short bursts inside the sharing protocol.
