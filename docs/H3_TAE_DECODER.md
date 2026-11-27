# TAE-H3 decoder — exact topology from the checkpoint header

Source: `C:/AI_NVMe/models/taeh3.safetensors` — 22.7 MB, 128 tensors, all F16.
This file is the reason the 36-block transformer VAE does not need to be made fast: it
replaces it. Numbers below are read from the file's own header, not inferred.

## Why this matters

| | transformer VAE (`src/wubumm_h3_vae.c`) | TAE (`taeh3.safetensors`) |
|---|---|---|
| structure | 36 transformer blocks, O(seq^2) attention | 3 upsampling stages, 3x3 convs only |
| parameters | ~3.0 G f32 = **12.08 GB** resident | **9.86 M f16 = 19.7 MB** |
| FLOPs (944 tokens) | **5.96 TFLOP** | no quadratic term; convs only |
| on this CPU | **100-400 s** scalar f32 | seconds, not minutes |
| in the checkpoint | **absent** (0 decoder.* keys) | present, standalone file |

The checkpoint holds 1082 tensors and not one of them is a decoder or VAE tensor, so the
pipeline as built emits latents and never pixels. TAE is the only decodable path on this box.

## Decoder tensors

| tensor | dtype | shape | params |
|---|---|---|---|
| `decoder.1.bias` | F16 | 256 | 0.3K |
| `decoder.1.weight` | F16 | 256x24x3x3 | 55.3K |
| `decoder.3.conv.0.bias` | F16 | 256 | 0.3K |
| `decoder.3.conv.0.weight` | F16 | 256x512x3x3 | 1179.6K |
| `decoder.3.conv.2.bias` | F16 | 256 | 0.3K |
| `decoder.3.conv.2.weight` | F16 | 256x256x3x3 | 589.8K |
| `decoder.3.conv.4.bias` | F16 | 256 | 0.3K |
| `decoder.3.conv.4.weight` | F16 | 256x256x3x3 | 589.8K |
| `decoder.4.conv.0.bias` | F16 | 256 | 0.3K |
| `decoder.4.conv.0.weight` | F16 | 256x512x3x3 | 1179.6K |
| `decoder.4.conv.2.bias` | F16 | 256 | 0.3K |
| `decoder.4.conv.2.weight` | F16 | 256x256x3x3 | 589.8K |
| `decoder.4.conv.4.bias` | F16 | 256 | 0.3K |
| `decoder.4.conv.4.weight` | F16 | 256x256x3x3 | 589.8K |
| `decoder.5.conv.0.bias` | F16 | 256 | 0.3K |
| `decoder.5.conv.0.weight` | F16 | 256x512x3x3 | 1179.6K |
| `decoder.5.conv.2.bias` | F16 | 256 | 0.3K |
| `decoder.5.conv.2.weight` | F16 | 256x256x3x3 | 589.8K |
| `decoder.5.conv.4.bias` | F16 | 256 | 0.3K |
| `decoder.5.conv.4.weight` | F16 | 256x256x3x3 | 589.8K |
| `decoder.7.conv.weight` | F16 | 256x256x1x1 | 65.5K |
| `decoder.8.weight` | F16 | 128x256x3x3 | 294.9K |
| `decoder.9.conv.0.bias` | F16 | 128 | 0.1K |
| `decoder.9.conv.0.weight` | F16 | 128x256x3x3 | 294.9K |
| `decoder.9.conv.2.bias` | F16 | 128 | 0.1K |
| `decoder.9.conv.2.weight` | F16 | 128x128x3x3 | 147.5K |
| `decoder.9.conv.4.bias` | F16 | 128 | 0.1K |
| `decoder.9.conv.4.weight` | F16 | 128x128x3x3 | 147.5K |
| `decoder.10.conv.0.bias` | F16 | 128 | 0.1K |
| `decoder.10.conv.0.weight` | F16 | 128x256x3x3 | 294.9K |
| `decoder.10.conv.2.bias` | F16 | 128 | 0.1K |
| `decoder.10.conv.2.weight` | F16 | 128x128x3x3 | 147.5K |
| `decoder.10.conv.4.bias` | F16 | 128 | 0.1K |
| `decoder.10.conv.4.weight` | F16 | 128x128x3x3 | 147.5K |
| `decoder.11.conv.0.bias` | F16 | 128 | 0.1K |
| `decoder.11.conv.0.weight` | F16 | 128x256x3x3 | 294.9K |
| `decoder.11.conv.2.bias` | F16 | 128 | 0.1K |
| `decoder.11.conv.2.weight` | F16 | 128x128x3x3 | 147.5K |
| `decoder.11.conv.4.bias` | F16 | 128 | 0.1K |
| `decoder.11.conv.4.weight` | F16 | 128x128x3x3 | 147.5K |
| `decoder.13.conv.weight` | F16 | 256x128x1x1 | 32.8K |
| `decoder.14.weight` | F16 | 64x128x3x3 | 73.7K |
| `decoder.15.conv.0.bias` | F16 | 64 | 0.1K |
| `decoder.15.conv.0.weight` | F16 | 64x128x3x3 | 73.7K |
| `decoder.15.conv.2.bias` | F16 | 64 | 0.1K |
| `decoder.15.conv.2.weight` | F16 | 64x64x3x3 | 36.9K |
| `decoder.15.conv.4.bias` | F16 | 64 | 0.1K |
| `decoder.15.conv.4.weight` | F16 | 64x64x3x3 | 36.9K |
| `decoder.16.conv.0.bias` | F16 | 64 | 0.1K |
| `decoder.16.conv.0.weight` | F16 | 64x128x3x3 | 73.7K |
| `decoder.16.conv.2.bias` | F16 | 64 | 0.1K |
| `decoder.16.conv.2.weight` | F16 | 64x64x3x3 | 36.9K |
| `decoder.16.conv.4.bias` | F16 | 64 | 0.1K |
| `decoder.16.conv.4.weight` | F16 | 64x64x3x3 | 36.9K |
| `decoder.17.conv.0.bias` | F16 | 64 | 0.1K |
| `decoder.17.conv.0.weight` | F16 | 64x128x3x3 | 73.7K |
| `decoder.17.conv.2.bias` | F16 | 64 | 0.1K |
| `decoder.17.conv.2.weight` | F16 | 64x64x3x3 | 36.9K |
| `decoder.17.conv.4.bias` | F16 | 64 | 0.1K |
| `decoder.17.conv.4.weight` | F16 | 64x64x3x3 | 36.9K |
| `decoder.19.conv.weight` | F16 | 128x64x1x1 | 8.2K |
| `decoder.20.weight` | F16 | 64x64x3x3 | 36.9K |
| `decoder.22.bias` | F16 | 12 | 0.0K |
| `decoder.22.weight` | F16 | 12x64x3x3 | 6.9K |

**decoder total: 9.87 M params, 19.7 MB f16**

## Reading the topology

- `decoder.1` is 24 -> 256 at latent resolution: 24 is `VAE_LATENT` in the existing C11 decoder,
  so the latent format is shared and no re-plumbing is needed to feed TAE.
- Stages 3/4/5, 9/10/11, 15/16/17 are three repeats each of a 3-conv block, with an upsampling
  step between the groups: **three 2x stages = 8x spatial**, the usual VAE ratio.
- `decoder.7`, `decoder.13`, `decoder.19` are 1x1 convs between groups (channel transitions).
- `decoder.22` outputs **12 channels**, i.e. 3 RGB x 4 latent-temporal, so the final conv packs
  several output frames per spatial position rather than decoding them separately.
- Channel ladder: 24 -> 256 -> (x3) -> 256 -> 128 -> (x3) -> 256 -> 64 -> (x3) -> 128 -> 64 -> 12.

## Implementation notes

- 3x3 convs with padding 1, followed by an activation; the 1x1 convs are pure channel mixes.
- No attention, no RoPE, no norm over a sequence: this is a conv net and therefore tileable
  in space, which is what makes it safe on 8 GB.
- F16 weights with F32 accumulate is the same recipe as the FFN/VAE paths already built.
