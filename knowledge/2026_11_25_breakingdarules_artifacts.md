# `breakingdarules/` — H3-derivative artifacts, kept and used deliberately

Location: `D:/models/h3/breakingdarules/` (outside the repo; nothing here is
committed).

The MiniMax H3 Community License excludes the US/EU/UK/KR from its Applicable
Territory (text saved at `build/h3_license.txt`). The owner directed that these
H3-derivative artifacts be acquired and used anyway, with the folder name
recording that decision, so there is no ambiguity later about what was known.

## Contents

| file | size | source | status |
|---|---|---|---|
| `mtvedit_h3_ref2va_v1.0.safetensors` | 0.42 GB | lovartai/MTVEdit-H3 | folds cleanly (see below) |
| `minimax_h3_ref2v_turbo_fusion_4step_v1.0_lite_r32_comfyui.safetensors` | 0.75 GB | lightx2v/Minimax-H3-Turbo-Fusion | 208/259 modules fold; AdaLN LoRA does not fit |
| `minimax_h3_mt_video_vae_int8_convrot.safetensors` | 2.81 GB | Kijai/MiniMax-H3-experimental | needs an int8/ConvRot path in the VAE decoder |

Not acquired: `lovartai/H3-VAE-MT` (4.85 GB video + 0.56 GB audio) — same
license, still available if the multi-turn VAE is needed.

## Folding results (`tools/merge_lora.py`)

MTVEdit-H3, against `D:/models/h3/minimax_h3_pi2step_f16.safetensors`:

    modules 250  mapped 250 into 150 base tensors  unmapped 0  shape-mismatch 0
    float64 control: worst rel 3.2e-08

It ships diffusers-style separate `attn.to_q/to_k/to_v` at rank 32 with no alpha;
our checkpoint stores a fused `attn.qkv_proj.weight [21504,5376]`. Each adapter is
folded into its own row block (q 0..7167, k 7168..14335, v 14336..21503), which
is exact even though the three A matrices differ — a single fused B@A would not
be.

Turbo Fusion 4-step lite_r32: 208 of 259 modules map; the other 51 are the
per-block `adaln_proj.linear` LoRA, which expects `in=2688` while this
checkpoint's AdaLN projection takes `in=8` (TE=8). That is a real architectural
difference between the two H3 builds, not a tool bug: the adapter cannot apply to
this base.

## Caveats that decide whether a fold is *useful*

1. **ref2va vs fl2va.** MTVEdit and Turbo Fusion are Ref2VA adapters; the local
   base (`minimax_h3_pi2step_f16`) is the fl2va lineage. The fold is
   mathematically valid and the engine will load it, but the adapter was trained
   for a different workflow (reference image/video conditioning). Do not read a
   quality result off an fl2va run of a ref2va adapter.
2. **AdaLN width.** See above: 8 vs 2688.
3. **int8 VAE.** `src/wubumm_h3_vae.c` has no ConvRot/int8 loading path at all
   (grep for `convrot` returns nothing there), while `src/wubumm_convrot.c`
   already implements the rotation used by the DiT. Supporting Kijai's int8 VAE
   means wiring that rotation into the VAE loader plus per-row `weight_scale`
   dequant — a code change, not a download.

## End-to-end check: the folded checkpoint runs

`pi2step_f16_mtvedit.safetensors` — same byte size as the base
(40,245,865,760), header and all tensors present.

Engine, one block, same seed/flags:

    ./build/h3vk2_pi_tiled.exe D:/models/h3/breakingdarules/pi2step_f16_mtvedit.safetensors 1 ...
    Step 1 done (step_size=0.9938)   exit=0

Latent vs the unmerged base: **cos 0.99975146**, maxabs 16.93, rms 118.37 vs
119.42. The fold therefore changed the weights and the trajectory (it is not a
no-op), while one block at high noise only moves the latent slightly — expected.

Write throughput note: the fold took ~45 min for 40 GB because the tool
mmap-reads the base while writing a second 40 GB file on the same HDD (~13 MB/s).
Fix next time: hardlink the base to the output and rewrite only the touched
tensors, or stage on another spindle.
