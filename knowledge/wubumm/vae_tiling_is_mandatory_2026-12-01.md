# The mosaic is solved: this VAE MUST be decoded in 256 px tiles

## The decisive experiment
Decoded the SAME latent (build/bench_f16.bin, 37x28x16 = 16576 rows) twice:

    reference (ComfyUI vae.decode, tools/comfy_vae_decode.py) -> 124 frames, mean 0.487 sd 0.458
        frame-0 smoothness 0.0649
    C11 (h3_vae_gpu_v3.exe, full 37x28x16 sequence in one pass) -> 124 frames
        frame-0 smoothness 0.3868
    cos after standardisation: 0.195655

So the LATENT IS FINE and the C11 decoder is wrong. The 16-pixel mosaic is our bug.

## Why: the reference does not decode the full sequence at once
Forward hooks on the reference, same input, report the ACTUAL shapes reaching each stage:

    post_quant : (1, 24, 7, 16, 16)   rms 0.4375
    block0     : (1, 1797, 2048)      rms 0.0369
    block35    : (1, 1797, 2048)      rms 0.4854
    norm_out   : (1, 1797, 2048)      rms 0.5928
    proj_out   : (1, 1797, 3072)      rms 2.2345

1797 = 7*16*16 + 5 (the reg/cls suffix), for an input of 37*28*16. The reference is decoding
**7 latent frames by 16x16 spatial tokens = 256x256 px**, i.e. it tiles, even though we handed it the
whole 448x256 latent. 256 px / 16 px-per-token = 16 tokens per axis, which is exactly the released
configuration named in leejet/stable-diffusion.cpp issue #2310: "MiniMax-H3: decoding with VAE tiles
larger than 256 px leaves a 16 px block grid -- the decoder's RoPE positions are normalized to the tile,
(2*(i+0.5)/N - 1), where N is the tile size in latent tokens; the model was released with 256 px tiles
(N = 16)".

Our normalisation (h3_vae_gpu_v3.c compute_rope, lines 82-84: 2*(i+0.5)/lt, /lh, /lw) divides by the
FULL grid (37,28,16). At N=28 the token spacing is wrong, so every 16x16 patch boundary gets an
inconsistency -- the mosaic, exactly as the issue describes. ComfyUI's create_token_ids agrees with the
tile reading: coords/dim_size where dim_size is the size the model is actually fed (16), not our 28.

## What this means
1. The C11 decoder is not subtly wrong; it is being asked to do an operation the model does not support.
   Any full-sequence decode is invalid regardless of how many blocks we run.
2. This is why the assembler refused "T=37 needs 7 chunks; handles T<=7": the chunking is not optional
   bookkeeping, it is part of the model's definition.
3. The fix is to decode per tile: temporal chunks of 7 latent frames, spatial tiles of 16x16 tokens, each
   tile carrying its own 5-token suffix, RoPE normalised by the TILE size, then stitch with the overlap
   the temporal plan already describes.
4. Cost follows from the tile size, not the frame count: a 256x256 tile is 1797 tokens vs 16581 for the
   whole clip, so per tile the decoder is ~9x cheaper, and 36 blocks at the measured 279 GFLOPS becomes
   tractable before any kernel work.

## Verified with real numbers, this session
    normalise      max|d| 0.000e+00
    post_quant     cos 0.99999994
    unpatchify     cos 1.000000000 (max|d| 0.000e+00, manifest-driven)
    full-sequence decode   WRONG BY CONSTRUCTION (mosaic; cos 0.1957 vs reference)
