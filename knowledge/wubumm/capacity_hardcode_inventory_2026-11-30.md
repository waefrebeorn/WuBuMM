# Capacity hardcode inventory (project-wide, vendored trees excluded)

Auditor: `tools/audit_capacity_limits.py` (`--tsv` writes a diffable row per hit).
Criteria it guards: all models must load / all media must make / all prompts must load /
all resolutions must load or scale load.

TOTAL: **647** hits in our own code.

| group | count |
|---|---|
| prompt: fixed array | 283 |
| model: tensor dim literal | 257 |
| prompt: MAX_* macro | 72 |
| prompt: len guard | 9 |
| capacity: magic size literal | 5 |
| media: resolution literal | 5 |
| prompt: truncation | 5 |
| media: W/H macro | 4 |
| media: frame ceiling | 4 |
| model: layer count | 2 |
| capacity: magic byte budget | 1 |

## Hot files

- `h3vk2_safetensors_v2.c` -- 43
- `h3_qwen3vl_textenc_gpu.c` -- 25
- `src\wubumm_qwen3vl_textenc.c` -- 21
- `src\wubumm_qwen3vl_4b_textenc.c` -- 21
- `h3vk2_staging_dit.c` -- 18
- `h3_qwen3vl_textenc_fast.c` -- 13
- `src\wubumm_h3_control.h` -- 12
- `tools\compare\c_kokoro_bert_st.c` -- 12
- `tools\h3_fread_pipeline.c` -- 11
- `h3vk2_video_conditioned.c` -- 10
- `src\wubumm_clipproj_textenc.c` -- 9
- `tools\wubumm_plan.c` -- 9

## Ones that produce a WRONG ARTIFACT instead of a failure

- `tools\music3_cfg_test.c:23` -- #define MAX_FRAMES 2600
- `tools\music3_generate.c:28` -- #define MAX_FRAMES 2600  /* ~30 seconds */
- `tools\music3_generate.c:105` -- if (max_frames > MAX_FRAMES) {
- `tools\music3_generate.c:109` -- max_frames, MAX_FRAMES);
- `tools\test_dav_full.c:13` -- if (frames > 0) {
- `tools\test_dav_isolate.c:40` -- if (frames > 0) {
- `tools\test_dav_simple.c:21` -- if (frames > 0) {
- `tools\test_dav_small.c:25` -- if (frames > 0) {
- `h3_qwen3vl_textenc_gpu.c:114` -- if (e) { int len = (int)(e - p); if (len > 255) len = 255; memcpy(cur->name, p, len); cur->name[len] = 0; }
- `h3vk2_safetensors_v2.c:975` -- if (seq_len > 0) {
- `h3vk2_safetensors_v2.c:1045` -- if (seq_len > 0) {
- `h3vk2_staging_dit.c:290` -- if (text_len > 0) {
- `h3vk2_video_conditioned.c:213` -- if (text_len > 0 && text_embeddings) {
- `legacy\h3vk2_safetensors.c:673` -- if (text_len > 0) {
- `src\wubumm_qwen3vl_4b_textenc.c:194` -- if (e) { int len = (int)(e - p); if (len > 255) len = 255; memcpy(cur->name, p, len); cur->name[len] = 0; }
- `src\wubumm_qwen3vl_textenc.c:84` -- if (e) { int len = (int)(e - p); if (len > 255) len = 255; memcpy(cur->name, p, len); cur->name[len] = 0; }
- `tools\e2e_music3.c:166` -- if (audio_len > 0) {
- `h3_qwen3vl_textenc_gpu.c:114` -- if (e) { int len = (int)(e - p); if (len > 255) len = 255; memcpy(cur->name, p, len); cur->name[len] = 0; }
- `h3vk2_safetensors_v2.c:384` -- if (text_len > total_tokens) text_len = total_tokens;
- `h3vk2_safetensors_v2.c:418` -- if (text_len > total_tokens) text_len = total_tokens;
- `src\wubumm_qwen3vl_4b_textenc.c:194` -- if (e) { int len = (int)(e - p); if (len > 255) len = 255; memcpy(cur->name, p, len); cur->name[len] = 0; }
- `src\wubumm_qwen3vl_textenc.c:84` -- if (e) { int len = (int)(e - p); if (len > 255) len = 255; memcpy(cur->name, p, len); cur->name[len] = 0; }

## Porting make_take.py: the seam nobody had drawn

`tools/h3_make_take.c` is the C11 replacement for `tools/make_take.py`. The parts that do not need a
tensor library are done and VERIFIED:

  * VAE header parsed natively: `latents_mean` / `latents_std` located and read (f16 or f32) with no
    JSON library, and the latent channel count taken from `mean.size` -- 24 here, but READ, not typed.
  * Geometry derived: `build/bench_f16.bin` -> 397824 patches = T 37 x 28 x 16 x 24 channels, and a
    latent that is not a whole number of patches is refused with the numbers rather than reshaped.
  * Denormalisation matches the Python reference EXACTLY: native `normalised rms 2.2075` vs numpy
    `2.2075` on the same file (mode-corrected f16->f32 conversion, no torch).

### The blocker, stated plainly
`build/h3_vae_frames_c11.exe` does NOT accept the T x H x W x C latent. Given the normalised patches it
reports:

    unexpected shape: tokens=1068213632 ch=1060605269 (expected 16576 x 3072)

`16576 x 3072` is the shape of the tensor AFTER `post_quant_conv`, i.e. the decoder's real input, and it
is an EXPECTED constant inside that tool -- a hardcode that also means it only ever works for one
geometry. So the C11 chain is missing exactly one stage between the latent and the VAE decoder:
`post_quant_conv` (plus, in the wrapper, temporal chunking).

Until that stage exists in C11, `make_take.py` cannot be deleted: its torch decode is doing
post_quant_conv + chunking, not just a matrix multiply. That is the port target, and it is now named.

## post_quant_conv implemented in C11 -- and the bug that cost an hour

`tools/h3_make_take.c` now applies post_quant_conv itself: it is `[24,24,1,1,1]`, so a 1x1x1 Conv3d
reduces to a per-token 24x24 matmul plus bias. Doing it in the driver makes the GPU decoder
(`src/h3_vae_gpu.c`, which has NO post_quant reference) correct without touching the kernel, and matches
the CPU path (`src/wubumm_h3_vae.c`, which does have it).

VERIFIED against numpy on `build/bench_f16.bin`:
    post-quant rms 0.194649  (numpy 0.194649)
    max|d| 2.384e-07         cos 0.999999940
The remaining 2.4e-7 is f32 accumulation order, not a logic difference.

### The bug: `long` is 32 bits on Windows
First attempt read the weights and produced w0 = -0.017136 where the real value is 0.007835 -- plausible
magnitudes, wrong numbers. The offsets were verified identical to numpy (off=5207736304, len=1152,
dtype=F16), so the read position was "correct" as printed... and `fseek(f, (long)(8+hlen+off), SEEK_SET)`
truncated 5.2e9 to a garbage position. `latents_mean` sits at offset 0, so normalisation read perfectly
and the mismatch looked like a maths bug in the conv.

RULE: on Windows every file offset needs `_fseeki64`/`_ftelli64`. `fseek`/`ftell` take 32-bit `long`, so
anything past 4 GB (2 GB signed) silently lands somewhere else and returns values that look like data.
Audit hit: `h3vk2_safetensors_v2.c:1031 long bytes = ftell(f_sz);` -- currently a small text-embed file,
so not live, but the same pattern on a checkpoint would be fatal for "all models must load".

## Native VAE decode runs, but the geometry is assumed (3136 = 7x16x28)

    h3_vae_gpu_v3.exe <vae> build/bench_f16.bin_pq.bin build/pq_dec36.bin 36
    Block 36/36: 2.491 s  (weights 47.6 ms, compute 2443.2 ms)
    Avg: 2.531 s/block      Done -> build/pq_dec36.bin

36 blocks in ~91 s, no crash, and the post-quantised input (verified cos 0.99999994 vs numpy) is consumed
correctly. So the C11 decoder WORKS.

What it does not do is honour the input geometry. Output is 38535176 B = {3136, 3072} after the two-word
header, and **3136 = 7 x 16 x 28** -- the compiled defaults -- not the 16576 tokens present in the file
(37 x 28 x 16). h3_vae_gpu_v3.c carries VAE_LATENT 24, VAE_OUT 3072, VAE_FF_OUT 16384 and no T/H/W
arguments at all.

Consequence: h3_vae_frames_c11 refuses it (`tokens=3136 ... expected 16576 x 3072`), correctly.

### Next, exact
Give the C11 VAE decoders an explicit `[T H W]` (or read the row count and derive), then pass the same
geometry the engine used. Until that exists the native decode path can only ever render a 7x16x28 latent,
which is the "all resolutions must load or scale load" violation in the decoder itself. Nothing else in
the chain is missing now: normalise (verified), post_quant (verified), 36-block decode (verified working),
unpatchify (present, refuses mismatched shapes by design), ffmpeg mux (external).

## Why the VAE decode is 14 s/block: it is running at 1% of the card

Measured, not guessed:
    7x16x28  (3136 tok + 5)  -> 2.53 s/block
    37x28x16 (16576 tok + 5) -> 14.05 s/block

Work per block at 16581 tokens, d=2048, ff=8192:
    linear (qkv+out+fc1+fc2)   834.5 GMAC
    attention (QK^T + AV)     1126.1 GMAC
    total                     1960.7 GMAC  = 3.921 TFLOP
    at 14.05 s                 ->  279 GFLOPS
    RTX 2080 SUPER fp16 tensor peak ~26 TFLOPS -> **~1.1% of peak**

At 10 TFLOPS the same work is 0.39 s/block: **36 blocks in 14 s instead of 504 s, a 36x speedup.**

### Diagnosis
`h3_vae_gpu_v3.c` already aliases SHADER_GEMM_SIMPLE to the tiled kernel (the source notes the naive one
measured ~31 GFLOPS and made a block cost 17 s), so "use the tiled path" is already done and is not
enough: a shared-memory tiled fp32 kernel lands around 280 GFLOPS, which is exactly what we measure.
The VAE never got the cooperative-matrix kernel the H3 transformer uses.

### The fix, in order
1. Route the VAE's four GEMMs to the engine's cooperative-matrix kernel (gemm_v9: 8 warps, 128x64 tile,
   accumulators in registers) instead of `gemm_tiled`. Same contract, 3 buffers + push{6}, so it is a
   swap at `vae_gemm()`, and the per-block weight upload is untouched at ~47 ms.
2. Attention is 57% of the MACs (1126 of 1961) and is O(T^2): flash-style tiling with an online softmax
   keeps K in shared memory and removes the materialised 16581x16581 score matrix, which is 1.1 GB in
   f32 and is almost certainly why this decoder needs 14.9 GB of RAM at this geometry.
3. Only then consider fp16 accumulation changes or splitting the decode across streams.

Gate for step 1: identical latent -- the VAE output must match the current 36-block run bit-for-bit
(cos >= 0.999 against build/pq_g37.bin once it exists), not merely "looks similar".

## Geometry fix VERIFIED in 14 s (the 9-minute run was not needed)

Killed the full 36-block decode; its only vital output was the header, which depends on num_patches and
not on how many blocks execute. One block proves it:

    h3_vae_gpu_v3.exe <vae> build/bench_f16.bin_vae_in.bin build/geom1.bin 1 37 28 16
    Block 1/1: 14.094 s  (weights 44.9 ms, compute 14049.0 ms)
    header {16576, 3072}   expected {16576, 3072}   bytes 203685896   (8 + 16576*3072*4)

So the decoder now renders the real geometry instead of assuming 7x16x28, and the post_quant is skipped
in the driver because the decoder does it. Both confirmed, one block, 14 s, no GPU hours burned.

## And the next wall, stated by the code itself

    h3_vae_frames_c11.exe build/geom1.bin build/geom1_frames.f32 37 28 16
    T=37 needs 7 chunks; this assembler handles the single-chunk case (T<=7).

The unpatchifier accepts the 16576 x 3072 shape now, but only assembles one temporal chunk of <=7 latent
frames. T=37 needs the chunked path: decode chunk, overlap the seam, assemble, then the frames file. That
is a real feature gap, not a bug, and it refuses with the arithmetic rather than writing a truncated
video -- which is the behaviour we want.

## 1:1 sweep with a flag that names the stage -- first stage VERIFIED, second one named

The 16-pixel mosaic in the decoded frames looked like an unpatchifier bug. It is not. H3_FRAME_MANIFEST=1
makes the assembler emit `MAP <out_frame> <raw_frame> <t> <s>` for every frame, and comparing against the
ComfyUI basis -- output.view(B,T,H,W,C,pt,p,p).permute(0,4,1,5,2,6,3,7), i.e. dst[c, t*pt+s, h*p+ph,
w*p+pw] = tok[t,h,w,c,s,ph,pw] -- gives:

    frames 124   cos 1.000000000   max|d| 0.000e+00

exactly, in both channels and patch statistics. So unpatchify is 1:1 and the mosaic is upstream.

WHY THE MANIFEST MATTERS (the sweep lesson): the first comparison, done in raw frame order, reported
cos 0.212 and would have sent me hunting a transposition bug that does not exist. The temporal plan DROPS
frames (148 raw -> 124), so raw order and output order are different sequences. **A 1:1 check must be
driven by the same plan the code uses, not by an assumed order** -- otherwise the flag lies in the FAIL
direction, which is just as damaging as lying in the PASS direction.

VERIFIED 1:1 so far, in flow order:
    latent normalise      max|d| 0.000e+00        (bit-identical)
    post_quant_conv       cos 0.99999994          (f32 accumulation only; decoder applies it, driver skips)
    unpatchify            cos 1.000000000         (max|d| 0.000e+00, manifest-driven)

NOT YET 1:1, and now precisely located -- the decoder's own token output:
    proj_out / transformer output layout   UNCHECKED against a reference decoder
That is where the mosaic lives. The next check needs a stage dump from the C11 decoder (token 0's 3072
values) compared against torch on the same latent; that is a GPU run and should be ONE block, not 36.
