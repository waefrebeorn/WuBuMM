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
