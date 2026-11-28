# H3 audio: checkpoint → C decoder map (verified against the file)

Established while preparing the C-side parity harness. Everything below was read out of
`D:/code/Wan2GP/ckpts/MiniMax-H3-audio_vae_fp32.safetensors` (1087 tensors, fp32) and
compared with `src/wubumm_h3_audio_dec.h`. This is the load-bearing part; the harness itself
is mechanical once the two open questions at the bottom are answered.

## The denormalisation (done)

`Wan2GP models/minimax_h3/audio_vae.py`, `MiniMaxH3AudioVAE.decode()`:

```python
waveform = super().decode(latents * std + mean)
```

32 per-channel `LATENTS_MEAN` / `LATENTS_STD`, applied before `dec_in_proj`. The C decoder had
neither; they are now in `src/wubumm_h3_audio_dec.c` and the missing step was measured at
**cos 0.481, rms 0.155 vs 0.515** (`tools/h3_audio_denorm_impact.py`).

## Verified tensor map

Indexing is `resblock N = stage*3 + block`; channels are `512 >> stage`.

| C field | checkpoint tensor | shape | notes |
|---|---|---|---|
| `dec_in_w` | `dec_in_proj.weight` | `[2048, 32, 1]` | k=1, so `[out][in]` |
| `dec_in_b` | `dec_in_proj.bias` | `[2048]` | |
| `conv_pre_w` | `decoder.conv_pre.weight_v` | `[1024, 2048, 7]` | weight_norm v |
| `conv_pre_wg` | `decoder.conv_pre.weight_g` | `[1024,1,1]` | weight_norm g |
| `conv_pre_b` | `decoder.conv_pre.bias` | `[1024]` | |
| `stages[i].up_w` | `decoder.ups.{i}.0.weight_v` | `[1024>>i, 512>>i, k]` | see Q1 |
| `stages[i].up_b` | `decoder.ups.{i}.0.bias` | `[512>>i]` | |
| `stages[i].kernel` | — | `9,9,4,4,4,4,4` | from shapes |
| `blocks[j].c1_w / _wg / _b` | `decoder.resblocks.{3i+j}.convs1.{k}.weight_v/_g/.bias` | `[C,C,3]` / `[C,1,1]` / `[C]` | k = 0..2 |
| `blocks[j].c2_*` | same with `convs2.{k}` | | |
| `blocks[j].act_alpha[2k] / act_beta[2k]` | `decoder.resblocks.{3i+j}.activations.{2k}.act.alpha/beta` | `[C]` | activation **before** conv1 |
| `blocks[j].act_alpha[2k+1] / act_beta[2k+1]` | `...activations.{2k+1}.act.alpha/beta` | `[C]` | activation **before** conv2 |
| `post_alpha`, `post_beta` | `decoder.activation_post.act.alpha/beta` | `[8]` | |
| `post_up_filt` | `decoder.activation_post.upsample.filter` | `[1,1,12]` | 12-tap learned filter |
| `post_down_filt` | `decoder.activation_post.downsample.lowpass.filter` | `[1,1,12]` | |
| `conv_post_w`, `conv_post_wg` | `decoder.conv_post.weight_v/_g` | `[1,8,7]` / `[1,1,1]` | |
| `stages[i].channels` | — | `512>>i` | confirmed on resblocks 0,3,6,9,12,15,18 |

Each resblock carries **6** activations (2 per conv pair) and the C struct has
`act_alpha[6]` / `act_beta[6]`, so the layout matches.

## The two questions, answered

**Q1 — transposed-conv orientation: `[in][out][k]`, no transpose needed.**
`src/wubumm_h3_conv.c:91` indexes `w[ic * out_ch * k + oc * k + ki]`, i.e. `[in][out][k]`.
The checkpoint's `decoder.ups.0.0.weight_v` is `[1024, 512, 9]` for stage 0
(`1024 -> 512`, k=9) which is the same layout, and `ups.2` is `[256, 128, 4]` likewise.
So the tensor can be used directly — but see Q2, which is what actually bites.

**Q2 — `up_w` must be PRE-FOLDED.** `src/wubumm_h3_audio_dec.c:214` calls
`h3_conv_transpose1d_forward(cur, up_w, up_b, ...)` with no `wg` argument, so the decoder
expects an already-folded weight. The loader must compute

```
w_folded[ic][oc][ki] = weight_g[ic] * weight_v[ic][oc][ki] / ||weight_v[ic][:][:]||
```

`weight_g` is `[1024,1,1]` for a `[1024,512,9]` weight, i.e. it is indexed by **dim 0** of
`weight_v`, and the norm runs over all remaining axes — PyTorch's `weight_norm(dim=0)`
convention. For `ups` dim 0 is the *input* channel (so the norm is per input channel); for
`conv_pre`/`convs1`/`convs2`/`conv_post` dim 0 is the *output* channel. One rule covers all
of them: **g indexes dim 0, norm over the rest.** — the same convention
`h3_conv1d_weight_norm_forward` applies internally for the layers that do pass `wg`
(`conv_pre`, `convs1`, `convs2`, `conv_post`). `conv_post` passes `NULL` for bias, so the
harness must not assume a bias buffer is read there.

## What already exists (do not rebuild)

- `tools/h3_ref_audiovae.py` — working reference through Wan2GP's own model.
  1087 tensors, 0 missing, 0 unexpected; `[84,32] → [1,2,33600]`; 43 s CPU.
- `build/audio_latent_synth.bin` — seeded `[84,32]` fixture (+ header).
- `build/audio_ref_synth.f32` — the reference waveform for that fixture.
- `tools/h3_audio_denorm_impact.py` — the A/B that measured the bug at cos 0.481.

## Do not resurrect the old harness

`tools/compare/c_h3_audio_dec_engine.c` loads conv weights with counts like
`HIDDEN >> (s+1)` — C floats where a `C_out × C_in × K` kernel belongs — and its `.bin`
inputs are gone. The surviving `build/c_h3_audio_dec_engine.exe` was built against a
different code state. Write a new harness bound to the safetensors via
`wubumm_st_open` / `wubumm_st_get_f32`.
