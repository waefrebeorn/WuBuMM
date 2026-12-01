# "Mix the new with the old when the old is small" — H3 shrink catalogue (2026-11-30)

The community pattern: keep the new big transformer, swap the *surrounding* components for small or
older ones. Every one of these is a drop-in at the latent/conditioning boundary, so quality loss is
bounded and measurable — unlike quantising the DiT itself.

## 1. Text encoder: 15.7 GB → 5.2 GB (ClipProj) or <10 GB (Plato's Key)

- **ClipProj** (`NicoLab28/ClipProj-MiniMax-H3`): projection matrices that let a Qwen3-VL-**4B** or
  **8B** stand in for the 32B encoder. Reported 15.7 GB → 5.2 GB with no DiT change.
- **Plato's Key** adapters: run H3 on **Qwen3.5** or **Gemma 4** encoders, cutting the 32B to <10 GB.
- **P-H3-Image**: 4B encoder with a bundled text connector.

### Exact ClipProj algorithm, read from `reference/stable-diffusion.cpp`

Source: `src/model/te/clipproj_connector.hpp` (+ dispatch in `src/conditioning/llm_conditioner.cpp`).
Tensor prefix `text_encoders.connector`. Defaults: input 2560 (Qwen3-VL-4B), output 5120 (H3
conditioning); the runner is constructed with the LLM's actual hidden size and 5120.

```
x_std = (x - mean_in) / std_in                    # per-dimension, input_dim vectors
y     = W^T · x_std                               # only if has_linear; W is [output_dim, input_dim]
if has_mlp:                                       # MLP = Linear(input→hidden) → GELU(tanh) → Linear(hidden→output)
    y = y + MLP(x_std)                            # RESIDUAL ADD — not a replacement
y = y * std_out + mean_out                        # per-dimension, output_dim vectors
if has_sink:
    y = concat(sink_out, y[1:])                   # sink REPLACES token 0; if 1 token, return sink alone
```

Four details that are easy to get wrong and silently degrade output:
1. The MLP is **added** to the linear path, not substituted.
2. GELU is the **tanh** approximation, not exact erf.
3. `sink_out` overwrites token 0 and the remaining tokens shift up — it is not an append.
4. Normalisation is applied on the **input** before projection and de-normalised on the output, both
   with per-dimension mean/std vectors that must come from the checkpoint.

Presence of `mean_in` is how sd.cpp detects the ClipProj path at load time.

## 2. VAE decoder: 2–6× faster, same latent space

- **LightVAE** (`ModelTC/LightVAE`): fast decoders for Wan2.1, Wan2.2 **and MiniMax-H3**, plus a
  compressed H3 reference encoder.
- **LiveVAE** (arXiv 2611.34912): causal window attention; on H3 **5.2–6.2× faster encoding,
  3.0–3.3× faster decoding** than the official VAE, at higher PSNR; decoupled encoder/decoder
  distillation keeps the pretrained latent space, so it is a true drop-in.
- **Comfy blog "Making the MiniMax H3 Video VAE 2x Faster"**: encode ~2.2×, decode 1.4–2.7×.

Because the latent space is preserved, this is the cheapest large win available to us: our decoder is
already verified against torch (cos 0.979 blk0), so a LightVAE/LiveVAE decoder can be compared
latent-in → frame-out with an existing harness rather than a new one.

## 3. Tiny preview autoencoder: 9.3 MB

- **TAEH3** (madebyollin's Tiny AutoEncoder for MiniMax-H3, `taeh3.safetensors`, **9.3 MB**) decodes
  H3 latents to draft frames in milliseconds — for per-step previews during sampling, not for masters.
- Related: `simsim9-stack/ComfyUI-MiniMaxH3-PreviewOverride` ships a trained 24-channel tiny decoder.

This is the TAESD idea (small, old, cheap) applied to a new model — the cleanest example of the pattern.

## 4. What this means for WuBuMM on 8 GB

| Component | Now | With small swap | Where the reference is |
|---|---|---|---|
| Text encoder | 15.7 GB (32B) | **5.2 GB** (4B + ClipProj) | `reference/stable-diffusion.cpp` |
| Video VAE decode | baseline | **3–6×** faster | LightVAE / LiveVAE |
| Preview | full decode | **9.3 MB** TAE | TAEH3 |

Registered as a hardcode-adjacent design rule: **component dimensions must be discovered from the
checkpoint, not assumed** — ClipProj's input dim is the LLM's hidden size (2560 for 4B, different for
8B), and the sink/MLP/linear flags are all weight-derived. Same discipline as the convrot discovery.

## Sources

- `github.com/nicolab28/ComfyUI-ClipProj`, `huggingface.co/NicoLab28/ClipProj-MiniMax-H3`
- `github.com/ModelTC/LightVAE`, `arxiv.org/abs/2611.34912` (LiveVAE)
- `blog.comfy.org/p/making-the-minimax-h3-video-vae-2x`
- `comfyui-wiki.com/.../2026-11-26-h3-platos-key-text-encoders`
- `github.com/simsim9-stack/ComfyUI-MiniMaxH3-PreviewOverride`, `madebyollin/taeh3`
- Local: `reference/stable-diffusion.cpp/src/model/te/clipproj_connector.hpp`
