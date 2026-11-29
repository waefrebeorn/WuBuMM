# Model inventory and canonical layout

Status 2026-11-29. Written because the bases were scattered across four roots and we were about to
download adapters for models we do not own. Numbers are measured from disk.

## Roots (before consolidation)

| root | weights | size |
|---|---|---|
| `C:/Users/eman5/WuBuMM/models` | 24 | 2.2 GB |
| `D:/engines/ComfyUI/models` | 53 | 132.8 GB |
| `C:/AI_NVMe/models` | 5 | 73.7 GB |
| `D:/models` | 11 | 79.6 GB |

Total ~288 GB across four roots, with real duplication. `tools/dedupe_models.py` reclaimed
**26.46 GB** by byte-verifying (three offsets, not names or sizes); files that merely shared a size
were kept — the `KEPT (differs)` lines in its output are the proof it did not do anything reckless.

## Canonical root

**`D:/engines/ComfyUI/models`** is canonical (it is where the acquire script writes, `DEST_ROOT` in
`tools/slerm_acquire.py`). Everything else is a staging root. Dedupe keeps the canonical copy and
removes the staging duplicate.

Layout by role:

```
diffusion_models/   base DiT weights (H3 fl2va/ref2va, Wan, FLUX, VACE)
unet/               single-file quants of the same (fp8 Q4_0 gguf etc.)
text_encoders/      Qwen3-VL for H3, T5/umT5 for Wan, CLIP for SD
vae/                full VAEs (H3 video VAE fp16, flux2-vae, wan VAE)
vae_tae/            tiny autoencoders (TAEF1/TAEF2/TAESD) - preview decoders
controlnet/         spatial control branches (H3 union, SD ControlNets)
controlnet_aux/     preprocessors (SDPose, HED, MLSD, ZoeD depth, Real-ESRGAN)
loras/              step/CFG distill LoRAs (lightx2v, H3 turbo, DMD, taomate)
ipadapter/          IP-Adapter / FaceID
instantid/          InstantID identity + keypoint ControlNet
```

## H3: what we actually hold (the important part)

| item | files | note |
|---|---|---|
| fl2va base | `unet/minimax_h3_fl2va_pruned_fp8_Q4_0.gguf` (10.60 GB) | the one we run today |
| pi variants | `pi2step_f16` (37.48 GB), `pi4step_f16` (37.47 GB), `pi2step_i8` (19.55 GB) | distilled pi* family |
| text encoder | `qwen3vl_32b_minimax_h3_nvfp4_awq` (14.61 GB) | nvfp4 quant |
| video VAE | `minimax_h3_video_vae_fp16` (4.85 GB) | verified 0.999618 |

**GAP THAT MATTERED: no `ref2va` base existed at all.** Every H3 base on disk was `fl2va` or `pi*`,
while the published recipe that reaches a finished cut uses **Ref2VA**. That is why the control stack
could not have run end-to-end regardless of how many adapters were downloaded.

## Acquired in this pass (`docs/slerm/data/control_manifest.json`, 22 files, 77.03 GB)

- **Bases (the gap):** `minimax_h3_ref2va_pruned_int8_convrot` 19.53 GB, `minimax_h3_fl2va_pruned_int8_convrot` 19.53 GB — int8 convrot is the format our engine already has a green gate for.
- **Control branch:** `MiniMax-H3-Fun-Controlnet-Union-2.0` 12.62 GB + w4a8 pruned 2.65 GB (8 GB-card path).
- **Transfer:** `Wan2.1_14B_VACE-Q6_K.gguf` 13.53 GB.
- **Preprocessors:** SDPose wholebody 1.79, HED 0.027, MLSD 0.006, openpose body 0.195, ZoeD depth 1.34, Real-ESRGAN x4 0.062.
- **Tiny AEs:** TAEF2, TAEF1, TAESD decoder+encoder (~0.03 GB total).
- **Identity:** IP-Adapter-FaceID plusv2 SDXL 1.39 + LoRA 0.35, InstantID `ip-adapter.bin` 1.58.
- **Speed LoRAs:** Wan2.2 4-step distill, complete set (i2v+t2v, high+low) 2.42.

Skipped deliberately: the Qwen-Image-Edit Lightning LoRA (19 GB of per-block fragments) — we do not
own the Qwen-Image-Edit base, so an adapter for it is dead weight. InstantID's keypoint ControlNet
(2.33 GB) was already on disk and is not re-downloaded.

## Non-Hub sources (the acquire tool is HF-only)

Some of the toolset does not live on the Hub at all, which is why repo lookups returned 404. Verified
by HEAD before download, and recorded here so nobody re-searches them:

| item | real source | size | note |
|---|---|---|---|
| `GFPGANv1.4.pth` | github.com/TencentARC/GFPGAN releases `v1.3.4` | 0.32 GB | pickle `params_ema`; GitHub CDN throttles to ~190 KB/s while HF jobs run |
| `codeformer.pth` | github.com/sczhou/CodeFormer releases `v0.1.0` | 0.35 GB | original torch checkpoint (the HF `janpase97/codeformer-pretrained` is a 1.42 GB HF-format port, not the same thing) |
| `buffalo_l` (ArcFace) | **huggingface.co/public-data/insightface** → `models/buffalo_l.zip` | 0.269 GB | HF mirror is far faster than the GitHub release; unzips to `det_10g.onnx` + `w600k_r50.onnx` |
| `RealESRGAN_x4plus.pth` | already held (from `lllyasviel/Annotators`) | 0.062 GB | do not re-download |
| `hoseins77/gfpgan` | `gfpgan.mlmodel` | 0.31 GB | **CoreML — useless to us**, only worth noting to avoid a repeat lookup |

Lesson recorded: a Hub search returning nothing means "look elsewhere", not "this does not exist". Both
GFPGAN and CodeFormer publish weights as GitHub release assets, and insightface's models are GitHub-first
with community Hub mirrors (`public-data/insightface`, `MonsterMMORPG/tools`).

## Rules that prevented waste

1. **Never acquire an adapter before its base.** Check the base first; a LoRA with nothing to attach
   to is a 19 GB mistake.
2. **Build manifests from live listings**, never from remembered filenames — `build_control_manifest.py`
   measures every size at build time, so a moved file fails before a 12 GB transfer, and a filter
   matching nothing prints `NO MATCH` instead of silently shipping guesses.
3. **Dedupe by content, never by name or size.** 26.46 GB reclaimed without deleting one file that
   merely looked similar.
4. **One canonical root.** Staging roots get cleaned into it.

## PixelMatte (White-YC) — high-fidelity matting, acquired 2026-11-28

Source: `github.com/White-YC/pixelmatte` ("High-Fidelity Image Matting with Pixel-Space Diffusion
Transformers", arXiv 2611.34929), weights at `WhiteYC/PixelMatte`. **Apache-2.0 for both code and
weights** (the vendored `pixelmatte/third_party/hidream` keeps MIT). Announced by
@Machinedelusion 2026-11-28 01:07Z: "Detailed cutouts at 2048 px, in one pass… no VAE", with a
Hugging Face Space demo.

Two checkpoints in one repo, both bf16, **no VAE and no text encoder**, one network evaluation,
each folder = `config.json` + `model.safetensors`:

| folder | backbone | input | patch | noise_scale | bytes |
|---|---|---|---|---|---|
| `PRX-7B` | PRX pixel transformer, depth 24, hidden 3584, 28 heads | short side **1024** | 16 | 2.0 | **14,012.8 MB** |
| `HiDream-8B` | HiDream-O1 (`Qwen3VLForConditionalGeneration` backbone) | short side **2048** | 32 | 8.0 | **15,218.3 MB** |

Both add the same **High-Pass Refiner** at full resolution: 96 channels, dilations
`1,2,4,8,1,2,4,8`, `sigma 24.0`, `amplitude 0.5`. Total on the Hub: **29.23 GB**.

**Destination:** `D:/models/pixelmatte/{PRX-7B,HiDream-8B}/` — `D:` (704 GB free), never `C:`.

**VRAM verdict — it does not fit this card as shipped.** Upstream states ~**18 GB** for a
2048×2048 input with HiDream-8B and ~**16 GB** for 1024×1024 with PRX-7B; we have **8 GB**. So it is
a *reference/offload* target, not a drop-in: usable only via sequential block offload, a 4-bit
quantization of the backbone (bf16 14–15 GB → ~4 GB, with the full-res refiner kept small), or CPU
(untested, expected slow). **The matte path we can actually run today stays BiRefNet**
(`segmentation/model.safetensors`, 0.414 GB, MIT).

Where it earns its place once it runs: 2048 cutouts for brainrot reaction inserts and character-PNG
isolation, and fine hair/edge mattes on H3 renders where BiRefNet's edges fail.

**Transfer discipline:** `tools/throttled_dl.py` (25 MiB/s cap, sequential, size-checked, sha256
sidecar). Measured HF CDN throughput **5.45 MiB/s** — the cap never binds here, the CDN is the
limiter, so this pull cannot saturate the house the way the 2026-11-28 full-speed pull did.

**Status:** 🟡 in flight (2026-11-28 22:37 EST). Promote to ✅ only when both sidecar `size` checks
pass against the Hub listing above.
