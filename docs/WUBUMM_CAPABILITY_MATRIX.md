# WuBuMM (WuBu MultiMedia) — ComfyUI replacement matrix

Source of truth for nodes: `C:/HOT/workflows/h3_ref2va/graph/*.json` (the workflows WuBu sent).
Rule: WuBuMM is the generation-wide replacement. C11 + Vulkan only. Every ComfyUI node must end up
owned by a WuBuMM engine; ComfyUI is a reference implementation to read, never a dependency.

Status codes: ✅ verified by runtime artifact | 🟡 runs, not verified | 🔴 broken/absent | ❓ unchecked

## Node inventory found in the shipped workflows

`UnetLoaderGGUF`, `CLIPLoader`, `VAELoader`, `LoraLoaderModelOnly`, `MiniMaxH3ReferenceToVideo`,
`SamplerCustomAdvanced`, `KSamplerSelect`, `BasicScheduler`, `BasicGuider`, `RandomNoise`,
`VAEDecode`, `VAEDecodeAudio`, `CreateVideo`, `SaveVideo`, `LoadImage`

## Replacement matrix

| ComfyUI node / stage | WuBuMM engine (C11) | Status | Evidence |
|---|---|---|---|
| `CLIPLoader` (Qwen3-VL 32B) | `src/wubumm_qwen3vl_textenc.c` | ✅ | tap 20x5120, 46.70 % row variation, clean end-to-end `[Qwen3-VL] Done.` |
| `UnetLoaderGGUF` (H3 DiT weights) | `h3vk2_safetensors_v2.c` + int8 convrot / f16 | 🟡 | loads 932 / 1082 tensors; block-0 NULL deref fixed; GGUF path absent |
| `LoraLoaderModelOnly` (pi 2-step adapter) | fold/merge path | ✅ | `pi2step_f16_mtvedit.safetensors` merged, 1082 tensors |
| `BasicScheduler` (sigma grid) | `src/wubumm_h3_time.c` | ✅ | euler `state = r*state + (1-r)*x0` verified; pi2 + shifted-linspace grids |
| `KSamplerSelect` / `SamplerCustomAdvanced` | `h3vk2_pi_tiled*.exe` step loop | 🟡 | 720p take completes, 2 steps, 50.2 s; **latent is noise (corr 0.02)** |
| `BasicGuider` / CFG | CFG-distilled, no pass required | ✅ | research: `cfg-parallel-size 1` |
| `RandomNoise` (seed) | engine init noise | ✅ | seed 42 vs 7 -> cos 0.096 |
| `VAELoader` (video VAE) | `src/wubumm_h3_vae.c` | ✅ | 1:1 parity (tile cos 0.999992), denorm verified |
| `VAEDecode` | `wubumm_h3_vae.exe` (CPU) | 🟡 | correct but ~40 min / 960 tokens — unusable for MV throughput |
| `VAEDecode` on GPU | `h3_vae_gpu_v3.c` | 🔴 | has `main()`, never built; `g_sh_*` shader symbols undefined -> will not link |
| `VAEDecodeAudio` | audio VAE (skill `h3-audio-vae-c11-parity`) | ❓ | not exercised in the WuBuMM take path |
| `MiniMaxH3ReferenceToVideo` | — | 🔴 | absent; only t2v / fl2va conditioning exists |
| `CreateVideo` / `SaveVideo` | ffmpeg (proven on 19 projects) | ✅ | assembly canvas 1248x704 -> 1280x720 |
| Latent upscale to 2K (stage 6) | — | 🔴 | ComfyUI LBH + MMH3 tiling only; no C11 upscaler |
| FaceRefine (stage 7) | — | 🔴 | ComfyUI node pack only |
| RIFE frame interpolation (stage 8) | — | 🔴 | not installed in ComfyUI either |
| ACE-Step music (stage 2) | WUBUMV C11 `c11_sep` / MDX stems ✅, song gen ❓ | ❓ | ComfyUI ACE-Step verified 20.000 s FLAC |

## Geometry contract (verified against vendor spec)

- Video frame grid: **17k+5 frames @ 24 fps** -> 5, 22, 39, 56, 73, 90, 107, 124
- Latent temporal count: **5k+2** -> 2, 7, 12, 17, 22, 27, 32, 37 (`LATENT_T=4` is INVALID)
- Native canvas: 768 px short edge, 768x1344 area, multiples of 32
- FastH3 distilled: **exactly 8 steps**; pi 2-step: 2 steps; base FL2VA: 20 steps / flow_shift 12
- VAE input the engine writes: `[T*H*W, 24]` header `<rows><channels>` — feed `wubumm_h3_vae` directly

## Measured performance (Vulkan, RTX 2080 SUPER 8 GB)

| config | load+upload / block | compute / block | step | take |
|---|---|---|---|---|
| int8 convrot, shader 33 | 240 ms | 219 ms | ~23 s | 46 s |
| int8 convrot, `H3_GEMM_I8RAW=1` | 240 ms | 160 ms | ~21 s | 42 s |
| f16 pi, cold first pass | 12,764 ms | 66 ms | 641 s | 21+ min |
| f16 pi, warm pass (448x256) | 124.6 ms | 59.9 ms | 9.23 s | 18.5 s |
| **720p f16 pi (1248x704, 6006 patches)** | **123.8 ms** | **338.1 ms** | **23.09 s** | **50.2 s** |

Effective GEMM throughput at 720p: ~12.3 TFLOPS of ~107 TFLOPS peak (**11 %**) — 8-9x headroom,
which is the whole distance between 11 takes = 9.2 min for 10 s of video and the 60 s target.

## Open faults, in priority order

1. 🔴 **DiT output is noise at every configuration** (corr 0.02-0.74 across base/pi, CPU/Vulkan,
   784/6006 tokens, 2/4/20 steps). Reference-source comparison exonerated: rope convention,
   AdaLN `x*(1+scale)+shift` / `x+=gate*other`, swiglu `gate,up = chunk(2)`. Next suspect: **fused
   qkv `[hidden, 3*inner]` contiguous q|k|v row order in the int8 packer** (shared by both engines).
2. 🔴 **No GPU VAE decode** — 40 min/take on CPU blocks the MV pipeline even if the DiT is fast.
3. 🔴 **ref2va conditioning absent** — the shipped workflow's central node.
4. 🔴 2K upscale / face fix / RIFE are ComfyUI-only.
