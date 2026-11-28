# Model inventory against the 25 workflows

_Scanned 2026-11-28 on this machine. Sizes are on-disk bytes._

## Present

| model | size | location | role |
|---|---|---|---|
| `MiniMax-H3-FL2VA-fp16.safetensors` | 38G | `D:/code/Wan2GP/ckpts` | video DiT (fp16) — WuBuMM core |
| `MiniMax-H3-FL2VA-pruned_rank8_int8_convrot.safetensors` | 20G | `D:/code/Wan2GP/ckpts` | INT8 convrot path |
| `MiniMax-H3-Turbo-MERGED.safetensors` | 20G | `D:/code/Wan2GP/ckpts` | turbo merge |
| `MiniMax-H3-Turbo-v4-600EMA-MERGED.safetensors` | 20G | `D:/code/Wan2GP/ckpts` | turbo v4 600EMA |
| `MiniMax-H3-video_vae_fp16.safetensors` | 4.9G | `D:/code/Wan2GP/ckpts` | video VAE — 0.999618 verified |
| `MiniMax-H3-audio_vae_fp32.safetensors` | 1.1G | `D:/code/Wan2GP/ckpts` | audio VAE — 1:1 verified today |
| `minimax_h3_latent_upscaler_3d_bf16.safetensors` | — | `D:/code/Wan2GP/ckpts` | latent upscaler |
| `taeh3.safetensors` | 22.7M | `C:/AI_NVMe/models` | TAE decoder (raw-latent, proven) |
| `Qwen3-VL-32B-Instruct-layer50_quanto_bf16_int8.safetensors` | 25G | `D:/code/Wan2GP/ckpts` | text encoder (layer 50) — gate blocked on VRAM |
| `qwen3vl-32B-MiniMax-H3-Q4_K_M.gguf` | 14G | `D:/code/Wan2GP/ckpts` | text encoder GGUF |
| `MiniMax-H3-encoder-mmproj-F16.gguf` | 1.2G | `D:/engines/ComfyUI/models/text_encoders` | mmproj |
| `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` | 15.6G | `D:/engines/ComfyUI/models/text_encoders` | NVFP4 text encoder |
| `minimax_h3_audio_vae_bf16.safetensors` | 302M | `D:/engines/ComfyUI/models/vae` | audio VAE bf16 |
| `minimax_h3_fl2v_turbo_4step_..._bf16.safetensors` | 1.9G | `D:/engines/ComfyUI/models/loras` | 4-step turbo LoRA |
| `minimax_h3_lightx2v_fl2v_turbo_4step_alpha16_v0.1.safetensors` | 1.3G | `D:/code/Wan2GP/ckpts/loras` | lightx2v LoRA |
| `minimax_h3_lightx2v_fl2v_turbo_4step_alpha128_v1.1_768p_bf16.safetensors` | 1.3G | `D:/code/Wan2GP/ckpts/loras` | lightx2v LoRA v1.1 |
| `sam_vit_h_4b8939_fp16.safetensors` | 1.2G | `D:/code/Wan2GP/ckpts/mask` | SAM ViT-H -> workflow 13 (segmentation) |
| `depth_anything_v2_vitl.pth` | 1.3G | `D:/code/Wan2GP/ckpts/depth` | depth -> workflow 5 control data |
| `wav2vec / chinese-wav2vec2-base` | — | `D:/code/Wan2GP/ckpts` | audio features |
| `roformer` | — | `D:/code/Wan2GP/ckpts` | audio source separation |
| `pose / scribble / det_align / flow / clipproj` | — | `D:/code/Wan2GP/ckpts` | control-map extractors |

## Missing (the real gap)

| model family | workflows blocked | note |
|---|---|---|
| SDXL / SD3.5 / FLUX.1-dev base checkpoints | 1,2,3,4,5,6,7,8,9,10 | none on disk — D:/engines/ComfyUI/models/checkpoints is empty |
| ControlNet (SDXL / SD3.5) weights | 5 | only H3 control maps (depth/pose/scribble) exist, no SD ControlNet |
| IP-Adapter / InstantID / InsightFace | 7,8,9 | none |
| GFPGAN / CodeFormer | 11 | none |
| Real-ESRGAN / SUPIR | 12 | upscale_models empty; only the H3 TAE upscaler exists |
| AnimateDiff motion module | 17 | none |
| LTX-Video | 21 | none |
| Stable Audio | 22 | none (WuBuMM has its own audio VAE, but no audio DiT) |
| MMAudio | 23 | none |
| Hunyuan3D / TripoSR | 24,25 | none |
| Kling / Ideogram / Gemini / HeyGen | api_* | cloud-only, not portable — not a parity item |

## What this means

The machine is **H3-centric**. Every model that the H3 video/audio path needs is present and
verified; almost nothing that the general-purpose ComfyUI workflows need is here.

`D:/engines/ComfyUI/models` is a real install with 60 GB of directories, but they are empty
placeholders (`put_checkpoints_here` files) apart from the H3 VAE/LoRA/text-encoder subset.
`D:/Stuff` is not a model store at all — it holds `UserFolders/` and 18 `.bin` files.

So "gather models as needed" is not a search problem on this box: for workflows 1-12, 17, 21-25
the weights are simply not downloaded, and several (SDXL-class, Flux-class) plus ControlNet,
IP-Adapter and the 3D decoders would be tens of GB each. That is a download-and-budget decision,
not a coding one, and it should be made deliberately rather than by crawling.
