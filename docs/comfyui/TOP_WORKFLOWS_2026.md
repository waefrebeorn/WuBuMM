# Top 25 ComfyUI workflows for 2026 — and what each costs WuBuMM to slerm

_Harvested 2026-11-28. The ranking is not ours: entries 1-20 come verbatim from Runflow's
"20 ComfyUI workflows you didn't know you needed in 2026", entries 21-25 are the five
categories only CreativeAI's "Best ComfyUI Workflows 2026" covers. Sources:_
`https://www.runflow.io/blog/comfyui-workflows-production-ready` and `https://www.creativeainews.com/articles/best-comfyui-workflows-2026-production-setups/`.

The last column is the real work item: what WuBuMM has to implement in C11 to do this
without ComfyUI and without Python. `already in WuBuMM` means the C11 path exists and is
verified; everything else is a gap, not a plan.

| # | workflow | domain | models | WuBuMM C11 status |
|---|---|---|---|---|
| 1 | Text-to-image baseline (SDXL / Flux) | image | SDXL, FLUX.1-dev | core diffusion loop |
| 2 | Image-to-image with denoise control | image | SDXL, FLUX.1-dev | VAE round-trip + timestep start |
| 3 | Inpainting with a mask | image | SDXL-inpaint, FLUX-Fill | masked cross-attention / latent splice |
| 4 | Outpainting (canvas extension) | image | SDXL, FLUX-Fill | mask + canvas tiling |
| 5 | ControlNet conditioning (depth, canny, pose) | image | ControlNet (SDXL/SD3.5) | parallel control branch + zero-conv |
| 6 | LoRA-stacked generation | image | any base + LoRA | LoRA rank-decomposition merge |
| 7 | IP-Adapter reference workflow | image | IP-Adapter | image-prompt cross-attention |
| 8 | InstantID / face identity preservation | image | InstantID + InsightFace | face embedding + ID router |
| 9 | Style transfer via image conditioning | image | IP-Adapter, FLUX redux | style embedding injection |
| 10 | Multi-LoRA character + style composition | image | LoRA stacks | multi-LoRA weight blending |
| 11 | Face restoration chain (GFPGAN + CodeFormer) | post | GFPGAN, CodeFormer | restoration net forward |
| 12 | Upscaling chain (Real-ESRGAN + SUPIR) | post | Real-ESRGAN, SUPIR | tiled upscale kernel |
| 13 | Background removal + replacement (SAM + inpaint) | post | SAM, inpaint model | SAM mask decode + composite |
| 14 | Quality scoring + retry loop | control | CLIP/aesthetic scorer | scorer + graph control flow |
| 15 | Batch processing with metadata pass-through | control | any | batch scheduler + PNG/EXIF meta |
| 16 | Image-to-video (Wan, Kling, Hunyuan) | video | Wan 2.2, Kling, HunyuanVideo | already in WuBuMM (H3 path) |
| 17 | AnimateDiff temporal consistency | video | AnimateDiff motion module | motion-module temporal attention |
| 18 | Multi-model routing in one graph | control | mixed | graph executor / node scheduler |
| 19 | Audio-to-video (lip sync, voice-driven) | audio+video | lip-sync model | audio feature -> motion driver |
| 20 | Agentic workflows (LLM-controlled node selection) | control | LLM + graph | agent -> graph builder (slopcannon) |
| 21 | LTX Video realtime | video | LTX-Video | distilled DiT, few-step |
| 22 | StableAudio long-form | audio | Stable Audio | audio DiT + VAE (WuBuMM audio core) |
| 23 | MMAudio sound-effect pipeline | audio+video | MMAudio | video-conditioned audio gen |
| 24 | Hunyuan3D mesh generation | 3d | Hunyuan3D | 3D latent -> mesh decoder |
| 25 | TripoSR single-image-to-3D | 3d | TripoSR | image -> triplane -> mesh |

## The honest read

- ComfyUI is a **graph executor plus a model zoo**; the graph executor is the easy half.
- WuBuMM already owns the hardest half for video: H3 transformer 49/49 blocks, VAE frames 0.999618,
  and the audio VAE now 1:1 (cos 0.999999999). What it lacks is the *breadth*: LoRA, ControlNet,
  IP-Adapter, SAM, upscalers, 3D decoders.
- `api_*` templates (Kling, Ideogram, Gemini Decision, HeyGen) are **cloud-only**; they are not
  portable into WuBuMM and should not be counted as parity.

## Source index

- Runflow, 20 production workflows: https://www.runflow.io/blog/comfyui-workflows-production-ready
- CreativeAI, 12 production setups: https://www.creativeainews.com/articles/best-comfyui-workflows-2026-production-setups/
- Official changelog: https://docs.comfy.org/changelog/index
- Official template catalog: https://docs.comfy.org/catalog/changes/workflows
- What's new locally: https://docs.comfy.org/catalog/changes/local
