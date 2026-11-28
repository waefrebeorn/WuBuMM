# ComfyUI changelog — September / October / November 2026

_Harvested 2026-11-28 from https://docs.comfy.org/changelog/index (official). 31 releases parsed, v0.36.0 → v0.46.2._

Each entry is the official changelog body, grouped by the section headings ComfyUI uses
(`Partner Node Updates`, `Core`, `Bug Fixes`, …). Pull-request links are preserved so any
claim here can be traced to the exact commit.

## v0.46.2 — November 20, 2026

**Partner Node Updates**

- [Kling 4.0 4K and HDR](https://github.com/Comfy-Org/ComfyUI/pull/17862) — 4K output and 1080p/4K HDR on the Kling 4.0 video nodes
- [Creatify Boreal-H3 and Aurora 2.0](https://github.com/Comfy-Org/ComfyUI/pull/17851) — Boreal-H3 Text to Video and Reference to Video, plus the Aurora 2.0 Avatar node
- [Google Gemini Decision nodes](https://github.com/Comfy-Org/ComfyUI/pull/17876) — Yes/No, Choice, Pick Image and Score nodes that answer a question about images, audio or video
- [HeyGen Decision nodes](https://github.com/Comfy-Org/ComfyUI/pull/17878) — Yes/No, Choice and Score nodes, in a standard and a Turbo model
- [Mirelo video downscaling](https://github.com/Comfy-Org/ComfyUI/pull/17829) — Video to SFX downscales sources above 2160p by default

**Bug Fixes**

- [Audio inputs](https://github.com/Comfy-Org/ComfyUI/pull/17866) — Resampled and downmixed when an encoder rejects the clip, so 96 kHz and 3+ channel audio encodes
- [Aspect ratio errors](https://github.com/Comfy-Org/ComfyUI/pull/17865) — Now report the image size and the allowed range

## v0.46.1 — November 19, 2026

**Partner Node Updates**

- [Ideogram 4.6](https://github.com/Comfy-Org/ComfyUI/pull/17854) — New model option on the Ideogram Text to Image, Edit and Precise Edit nodes, with 4K sizes and transparent backgrounds
- [Tripo Smart UV](https://github.com/Comfy-Org/ComfyUI/pull/17827) — Re-unwraps UVs and remaps textures while keeping the rig and animation

## v0.46.0 — November 18, 2026

**Partner Node Updates**

- [Kling 4.0 aspect ratios](https://github.com/Comfy-Org/ComfyUI/pull/17815) — 4:3 and 3:4 added to the Kling 4.0 nodes
- [Beeble and Higgsfield on Comfy Router](https://github.com/Comfy-Org/ComfyUI/pull/17794) — SwitchX and Genjutsu motion transfer moved to the Router backend
- [Claude Sonnet 4.5 removed](https://github.com/Comfy-Org/ComfyUI/pull/17819) — Retired from the Anthropic Claude node
- [Fish Audio speech-to-text](https://github.com/Comfy-Org/ComfyUI/pull/17828) — Now runs transcribe-1-pro

**New Open-Source Model Support**

- [PAN 2](https://github.com/Comfy-Org/ComfyUI/pull/17755) — Video generation model support in core

**New Nodes**

- [Video Deflicker](https://github.com/Comfy-Org/ComfyUI/pull/17754) — Removes flicker from video, with a faster RAFT optical flow
- [Split Image Channels](https://github.com/Comfy-Org/ComfyUI/pull/13548) — Red, green, blue and alpha outputs from one image

**Improvements**

- [SenseNova](https://github.com/Comfy-Org/ComfyUI/pull/16032) — Thinking, interleaved generation and self-correction, plus the new ModelSamplingSenseNova node
- [Qwen3-1.7B](https://github.com/Comfy-Org/ComfyUI/pull/17787) — Supported in Generate Text
- [Save Image Advanced](https://github.com/Comfy-Org/ComfyUI/pull/17727) — Saves single channel PNGs
- [Create Camera Info](https://github.com/Comfy-Org/ComfyUI/pull/17730) — Mesh input to frame any mesh
- [Concatenate Video](https://github.com/Comfy-Org/ComfyUI/pull/17621) — Clips conform to the first clip’s frame rate and audio
- [—force-output-rerun](https://github.com/Comfy-Org/ComfyUI/pull/17809) — Output nodes write their files again on a cache hit
- [Vocabulary-pruned Qwen checkpoints](https://github.com/Comfy-Org/ComfyUI/pull/17633) — Embedded tokenizers supported

**Bug Fixes**

- [Dynamic VRAM](https://github.com/Comfy-Org/ComfyUI/pull/16491) — Fixed a sampling schedule leaking between models
- [APG](https://github.com/Comfy-Org/ComfyUI/pull/17741) — Fixed output changes at cfg 1.0
- [Google Omni](https://github.com/Comfy-Org/ComfyUI/pull/17785) — Video is downloaded when Google marks its file as failed

**Removals**

- [DirectML support removed](https://github.com/Comfy-Org/ComfyUI/pull/17711) — The —directml flag is gone, use CUDA or CPU

## v0.45.6 — November 17, 2026

**Partner Node Updates**

- [Kling 4.0 Image and Long Image](https://github.com/Comfy-Org/ComfyUI/pull/17797) — Image generation and editing with up to 10 reference images, new long webpage and e-commerce layouts
- [HeyGen Avatar 6](https://github.com/Comfy-Org/ComfyUI/pull/17793) — Reference to Video and Identity to Video at 1080p and 2K

## v0.45.5 — November 17, 2026

**Partner Node Updates**

- [Bria RMBG 3.0](https://github.com/Comfy-Org/ComfyUI/pull/17780) — RMBG 3.0 model option on the Bria Remove Image Background node

## v0.45.4 — November 15, 2026

**Partner Node Updates**

- [Seedance 2.5 Flash](https://github.com/Comfy-Org/ComfyUI/pull/17764) — New Seedance 2.5 model at 480p and 720p
- [Meta Muse Wonder, Spark 1.3 and Ember](https://github.com/Comfy-Org/ComfyUI/pull/17744) — Three Meta models added to OpenRouter LLM
- [Claude Fable 5.2](https://github.com/Comfy-Org/ComfyUI/pull/17738) — New model on the Anthropic Claude node
- [HeyGen Video 1.0](https://github.com/Comfy-Org/ComfyUI/pull/17721) — 1080p output, 30-second clips and auto duration
- [Krea on Comfy Router](https://github.com/Comfy-Org/ComfyUI/pull/17691) — Krea nodes moved to the Router backend
- [Wan on Comfy Router](https://github.com/Comfy-Org/ComfyUI/pull/17639) — Wan nodes moved to the Router backend
- [Luma legacy nodes removed](https://github.com/Comfy-Org/ComfyUI/pull/17714) — Legacy nodes retired, Ray 3.2 and UNI-1 remain
- [Qwen3.6 Max Preview removed](https://github.com/Comfy-Org/ComfyUI/pull/17737) — Retired from the OpenRouter LLM node

**Bug Fixes**

- [Fish Audio Drama 3](https://github.com/Comfy-Org/ComfyUI/pull/17718) — Full price shown in the badge
- [Topaz video nodes](https://github.com/Comfy-Org/ComfyUI/pull/17742) — Request ID shown on polling timeouts
- [Kling Avatar 2.0](https://github.com/Comfy-Org/ComfyUI/pull/17740) — Task ID shown on polling timeouts

## v0.45.3 — November 12, 2026

**Partner Node Updates**

- [Gemini 4 Hydrogen, Argon and Carbon](https://github.com/Comfy-Org/ComfyUI/pull/17724) — Three Gemini 4 models added to Google Gemini
- [Seedance 2.5 4K](https://github.com/Comfy-Org/ComfyUI/pull/17699) — 4K no longer marked enterprise-only

## v0.45.2 — November 12, 2026

**Bug Fixes**

- [Workflow loading](https://github.com/Comfy-Org/ComfyUI/pull/17675) — Fixed some workflows not working properly

## v0.45.1 — November 10, 2026

**Partner Node Updates**

- [MiniMax H3 Image](https://github.com/Comfy-Org/ComfyUI/pull/17661) — MiniMax image model with text to image and image edit
- [LTX VFX](https://github.com/Comfy-Org/ComfyUI/pull/17664) — AlphaGen with alpha output, SDR to HDR, Reframe and Upscale nodes

## v0.45.0 — November 10, 2026

**Partner Node Updates**

- [Seedream 5.5](https://github.com/Comfy-Org/ComfyUI/pull/17631) — ByteDance image model with text to image and image edit
- [Breeze TTS 2](https://github.com/Comfy-Org/ComfyUI/pull/17611) — Voice and text-to-speech nodes
- [GPT Image V3](https://github.com/Comfy-Org/ComfyUI/pull/17591) — New model on the GPT Image node, plus GIF and SVG nodes
- [GPT Image 2.6 Flare and Sunburst](https://github.com/Comfy-Org/ComfyUI/pull/17558) — Two models added to the GPT Image nodes
- [Kling 4.0 Flash](https://github.com/Comfy-Org/ComfyUI/pull/17536) — New Flash model and an original-audio option on the Kling 4.0 nodes
- [Gemini Omni Flash 1.2](https://github.com/Comfy-Org/ComfyUI/pull/17560) — Added to the Omni video node
- [Pika H3 Flex](https://github.com/Comfy-Org/ComfyUI/pull/17509) — Video and reference to video nodes
- [Pika audio nodes](https://github.com/Comfy-Org/ComfyUI/pull/17328) — Soundtrack, SFX and Music nodes
- [Tencent HY LLM](https://github.com/Comfy-Org/ComfyUI/pull/17534) — Tencent language model node
- [Qwen Image on Comfy Router](https://github.com/Comfy-Org/ComfyUI/pull/17527) — Qwen Image nodes moved to the Router backend
- [Seedance 2.5 4K](https://github.com/Comfy-Org/ComfyUI/pull/17579) — 4K resolution option
- [Grok image models retired](https://github.com/Comfy-Org/ComfyUI/pull/17532) — Price badges and deprecation tooltips updated

**New Open-Source Model Support**

- [MiniMax-H3-Image](https://github.com/Comfy-Org/ComfyUI/pull/17655) — MiniMax image model with text to image and image edit templates
- [WeVisOne-VL](https://github.com/Comfy-Org/ComfyUI/pull/17632) — Vision-language model support
- [UltraTex texture rebaking](https://github.com/Comfy-Org/ComfyUI/pull/17636) — Re-bake texture maps for 3D assets
- [RelayVSR](https://github.com/Comfy-Org/ComfyUI/pull/17511) — Video super-resolution model
- [Qwen 3.x video input](https://github.com/Comfy-Org/ComfyUI/pull/17582) — Video inputs on the Qwen 3.x nodes

**Bug Fixes**

- [UNetSelfAttentionMultiply crash](https://github.com/Comfy-Org/ComfyUI/pull/17603) — Fixed a crash when using the node
- [Qwen FP8 text generation](https://github.com/Comfy-Org/ComfyUI/pull/17620) — Fixed a crash when generating text
- [Remesh Mesh](https://github.com/Comfy-Org/ComfyUI/pull/17531) — Fixed remeshing on imported meshes
- [Resolution selector](https://github.com/Comfy-Org/ComfyUI/pull/17555) — Corrected megapixel precision
- [pixel\_space VAE selection](https://github.com/Comfy-Org/ComfyUI/pull/17518) — Clearer error when the wrong VAE is selected

**Performance & Stability**

- [Qwen 3.x](https://github.com/Comfy-Org/ComfyUI/pull/17361) — Combined parallel linear weights
- [SeedVR2 decode](https://github.com/Comfy-Org/ComfyUI/pull/17508) — Adaptive slicing to lower decode memory
- [Get Video Components](https://github.com/Comfy-Org/ComfyUI/pull/17562) — Decoded frames are held once instead of twice

## v0.44.0 — November 4, 2026

**Partner Node Updates**

- [MiniMax H3 Max editing nodes](https://github.com/Comfy-Org/ComfyUI/pull/17424) — Recast, Extend, Reframe, Insert, Lip Sync and Camera Control nodes for rewriting the cast of a clip, lengthening it, fitting it to a new aspect ratio, inserting a shot, syncing lips to new audio and steering the camera
- [Pruna P-Video Upscale](https://github.com/Comfy-Org/ComfyUI/pull/17443) — Upscale a finished video to a larger resolution
- [Topaz Wonder 4](https://github.com/Comfy-Org/ComfyUI/pull/17491) — A new model option on Topaz Image Enhance
- [Sonilo Music 1.5](https://github.com/Comfy-Org/ComfyUI/pull/17475) — Turn lyrics with verse and chorus tags into a full song
- [Ideogram 4.5 Precise Edit context windows](https://github.com/Comfy-Org/ComfyUI/pull/17428) — Edit a region of the image inside the Precise Edit node
- [OpenAI GPT-6.1 Terra and Sol](https://github.com/Comfy-Org/ComfyUI/pull/17493) — Two new models in the OpenAI nodes
- [Flux Video Upscale V2 targets](https://github.com/Comfy-Org/ComfyUI/pull/17394) — 1080p, 2K and 4K target resolutions
- [Seedance 1.x deprecated](https://github.com/Comfy-Org/ComfyUI/pull/17507) — The ByteDance Seedance 1.x video nodes are marked deprecated

**Open-Source Model Support**

- [P-H3-Image](https://github.com/Comfy-Org/ComfyUI/pull/17506) — Pruna AI’s few-step image model built on MiniMax H3, with text to image and image edit templates
- [MiniMax H3 latent upscaler](https://github.com/Comfy-Org/ComfyUI/pull/17412) — Upscale H3 latents with the dedicated upscaler model
- [MiniMax Sol-H3-VAE](https://github.com/Comfy-Org/ComfyUI/pull/17411) — Load the Sol-H3-VAE alongside the standard H3 VAEs
- [MiniMax H3 context windows](https://github.com/Comfy-Org/ComfyUI/pull/17425) — Context window support for MiniMax H3

**New Nodes**

- [Text Generate V2](https://github.com/Comfy-Org/ComfyUI/pull/17492) — Text generation that accepts a growing set of image inputs
- [VAE compute dtype](https://github.com/Comfy-Org/ComfyUI/pull/17450) — Set the dtype used for VAE compute separately from the model

**Improvements**

- [ProRes video saving](https://github.com/Comfy-Org/ComfyUI/pull/17463) — Save video in ProRes, with a choice of chroma subsampling ( [validation](https://github.com/Comfy-Org/ComfyUI/pull/17501))
- [Job detail metadata](https://github.com/Comfy-Org/ComfyUI/pull/17397) — The API job detail response returns `execution_meta`
- [fp8\_e4m3fn\_fast with dynamic VRAM](https://github.com/Comfy-Org/ComfyUI/pull/16941) — No longer falls back to bf16 compute

## v0.43.1 — October 28, 2026

**Partner Node Updates**

- [Patina texture nodes](https://github.com/Comfy-Org/ComfyUI/pull/17384) — Generate a seamlessly tiling PBR material from a photo or a text prompt, with basecolor, normal, roughness, metalness and height maps returned from the same latent
- [VEED Dubbing](https://github.com/Comfy-Org/ComfyUI/pull/17388) — Translate the speech in a video into another language, cloning each speaker’s voice and re-syncing their lips to the translation

**Improvements**

- [Templates v0.11.98](https://github.com/Comfy-Org/ComfyUI/pull/17391)

## v0.43.0 — October 27, 2026

**Partner Node Updates**

- [Kling 4.0](https://github.com/Comfy-Org/ComfyUI/pull/17364) — Text to video, image to video, reference to video and edit video nodes, with clips up to 30 seconds and stereo audio generated in the same pass
- [Meshy T2.5](https://github.com/Comfy-Org/ComfyUI/pull/17280) — Smart Topology text to 3D and image to 3D generation
- [PixVerse V6 Max](https://github.com/Comfy-Org/ComfyUI/pull/17287) — A new PixVerse V6 Max model, with updated V6 price badges
- [Bria guided nodes](https://github.com/Comfy-Org/ComfyUI/pull/17289) — Guided Remove Background, Product Holding and Virtual Try-On
- [Ideogram Vector Generate SVG](https://github.com/Comfy-Org/ComfyUI/pull/17298) — Generate SVG vectors from a prompt, or trace an image into one

**New Nodes**

- [Branch](https://github.com/Comfy-Org/ComfyUI/pull/16383) — Select from connected inputs by name, with inputs you can rename
- [Pad Image](https://github.com/Comfy-Org/ComfyUI/pull/17224) — Pad an image with a solid color or a mirrored copy of its edges, including padding to a fixed multiple
- [MOSS model merge](https://github.com/Comfy-Org/ComfyUI/pull/17349) — A model specific merge node for MOSS
- [ACEScg color space](https://github.com/Comfy-Org/ComfyUI/pull/17023) — Convert Image Color Space and Save Image (Advanced) accept ACEScg for EXR output

**Open-Source Model Support**

- [Fibo 2.0](https://github.com/Comfy-Org/ComfyUI/pull/17240) — Text to image and image editing support for the open Fibo 2.0 weights
- [MOSS-Image edit LoRAs](https://github.com/Comfy-Org/ComfyUI/pull/17296) — LoRA loaders apply to MOSS-Image edit
- [MOSS-Image attention bias and image strength](https://github.com/Comfy-Org/ComfyUI/pull/17320) — Conditioning for the edit model, with a control for how strongly the source image carries over
- [MOSS-Image rope scaling](https://github.com/Comfy-Org/ComfyUI/pull/17172) — Rope scaling support for larger MOSS-Image resolutions

**Improvements**

- [Qwen 3.x performance, part III](https://github.com/Comfy-Org/ComfyUI/pull/17273) — Adaptive tree MTP
- [Comfy-Aimdo 0.6.0](https://github.com/Comfy-Org/ComfyUI/pull/17274) — With dynamic VRAM KV caches, part I
- [Flux2 VAE fusion](https://github.com/Comfy-Org/ComfyUI/pull/17196) — The Flux2 VAE is fused and stripped through comfy-kitchen
- [Pytorch attention in the VAE on AMD](https://github.com/Comfy-Org/ComfyUI/pull/17271)
- [Templates v0.11.96 and v0.11.97](https://github.com/Comfy-Org/ComfyUI/pull/17368)
- [Embedded docs v0.5.15](https://github.com/Comfy-Org/ComfyUI/pull/17366)
- [Frontend 1.57.4](https://github.com/Comfy-Org/ComfyUI/pull/17329)

**Bug Fixes**

- [Top-p sampling threshold](https://github.com/Comfy-Org/ComfyUI/pull/17221) — The threshold is now applied where it should be
- [Gemma 4 31B global attention](https://github.com/Comfy-Org/ComfyUI/pull/17220) — k\_eq\_v with 4 global KV heads
- [Fibo 2.0 negative prompt](https://github.com/Comfy-Org/ComfyUI/pull/17285) — Text to image negative prompts are handled correctly
- [Fibo 2.0 rope scaling](https://github.com/Comfy-Org/ComfyUI/pull/17290) — RoPE scaling is now NTK aware
- [Offload stream synchronization](https://github.com/Comfy-Org/ComfyUI/pull/17297) — Streams are synced before a pin is stolen
- [gfx11 head dimensions](https://github.com/Comfy-Org/ComfyUI/pull/17323) — Pytorch attention is no longer used for head dims above 256 on gfx11
- [MOSS memory peak](https://github.com/Comfy-Org/ComfyUI/pull/17338) — Lower peak memory when running MOSS
- [Proxy environment variables](https://github.com/Comfy-Org/ComfyUI/pull/17346) — The partner node client respects them

## v0.42.4 — October 22, 2026

**Partner Node Updates**

- [VEED Fabric 1.0](https://github.com/Comfy-Org/ComfyUI/pull/17242) — Turn a still photo and a speech track into a talking, lip-synced video
- [VEED Lipsync 2.0](https://github.com/Comfy-Org/ComfyUI/pull/17242) — Re-sync a speaker’s mouth in footage you already shot to a new speech track
- [VEED Remove Video Background and Clean Audio](https://github.com/Comfy-Org/ComfyUI/pull/17242) — Cut a subject out of a video with an alpha matte, and clean the speech in an audio or video soundtrack
- [Mirelo SFX 2.0](https://github.com/Comfy-Org/ComfyUI/pull/17265) — Sound effects from a text prompt, or timed to the action in a video
- [Krea 3 Image ultra thinking mode](https://github.com/Comfy-Org/ComfyUI/pull/17260) — A slower, higher-quality mode that generates several candidates and returns the best one

**Bug Fixes**

- [HeyGen Voice 1.0 price badge](https://github.com/Comfy-Org/ComfyUI/pull/17257) — The node now shows the current price

**Improvements**

- [Templates v0.11.94](https://github.com/Comfy-Org/ComfyUI/pull/17268)

## v0.42.3 — October 21, 2026

**Partner Node Updates**

- [Bria FIBO 2.0](https://github.com/Comfy-Org/ComfyUI/pull/17229) — FIBO 2.0 text-to-image and Edit Turbo image editing nodes
- [HeyGen Voice 1.0](https://github.com/Comfy-Org/ComfyUI/pull/17043) — Instant voice cloning and text to speech

**Improvements**

- [MiniMax-H3 PDD head LoRAs](https://github.com/Comfy-Org/ComfyUI/pull/17239) — Single-head LoRAs now apply to the PDD head banks
- [Templates v0.11.93](https://github.com/Comfy-Org/ComfyUI/pull/17238)

## v0.42.2 — October 20, 2026

**New Open-Source Model Support**

- [MOSS-Image Color and Depth Control](https://github.com/Comfy-Org/ComfyUI/pull/17206) — Compose with a flat color map and a depth map, with the depth map generated in a subgraph

**Partner Node Updates**

- [Clarity AI Crystal Video Upscaler](https://github.com/Comfy-Org/ComfyUI/pull/17192) — Upscale video with the Crystal AI node
- [FLUX 3 Max](https://github.com/Comfy-Org/ComfyUI/pull/17202) — and **FLUX 3 Video** 2K/4K resolutions ( [#17200](https://github.com/Comfy-Org/ComfyUI/pull/17200))
- [Partner node sign-in tokens](https://github.com/Comfy-Org/ComfyUI/pull/16943) — Renewed the partner-node session tokens

**Workflow Templates**

- [Templates v0.11.92](https://github.com/Comfy-Org/ComfyUI/pull/17234)

## v0.42.1 — October 19, 2026

**Bug Fixes**

- [Graph cleanup](https://github.com/Comfy-Org/ComfyUI/pull/17178) — Synchronize model-prefetch graph cleanups so repeated runs release memory reliably

## v0.42.0 — October 18, 2026

**New Open-Source Model Support**

- [MOSS-Image](https://github.com/Comfy-Org/ComfyUI/pull/17095) — Native support for text to image and layout-guided generation, with strong bilingual text rendering
- [MOSS-Image layout prompts](https://github.com/Comfy-Org/ComfyUI/pull/17099) — Fused situ attention for MOSS-Image, plus layout prompts driven by bounding boxes

**Partner Node Updates**

- [Quiver Arrow 1.x retired](https://github.com/Comfy-Org/ComfyUI/pull/17102) — Removed the retired Arrow 1.x models from the Quiver nodes

**Improvements**

- [Qwen 3.x performance](https://github.com/Comfy-Org/ComfyUI/pull/17007) — Faster text generation for the Qwen 3.x family
- [Qwen3.5 embeddings](https://github.com/Comfy-Org/ComfyUI/pull/17159) — Load embedding models on Qwen3.5
- [PDD baked-in checkpoints](https://github.com/Comfy-Org/ComfyUI/pull/17157) — Support models that ship PDD baked into the weights
- [3D remeshing](https://github.com/Comfy-Org/ComfyUI/pull/16805) — with a solid-mode crash fix ( [#17140](https://github.com/Comfy-Org/ComfyUI/pull/17140))
- [Frontend 1.55.18](https://github.com/Comfy-Org/ComfyUI/pull/16859) — , ARM Linux execution ( [#17139](https://github.com/Comfy-Org/ComfyUI/pull/17139)), webcam node fix ( [#17144](https://github.com/Comfy-Org/ComfyUI/pull/17144)), text-generation cleanup fix ( [#17169](https://github.com/Comfy-Org/ComfyUI/pull/17169))

## v0.41.1 — October 15, 2026

**Partner Node Updates**

- [Krea 3 Image](https://github.com/Comfy-Org/ComfyUI/pull/17067) — Text-to-image and image editing in one node, with up to 8 reference images, 1K or 2K output, and a precise edit mode that leaves the rest of the image unchanged

**Workflow Templates**

- [Templates v0.11.85](https://github.com/Comfy-Org/ComfyUI/pull/17068) — Updated the bundled workflow templates. The Krea 3 templates from v0.11.84 now run with the new node:
- [Krea 3: Text to Image](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/api_krea3_t2i.json) — Generate one image from a text prompt
- [Krea 3: Image Edit](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/api_krea3_image_edit.json) — Change only the areas you describe while the rest of the image stays untouched

## v0.41.0 — October 15, 2026

**New Open-Source Model Support**

- [FLUX.3 Image Klein](https://github.com/Comfy-Org/ComfyUI/pull/17064) — Native support for the base and step-distilled checkpoints, with the Qwen3-VL-4B text encoder and the existing Flux2 VAE

**New Node Updates**

- [FLUX.3 Layout Prompt](https://github.com/Comfy-Org/ComfyUI/pull/17064) — Appends boxes from Create Bounding Boxes to the prompt as a FLUX.3 layout table
- [Set Reference Multi Latent](https://github.com/Comfy-Org/ComfyUI/pull/17009) — Give a model several reference latents from one node, with [optional image inputs](https://github.com/Comfy-Org/ComfyUI/pull/17053)
- [Convert SDR to HDR](https://github.com/Comfy-Org/ComfyUI/pull/16990) — Converts standard dynamic range images to HDR
- [Latent size nodes](https://github.com/Comfy-Org/ComfyUI/pull/16093) — Get Image/Video Latent Size and Get Audio Latent Size report latent dimensions for overlap and mask setups

**Performance & Stability**

- [MiniMax-H3 LightVAE](https://github.com/Comfy-Org/ComfyUI/pull/17049) — Support for the lightx2v LightVAE, plus loading the VAE encoder and decoder separately

**Developer Experience**

- [Default workflow route](https://github.com/Comfy-Org/ComfyUI/pull/16956) — The default workflow now ships with core and is served at `GET /default_workflow`

**Workflow Templates**

- [Templates v0.11.84](https://github.com/Comfy-Org/ComfyUI/pull/17065) — Updated the bundled workflow templates, with these new templates:
- [Flux.3 Image Klein: Text to Image](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/image_flux3_klein_t2i.json) — Generate an image from a text prompt with the base checkpoint
- [Flux.3 Image Klein: Image Edit](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/image_flux3_klein_image_edit.json) — Edit one input image with two text prompts
- [Flux.3 Image Klein Distilled: Text to Image](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/image_flux3_klein_distilled_t2i.json) — 15 sampling steps with no classifier-free guidance
- [Flux.3 Image Klein Distilled: Image Edit](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/image_flux3_klein_distilled_image_edit.json) — Edit one input image with a single text prompt

## v0.40.0 — October 13, 2026

**New Open-Source Model Support**

- [Qwen-Image 2.1 Turbo](https://github.com/Comfy-Org/workflow_templates/pull/1328) — The 8-step accelerated Qwen-Image 2.1 checkpoint, with new text-to-image and image edit templates

**New Node Updates**

- [LoRA stack loaders](https://github.com/Comfy-Org/ComfyUI/pull/16309) — Apply several LoRAs in order from one node, each with its own file, strength, and on/off switch, to either the diffusion model or the text encoder
- [Camera Angle](https://github.com/Comfy-Org/ComfyUI/pull/16251) — Pick a horizontal angle, vertical angle, and zoom to output a `camera_info` and a plain-English shot description for prompts
- [Create Camera Info](https://github.com/Comfy-Org/ComfyUI/pull/14964) — Build a `camera_info` in orbit, look-at, or quaternion mode for Render Splat and the other 3D camera nodes
- [Latent Operation Blend](https://github.com/Comfy-Org/ComfyUI/pull/16923) — A new blend operation, plus start and end percent on `LatentApplyOperationCFG`
- [LoRA attention config](https://github.com/Comfy-Org/ComfyUI/pull/16880) — LoRAs can replace a model’s per-layer attention config, so turbo LoRAs can switch layers to sol or kitchen attention

**Partner Node Updates**

- [Fish Audio Drama 3](https://github.com/Comfy-Org/ComfyUI/pull/16999) — Fish Audio’s voice direction model on the Text to Speech node, with plain-language directions, word tags, and up to 5 voices
- [Higgsfield Genjutsu Motion Transfer](https://github.com/Comfy-Org/ComfyUI/pull/16913) — Rebuild the cast, location, and style of a video from reference images while keeping its motion and audio
- [HeyGen Video 1.0](https://github.com/Comfy-Org/ComfyUI/pull/16876) — Added 2K resolution to the HeyGen Video 1.0 nodes

**Performance & Stability**

- [Qwen-Image 2.1 low VRAM](https://github.com/Comfy-Org/ComfyUI/pull/16870) — comfy-aimdo 0.5.6 and fewer compiler rogues when the KV cache is offloaded to CPU
- [Qwen 3.5 LLM](https://github.com/Comfy-Org/ComfyUI/pull/16820) — Faster in low VRAM conditions
- [Qwen 3.5 MTP](https://github.com/Comfy-Org/ComfyUI/pull/16922) — MTP decoding now also runs on prompts that contain images
- [comfy\_attention](https://github.com/Comfy-Org/ComfyUI/pull/16806) — Extended to the remaining models, and [model files can now use kitchen sol attention](https://github.com/Comfy-Org/ComfyUI/pull/16831)
- [AMD gfx1151](https://github.com/Comfy-Org/ComfyUI/pull/16726) — Faster attention when keys and values do not fit in L2 cache
- [Saved EXR](https://github.com/Comfy-Org/ComfyUI/pull/16948) — EXR files are now saved with compression
- [GLB textures](https://github.com/Comfy-Org/ComfyUI/pull/16867) — Faster saving with PNG compression level 4
- [3D outputs](https://github.com/Comfy-Org/ComfyUI/pull/16200) — Every 3D node now reports its models as a standard `3d` output item
- [cryptography removed](https://github.com/Comfy-Org/ComfyUI/pull/16988) — Dropped the cryptography package dependency

**Bug Fixes**

- [Bypass LoRAs](https://github.com/Comfy-Org/ComfyUI/pull/16862) — Fixed bypass LoRAs on fused Linear paths
- [Qwen 3.5 MTP offload](https://github.com/Comfy-Org/ComfyUI/pull/16877) — Fixed MTP embedding offload
- [MiniMax-H3 single images](https://github.com/Comfy-Org/ComfyUI/pull/16881) — Single images are now decoded as the first latent of a clip
- [Half float video](https://github.com/Comfy-Org/ComfyUI/pull/16949) — Fixed loading half float files with PyAV
- [Dynamic inputs](https://github.com/Comfy-Org/ComfyUI/pull/16377) — Validation and lazy execution now work with dynamic inputs
- [Asset dates](https://github.com/Comfy-Org/ComfyUI/pull/16810) — Scanned assets are dated by their file modification time

**Asset Library**

- [Enable flag](https://github.com/Comfy-Org/ComfyUI/pull/16929) — The asset system stays off unless ComfyUI starts with `--enable-assets`, and the output folder is scanned again when it is on
- [Windows portable](https://github.com/Comfy-Org/ComfyUI/pull/16928) — The asset system is on by default in the Windows standalone build
- [Asset export API](https://github.com/Comfy-Org/ComfyUI/pull/16578) — The asset export API now works locally
- [Video metadata](https://github.com/Comfy-Org/ComfyUI/pull/15180) — Video metadata is extracted on ingest and scan
- [EXR previews](https://github.com/Comfy-Org/ComfyUI/pull/16898) — Previews for EXR assets, written by `SaveImageAdvanced` for outputs

**Developer Experience**

- [Prompt metadata](https://github.com/Comfy-Org/ComfyUI/pull/16763) — Attach metadata to a prompt’s websocket messages and [preview image frames](https://github.com/Comfy-Org/ComfyUI/pull/16809)
- [Custom node governance](https://github.com/Comfy-Org/ComfyUI/pull/16167) — Governed builds can restrict ComfyUI to approved custom node packs; normal installs are unchanged
- [Content Security Policy](https://github.com/Comfy-Org/ComfyUI/pull/15565) — The CSP now allows `blob:` and `data:` sources

**Installation**

- [ARM64 NVIDIA portable](https://github.com/Comfy-Org/ComfyUI/pull/16985) — A new Windows portable build for ARM64 devices with NVIDIA GPUs

**Workflow Templates**

- [Templates v0.11.82](https://github.com/Comfy-Org/ComfyUI/pull/17001) — Updated the bundled workflow templates, with these new templates:
- [Qwen Image 2.1 Turbo: Text to Image](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/image_qwen_image_2_1_turbo_t2i.json) — 1024×1024 images in 8 sampling steps, with an optional Qwen 3.5 prompt enhancer
- [Qwen Image 2.1 Turbo: Image Edit](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/image_qwen_image_2_1_turbo_image_edit.json) — Edit an image from two reference images with the Turbo checkpoint
- [LTX-2.5 DFR: Image to Video](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/video_ltx2_5_dfr_i2v.json) — Three-stage image-to-video with spatial and optional temporal upscaling, plus audio generated in the same pass
- [Higgsfield Genjutsu: Motion Transfer](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/api_higgsfield_genjutsu_motion_transfer.json) — Recast a video from 1 to 8 reference images while keeping its motion, camera movement, timing, and audio
- [Fish Audio Drama 3: Two-Speaker Dialogue](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/api_fishaudio_drama3_dialogue.json) — A dialogue scene between two voices in one script
- [Fish Audio Drama 3: Directed Performance](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/api_fishaudio_drama3_directed.json) — A single voice directed with plain-language directions and word tags
- The Luma Ray 2 image-to-video and text-to-video templates are deprecated, following the [R

## v0.39.2 — October 8, 2026

**Partner Node Updates**

- [Kling Virtual Try-On](https://github.com/Comfy-Org/ComfyUI/pull/16844) — Dress a person in a clothing item from a garment image, preserving their face and pose
- [Clarity AI Crystal Upscaler](https://github.com/Comfy-Org/ComfyUI/pull/16817) — Faithful image upscaling with a scale factor up to 200x and adjustable detail reconstruction
- [Vidu Q4 Preview](https://github.com/Comfy-Org/ComfyUI/pull/16849) — Image-to-video and reference-to-video nodes with 540p to 4K output and synchronized audio
- [Quiver SVG](https://github.com/Comfy-Org/ComfyUI/pull/16775) — New V2 text-to-SVG and image-to-SVG nodes with per-model inputs; the original Quiver nodes are deprecated

**Workflow Templates**

- [Templates v0.11.78](https://github.com/Comfy-Org/ComfyUI/pull/16851) — Updated the bundled workflow templates

## v0.39.1 — October 7, 2026

**Partner Node Updates**

- [Nano Banana 2.1](https://github.com/Comfy-Org/ComfyUI/pull/16822) — Text-to-image and image editing in one node, with 1K to 4K output, three thinking levels, and up to 14 reference images

## v0.39.0 — October 5, 2026

**New Node Updates**

- [DynamicGroup widget input](https://github.com/Comfy-Org/ComfyUI/pull/16260) — Custom nodes can declare a repeatable group of widget inputs, such as LoRA rows and their strengths

**Partner Node Updates**

- [Eleven v4 and v4 Turbo](https://github.com/Comfy-Org/ComfyUI/pull/16737) — New ElevenLabs speech and dialogue models on the text-to-speech and text-to-dialogue nodes
- [Luma Ray 2](https://github.com/Comfy-Org/ComfyUI/pull/16741) — The Ray 2 nodes are deprecated and will be removed on October 24
- [GPT Image 2 background](https://github.com/Comfy-Org/ComfyUI/pull/16744) — Removed the transparent background option

**Performance & Stability**

- [Save EXR](https://github.com/Comfy-Org/ComfyUI/pull/16706) — Added 16-bit float output, now the default bit depth for the `exr` option
- [Save Video](https://github.com/Comfy-Org/ComfyUI/pull/16663) — Higher quality default encoding, CRF 18 on h264 and CRF 24 on AV1
- [MiniMax-H3 VRAM](https://github.com/Comfy-Org/ComfyUI/pull/16677) — Lower peak VRAM by releasing embedding temporaries before the blocks
- [MiniMax-H3 VAE](https://github.com/Comfy-Org/ComfyUI/pull/16657) — Support for the LynnReal light H3 VAE
- [Integrated GPUs](https://github.com/Comfy-Org/ComfyUI/pull/16746) — Pinned memory is now disabled automatically
- [comfy\_attention](https://github.com/Comfy-Org/ComfyUI/pull/16766) — Extended to more model families
- [Asset library](https://github.com/Comfy-Org/ComfyUI/pull/16719) — Scans now report CPU and paused time and classify failures

**Bug Fixes**

- [Asset scans](https://github.com/Comfy-Org/ComfyUI/pull/16696) — Prune and offline marking now run in short batches so saves are not locked out
- [Asset uploads](https://github.com/Comfy-Org/ComfyUI/pull/16722) — Uploads are copied into place when the destination is on another volume

**Command Line**

- [Launch flags](https://github.com/Comfy-Org/ComfyUI/pull/16672) — Added `--offline` and `--disable-partner-nodes`; `--disable-api-nodes` is deprecated

**Workflow Templates**

- [Templates v0.11.76](https://github.com/Comfy-Org/ComfyUI/pull/16739) — Updated the bundled workflow templates

## v0.38.2 — October 2, 2026

**Partner Node Updates**

- [FLUX 3 Image](https://github.com/Comfy-Org/ComfyUI/pull/16716) — BFL’s FLUX 3 image model for text-to-image, image editing, and bounding box control
- [Grok Imagine Video 1.5 Lite](https://github.com/Comfy-Org/ComfyUI/pull/16721) — A lower-cost tier on the Grok video node

## v0.38.1 — September 30, 2026

**Partner Node Updates**

- [Ideogram 4.5](https://github.com/Comfy-Org/ComfyUI/pull/16689) — Text-to-image, edit, and precise edit nodes for the new model
- [HeyGen Video 1.0](https://github.com/Comfy-Org/ComfyUI/pull/16695) — Reference-to-video and image-to-video nodes
- [Claude Sonnet 5.5](https://github.com/Comfy-Org/ComfyUI/pull/16647) — Added to the Claude node

**Bug Fixes**

- [Qwen-Image 2.1 cache](https://github.com/Comfy-Org/ComfyUI/pull/16667) — Fixed a crash when selecting int8 or int4 cache

## v0.38.0 — September 29, 2026

**New Open-Source Model Support**

- [Ming Image 0.1 Design](https://github.com/Comfy-Org/ComfyUI/pull/16482) — A 6B text-to-image model for text-heavy design layouts, with transparent RGBA output
- [MiniMax-H3 Fun ControlNet Union 2.0](https://github.com/Comfy-Org/ComfyUI/pull/16471) — Combine multiple control conditions in one H3 generation
- [ID-V2V](https://github.com/Comfy-Org/ComfyUI/pull/15139) — Identity-preserving video-to-video on Wan 2.1 and VACE based models
- [Qwen-Image 2.1 ControlNet](https://github.com/Comfy-Org/ComfyUI/pull/16519) — Union Fun ControlNet support for Qwen-Image 2.1 editing
- [Qwen-Image 2.1 tiny VAE](https://github.com/Comfy-Org/ComfyUI/pull/16552) — A tiny VAE for faster previews and lower memory use

**New Node Updates**

- [Convert Image Color Space](https://github.com/Comfy-Org/ComfyUI/pull/16541) — Added the LogC3 and ACEScct HDR color spaces
- [w6a8 quantization](https://github.com/Comfy-Org/ComfyUI/pull/16483) — Added support for the w6a8 format
- [JsonExtractString](https://github.com/Comfy-Org/ComfyUI/pull/16439) — Parses JSON that is wrapped in a prefix or a suffix
- [Per-block attention](https://github.com/Comfy-Org/ComfyUI/pull/16419) — Model files can declare which attention implementation each block uses

**Partner Node Updates**

- [Seedance 2.5 Draft mode](https://github.com/Comfy-Org/ComfyUI/pull/16529) — Renders a fast 480p preview whose `draft_task_id` drives the 1080p final render
- [Seedream 5.0 Flash](https://github.com/Comfy-Org/ComfyUI/pull/16522) — A faster, lower-cost model on the Seedream node, and the Pro max resolution now reaches 4.62MP
- [GPT-6 Sol and Luna](https://github.com/Comfy-Org/ComfyUI/pull/16520) — Two lower-cost GPT-6 tiers on the OpenAI Chat node
- [Sora nodes removed](https://github.com/Comfy-Org/ComfyUI/pull/16609) — The retired Sora video nodes are gone from ComfyUI

**Performance & Stability**

- [Async weight offload on NPU](https://github.com/Comfy-Org/ComfyUI/pull/16057) — The async weight offload path now runs on Ascend NPU devices
- [ACE-Step 1.5](https://github.com/Comfy-Org/ComfyUI/pull/16461) — CUDA graphs and the memory compiler on the autoregressive model
- [Yue2 AR](https://github.com/Comfy-Org/ComfyUI/pull/16626) — Faster autoregressive generation for Yue2
- [SeedVR2](https://github.com/Comfy-Org/ComfyUI/pull/16530) — Optimized video upscaling
- [Fast disk detection](https://github.com/Comfy-Org/ComfyUI/pull/16425) — Extended to all model loaders
- [Asset scans](https://github.com/Comfy-Org/ComfyUI/pull/16546) — Asset scans and output rescans no longer block the UI on large libraries
- [Lumina models](https://github.com/Comfy-Org/ComfyUI/pull/16515) — Lower memory usage and `comfy_attention` support
- [torchaudio removed](https://github.com/Comfy-Org/ComfyUI/pull/16457) — Dropped the torchaudio dependency

**Bug Fixes**

- [ImageUpscaleWithModel](https://github.com/Comfy-Org/ComfyUI/pull/16500) — No longer crashes on RGBA images, and transparency survives the upscale
- [Qwen VL preprocessing](https://github.com/Comfy-Org/ComfyUI/pull/16548) — Fixed a crash on 4-channel RGBA reference images
- [MiniMax-H3 VAE](https://github.com/Comfy-Org/ComfyUI/pull/16485) — Fixed an `rms_rope` crash on offloaded `qk_norm_scale`
- [HDR output](https://github.com/Comfy-Org/ComfyUI/pull/16565) — Fixed HDR output with negative values in Convert Image Color Space

**Workflow Templates**

- [Templates v0.11.70](https://github.com/Comfy-Org/ComfyUI/pull/16557) — Updated the bundled workflow templates

## v0.37.2 — September 23, 2026

**Partner Node Updates**

- [Recraft V4.1 Flash](https://github.com/Comfy-Org/ComfyUI/pull/16501) — A faster, lower-cost option on the Recraft V4 text-to-image node
- [Claude Opus 5.5](https://github.com/Comfy-Org/ComfyUI/pull/16479) — Added to the Claude node
- [Quiver Arrow 2](https://github.com/Comfy-Org/ComfyUI/pull/16478) — Arrow 2 models with reasoning effort control on the SVG nodes

**New Node Updates**

- [Generate Text](https://github.com/Comfy-Org/ComfyUI/pull/16442) — `system_prompt` replaces the chat template system turn, plus a thinking output

## v0.37.1 — September 22, 2026

**Partner Node Updates**

- [HY Image 3.5 Preview](https://github.com/Comfy-Org/ComfyUI/pull/16462) — Text-to-image and image edit with up to 5 reference images, native 2K output

## v0.37.0 — September 21, 2026

**New Open-Source Model Support**

- [Qwen-Image-2.1](https://blog.comfy.org/p/qwen-image-21-in-comfyui-open-weight) — Native 2K generation and editing with an alpha channel and multi-image references
- [MoGe 3](https://github.com/Comfy-Org/ComfyUI/pull/16381) — Fine-detail geometry estimation from a single image, with ViT-L and ViT-g checkpoints

**New Node Updates**

- [YuE2 CFG](https://github.com/Comfy-Org/ComfyUI/pull/16373) — Added CFG control to the YuE2 Generate Music node
- [Empty Latent Image](https://github.com/Comfy-Org/ComfyUI/pull/16384) — Default width and height are now 1024

**Partner Node Updates**

- [GPT Image 2](https://github.com/Comfy-Org/ComfyUI/pull/16366) — Added a transparent background option
- [Meshy 7.1](https://github.com/Comfy-Org/ComfyUI/pull/16412) — Added Meshy 7.1 on Meshy 3D nodes
- [Tripo P2 outputs](https://github.com/Comfy-Org/ComfyUI/pull/16369) — Refuse P2 runs that would write an empty GLB or FBX

**Performance & Stability**

- [Auto fast-disk](https://github.com/Comfy-Org/ComfyUI/pull/16333) — Auto-enable `--fast-disk` on fast NVMe, plus Aimdo 0.5.5 and `--disable-fast-disk`
- [Qwen text encoders](https://github.com/Comfy-Org/ComfyUI/pull/15623) — CUDA graphs and W4A8 GEMV for Qwen3, 3.5, and 3.8
- [Dynamic VRAM text encoder](https://github.com/Comfy-Org/ComfyUI/pull/16374) — Keep the text encoder on GPU when dynamic VRAM is on
- [Wan VRAM](https://github.com/Comfy-Org/ComfyUI/pull/16418) — Lower peak VRAM with comfy-kitchen attention

**Bug Fixes**

- [ACE-Step VAE](https://github.com/Comfy-Org/ComfyUI/pull/16405) — Fix VAE decode crashes on non-bf16 GPUs
- [MiniMax Music 3](https://github.com/Comfy-Org/ComfyUI/pull/16428) — Fix noisy output when CUDA graphs are enabled

## v0.36.0 — September 15, 2026

**New Open-Source Model Support**

- [FastVideo FastH3](https://cloud.comfy.org/?template=video_fastvideo_fasth3_i2v) — FastVideo 8-step distilled MiniMax H3 for text-to-video and image-to-video with native audio
- [Marigold V2](https://github.com/Comfy-Org/ComfyUI/pull/16232) — Depth, surface normal, and albedo estimation from a single image
- [YuE2](https://github.com/Comfy-Org/ComfyUI/pull/16250) — Music generation from style prompts and lyrics

**New Node Updates**

- [Video Concatenate](https://github.com/Comfy-Org/ComfyUI/pull/16267) — Join multiple video clips end to end
