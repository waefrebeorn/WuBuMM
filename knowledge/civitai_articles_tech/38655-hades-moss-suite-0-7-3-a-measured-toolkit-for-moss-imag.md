# HaDeS MOSS Suite 0.7.3: a measured toolkit for MOSS-Image in ComfyUI

_query: ComfyUI_

MOSS-Image arrived this autumn. [OpenMOSS](https://github.com/OpenMOSS/MOSS-Image) released it under Apache 2.0, in two flavours: SFT (polished) and Base (more varied). It is a 42-layer single-stream DiT. The text encoder is Qwen3.5-9B, so it reads natural language, not tag soup. Images decode through the FLUX.2 VAE. It renders legible text, follows layouts and handles photographs well. ComfyUI has supported it natively since 0.42, with the weights packaged by [Comfy-Org](https://huggingface.co/Comfy-Org/MOSS-Image).

The HaDeS MOSS Suite is a free, MIT-licensed node pack built around that model: loading, merging, LoRA work, few-step sampling, prompt writing, layout, control, saving and metadata. It follows one rule throughout: every recommendation in a tooltip or document comes from a measurement, logged with its prompts, seeds and settings in a public [measurement log](https://github.com/Devildonia/HaDeS-MOSS-Suite/blob/main/tools/RESULTS.md). Where something has not been measured, the node says so.

Version 0.7.3 is now on the Comfy Registry.

What is inside?

LOAD, MERGE AND SAVE MODELS.

MOSS Loader: model, text encoder and VAE in one node. It stops with a clear error when a file is not the MOSS-Image one it expects.

MOSS Model Block Merger: merges two MOSS-Image models (for example SFT and Base) with one ratio per group of six layers, plus the text embedder, the time modulation and the input / output parts. The merge is a lazy patch: no second copy of the model sits in RAM.

MOSS Multi-Model Merger: TIES, DARE, DARE-TIES, Model Stock and SLERP across several models.

MOSS Model Saver: saves to bf16 (with stochastic rounding, so subtle LoRAs survive baking), float32 or int8 ConvRot in Comfy-Org's own layout (about 5.4 GB). It can embed the model's full recipe in the file.

MOSS Metadata Reader: shows what a model or LoRA file says about itself, and follows its recipe back to its source files.

LORAS.

MOSS Multi-LoRA: any number of LoRAs in one node, with a searchable picker and a strength per layer group.

MOSS LoRA Block Weight, LoRA Extractor, LoRA Merger and LoRA Resize: apply a LoRA to chosen layers, extract a LoRA from a finetune, merge two LoRAs into one, or shrink a LoRA's rank. Each reports how much of the original it keeps.

GENERATE.

MOSS Prompt Enhancer: writes a detailed caption or a full layout from a short idea, using MOSS-Image's own text encoder, so no extra language model is loaded. It reads Danbooru-style tag lists too, and writes count tags such as 1girl as adults unless you give an age. It also encodes a reference image for MOSS-Image edit LoRAs.

MOSS Layout Editor and Layout Compiler: draw boxes for objects and text on a canvas, and get a layout prompt with a latent of the right size.

MOSS Control (color / depth): depth and flat-color control with the MOSS-Image control adapter. It resizes the maps before encoding, unlike the core node, which encodes first and resizes the latents afterwards.

MOSS Latent and MOSS KSampler: official template settings by default, an optional flow shift and skip-layer guidance, and a turbo input for few-step LoRAs. New in 0.7.3: an exact denoise mode, so denoise moves smoothly even at 4 to 8 steps.

CHECK AND PUBLISH.

MOSS Suite Telemetry: every Suite node writes its real settings to an info output. Telemetry reads them and checks the whole pipeline against what was measured: canvas mismatches, a turbo LoRA outside its trained settings, a denoise that silently starts from pure noise, quantized models in a merge, and more.

MOSS Image Saver: PNGs with A1111-style parameters (prompt, sampler, steps, CFG, seed, model and LoRA hashes), the format Civitai reads to link resources. The ComfyUI workflow is embedded too.

Highlights, with the numbers behind them.

All figures are from the measurement log, on an RTX 5090 unless stated otherwise.

Where few-step LoRAs work. The community [4-step distillation LoRA](https://huggingface.co/akhaliq/MOSS-Image-SFT-4-steps) cut 1024 × 1024 generation from 15.1 s (the 25-step template) to 1.5 s, and acts mainly on layers 24 to 41. Cut to those layers at rank 2, a 3.6 MB file replaced a 1189 MB DMD2 LoRA on the nine test images.

Our own turbo LoRAs. [HaDeS MOSS Turbo, Turbo Diverse and Turbo 8-steps](https://huggingface.co/DeVilDoNia/HaDeS-MOSS-Turbo) are about 3.4 MB each and were trained with the Suite's own scripts, with no image dataset.

int8 has a cost. On an RTX 5090, int8 halves VRAM but runs 57% slower than bf16 at 1024 px. The Loader and Telemetry say so; most people expect int8 to be faster.

Bias, measured. On a neutral prompt ("photograph of a woman sitting in a café", 16 seeds), SFT gave about 10 of 16 East Asian faces and Base about 2 to 3. Asked for a specific appearance, both followed it every time. We publish such counts for our own models too.

CHECKED INDEPENDENTLY. 

The Japanese blog lilting channel tested the Suite on an Apple M1 Max:

[Speeding Up MOSS-Image to 50s on M1 Max and Building a Standalone Model with HaDeS MOSS Suite](https://lilting.ch/en/articles/hades-moss-suite-comfyui-m1-max) reproduced our layer 24–41 and rank-2 results closely, with our own evaluation script (for layers 24–41, a composition difference of 3.06 against our 2.8). The author also baked the reduced LoRA into a single int8 model with the Model Saver. Generation dropped from about 10 minutes to about 50 seconds per image.

[Refining Anima Character Art with MOSS-Image 4-Step I2I](https://lilting.ch/en/articles/moss-image-4step-i2i-anima-m1-max) found that at four steps the standard denoise control moves in jumps. That finding led directly to the new Telemetry warning and the exact denoise mode in 0.7.3.

MODELS BUILT WITH THE SUITE.

HaDeS MOSS v0.9.4 Turbo 

([Civitai](https://civitai.red/models/3046753/hades-moss-turbo) · 

[Hugging Face](https://huggingface.co/DeVilDoNia/HaDeS-MOSS-v0.9.4-Turbo)) 

It is a single-file, eight-step checkpoint built on MOSS-Image Base with three LoRAs baked in using the Model Saver. Its model card lists what was measured:

it renders cleanly from 6 to 50 steps and up to CFG 3;

more steps give a different image, not a refined one;

it has a known appearance bias on neutral prompts.

HOW TO INSTALL?

ComfyUI Manager / Comfy Registry: search for HaDeS MOSS Suite hades-moss-suite).

Or by hand: git clone https://github.com/Devildonia/HaDeS-MOSS-Suite into ComfyUI/custom_nodes.

There are no extra Python dependencies. You need a ComfyUI with MOSS-Image support (tested on 0.43.0) and the weights from [Comfy-Org/MOSS-Image](https://huggingface.co/Comfy-Org/MOSS-Image): a diffusion model, qwen3.5_9b as the text encoder and flux2-vae. Example workflows ship with the pack, covering Turbo, Turbo 8 steps with upscale, Prompt Enhancer, Layout Editor, Layout Poster, Control, LoRA Toolkit, and Merge, Save and Telemetry. They are also some simple and easy examples on Civitai: [HaDeS MOSS Suite workflows](https://civitai.red/models/3039368/hades-moss-suite-workflows).

LINKS:

Suite on GitHub: [Devildonia/HaDeS-MOSS-Suite](https://github.com/Devildonia/HaDeS-MOSS-Suite). The measurement log is tools/RESULTS.md, and the changelog lists everything new in 0.7.3.

Turbo LoRAs: [DeVilDoNia/HaDeS-MOSS-Turbo](https://huggingface.co/DeVilDoNia/HaDeS-MOSS-Turbo) or [Civitai](https://civitai.com/models/3038322/hades-moss-turbo)

Example workflows on Civitai: [HaDeS MOSS Suite workflows](https://civitai.red/models/3039368/hades-moss-suite-workflows)

Model: HaDeS MOSS v0.9.4 Turbo on [Civitai](https://civitai.red/models/3046753/hades-moss-turbo) and [Hugging Face](https://huggingface.co/DeVilDoNia/HaDeS-MOSS-v0.9.4-Turbo)

MOSS-Image: [OpenMOSS/MOSS-Image](https://github.com/OpenMOSS/MOSS-Image) · [Comfy-Org/MOSS-Image](https://huggingface.co/Comfy-Org/MOSS-Image)

Sister project for Anima: [HaDeS Anima Suite](https://github.com/Devildonia/HaDeS-Anima-Suite)

Feedback, bug reports and your own measurements are welcome on GitHub.

HaDeS
