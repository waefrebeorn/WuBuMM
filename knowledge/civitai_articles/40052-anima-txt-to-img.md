# Anima - TXT to IMG

Step-by-Step Guide Series: Anima - TXT to IMG WorkflowThis article accompanies this workflow: link

This guide is intended to be as simple as possible, and certain terms will be simplified.

Workflow descriptionThis workflow creates an anime picture from a text description with Anima. Anima understands Danbooru-style tags, plain sentences, or both. It ships with the Turbo mode on for fast results (12 steps); turn it off for the full quality. A Detail Refiner and a SeedVR2 upscaler can polish and enlarge the result, and LoRAs can add a character or a style.

Prerequisites📂 Files (manual version)Diffusion model — pick one for your VRAM : bf16, Q8, Q6, Q5, Q4, Q3

in ComfyUI/models/diffusion_models/Anima/

Text encoder : qwen_3_06b_base.safetensors

in ComfyUI/models/text_encoders/QWEN/

VAE : qwen_image_vae.safetensors

in ComfyUI/models/vae/

As many LoRAs as you like (optional) : like this one

in ComfyUI/models/loras/

The Anima Turbo LoRA is downloaded automatically the first time you use the Lightning Accelerator.

The SeedVR2 upscaler models are downloaded automatically the first time it runs.

With the auto version, the 📦 Bundle Auto-Loader downloads these files for you: skip this part.

📦 Only one custom node to install👉 ComfyUI-UmeAiRT-Toolkit — version 1.22.0 or newer

Don't forget to close the workflow and open it again once the nodes have been installed.

Usage

Everything is organized by color:

Green is what you want to create, also called prompt,

Red is what you don't want,

Yellow is all the parameters to adjust the image,

Blue are the model files used by the workflow,

Light blue are post-processing nodes,

Purple is for LoRA.

Nodes listPositive Prompt Input

Describe what you want to see. Anima understands Danbooru-style tags, plain sentences, or both. Start with "masterpiece, best quality, score_7, safe," then describe your picture in at least two sentences (or with tags in lowercase, with spaces instead of underscores). Very short prompts give unexpected results.

Negative Prompt Input

Write what you don't want to see, in the same form as the positive prompt.

Generation Settings

This node holds the settings of your generation. They depend largely on the model and on what you want to create.

Recommended for Anima:

any size between 512 × 512 and 1536 × 1536: the workflow uses 1536 × 1536, lower it if your GPU is slow,

the workflow has the Lightning Accelerator on Turbo (Anima) with 12 steps: CFG 1, for fast results (8 to 12 steps),

for the best quality, turn it Off and use 30 to 50 steps, CFG 4 to 5 (Anima's recommended settings),

sampler er_sde, scheduler simple (euler works well with Turbo).

The seed is the identification number of the random starting point of an image. With exactly the same settings, changing the seed gives you a new image.

LoRA 3x

LoRAs are "mini models" added on top of the base model to bring a character or a style. If you don't know what a LoRA is, just don't activate any.

Each slot has its own on/off toggle and strength. Need more? Click the "loras" connector on the left and add another LoRA node (LoRA 3x, LoRA 5x…): every LoRA node in the chain is loaded.

ANIMA Loader

Manual version only. Pick the files you downloaded (see the files list above): the diffusion model, the text encoders and the VAE.

📦 Bundle Auto-Loader

Auto version only. Choose the model and the version you want (precision / quantization): the files of that version are downloaded automatically the first time, then loaded.

⚡ Lightning Accelerator

Optional speed-up LoRA: fewer steps for a small quality cost. In pass-through mode the node does nothing.

Set it to Turbo (Anima) for fast results: it applies the Anima Turbo LoRA and sets the CFG to 1. Then use
8 to 12 steps in the Generation Settings. Leave it Off for the full Anima quality (30 to 50 steps, CFG 4 to 5).

Image Generator

The Image Generator runs the generation with everything connected to it. A live preview appears here while the image is being generated.

Detail Refiner

In pass-through mode, the node does nothing.
When enabled, it adds fine detail to the finished image with a light second pass. The strength slider sets how much it may change the picture.

SeedVR2 Upscale

High-quality SeedVR2 upscaler. In pass-through mode, the node does nothing. Its models are downloaded automatically the first time.

Image Saver

Once rendering is complete, the image appears here. It is saved with all its generation parameters, ready to be published and remixed on Civitai.

Now you're ready to create your image.

Just click the "Run" button to start. While the image is being generated, you'll see a live preview in the Image Generator.

All generated files are stored in ComfyUI/output/ANIMA/YYYY-MM-DD/YYYY-MM-DD-HHMMSS_SEED_xxxxx.png (xxxxx = 5 random characters).

☕ SupportThese guides and workflows are free and will stay free. If they helped you and you'd like to support the work, you can buy me a coffee on Ko-fi — thank you!

This guide is now complete. If you have any questions or suggestions, don't hesitate to post a comment.
