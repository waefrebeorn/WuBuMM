# Anima - LoRA TESTER

Step-by-Step Guide Series: Anima - LoRA TESTER WorkflowThis article accompanies this workflow: link

This guide is intended to be as simple as possible, and certain terms will be simplified.

Workflow descriptionThis workflow shows how much a LoRA changes your images with Anima. It generates the same image four times — same prompt, same seed, same settings — with the LoRA at four strengths (0.4, 0.6, 0.8 and 1.0 by default), so you can see at a glance which strength works best. Each of the four LoRA 5x nodes can also hold other LoRAs, to compare LoRA combinations instead of strengths.

Prerequisites📂 Files (manual version)Diffusion model — pick one for your VRAM : bf16, Q8, Q6, Q5, Q4, Q3

in ComfyUI/models/diffusion_models/Anima/

Text encoder : qwen_3_06b_base.safetensors

in ComfyUI/models/text_encoders/QWEN/

VAE : qwen_image_vae.safetensors

in ComfyUI/models/vae/

As many LoRAs as you like (optional) : like this one

in ComfyUI/models/loras/

The Anima Turbo LoRA is downloaded automatically the first time you use the Lightning Accelerator.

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

30 to 50 steps, CFG 4 to 5: Anima's recommended settings,

sampler er_sde, scheduler simple (euler_a and dpmpp_2m_sde_gpu work too),

in a hurry? Set the Lightning Accelerator to Turbo (Anima) and use 8 to 12 steps: it sets the CFG to 1 for you.

The seed is the identification number of the random starting point of an image. With exactly the same settings, changing the seed gives you a new image.

LoRA 5x

LoRAs are "mini models" added on top of the base model to bring a character or a style. If you don't know what a LoRA is, just don't activate any.

Each slot has its own on/off toggle and strength. Need more? Click the "loras" connector on the left and add another LoRA node (LoRA 3x, LoRA 5x…): every LoRA node in the chain is loaded.

This workflow has four LoRA 5x nodes, one per test (LoRA 1 to LoRA 4). Put the LoRA you want to test in slot 1
of each node and turn it on: the strengths are already set to 0.4, 0.6, 0.8 and 1.0. To compare different LoRAs
instead, put a different LoRA in each node at the same strength.

ANIMA Loader

Manual version only. Pick the files you downloaded (see the files list above): the diffusion model, the text encoders and the VAE.

📦 Bundle Auto-Loader

Auto version only. Choose the model and the version you want (precision / quantization): the files of that version are downloaded automatically the first time, then loaded.

⚡ Lightning Accelerator

Optional speed-up LoRA: fewer steps for a small quality cost. In pass-through mode the node does nothing.

Set it to Turbo (Anima) for fast results: it applies the Anima Turbo LoRA and sets the CFG to 1. Then use
8 to 12 steps in the Generation Settings. Leave it Off for the full Anima quality (30 to 50 steps, CFG 4 to 5).

Image GeneratorThe Image Generator runs the generation with everything connected to it. A live preview appears here while the image is being generated.

The four Image Generators are folded at the bottom left (one per test): you don't need to open them.

Image Saver

Once rendering is complete, the image appears here. It is saved with all its generation parameters, ready to be published and remixed on Civitai.

Each test has its own Image Saver (LoRA 1 to LoRA 4), side by side so you can compare them. The file names end
with _LoRA1 to _LoRA4.

Now you're ready to create your image.

Just click the "Run" button to start. While the image is being generated, you'll see a live preview in the Image Generator.

All generated files are stored in ComfyUI/output/ANIMA/YYYY-MM-DD/YYYY-MM-DD-HHMMSS_SEED_LoRA1_xxxxx.png (xxxxx = 5 random characters).

Example result — UmeSky Anima at 0.4, 0.6, 0.8 and 1.0 (same prompt, same seed):

☕ SupportThese guides and workflows are free and will stay free. If they helped you and you'd like to support the work, you can buy me a coffee on Ko-fi — thank you!

This guide is now complete. If you have any questions or suggestions, don't hesitate to post a comment.
