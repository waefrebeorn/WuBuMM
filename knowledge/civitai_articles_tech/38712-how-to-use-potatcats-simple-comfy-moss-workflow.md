# How to use potatcats simple Comfy MOSS workflow

_query: workflow_

How to use potatcats simple Comfy MOSS workflowI recommend setting browsing level to PG-13, for some reason comfyui nodes are too sexy and get that rating automatically. I dispute them, but that can take days.

In this article i will do fast showcase on how to use simple MOSS workflow. The workflow itself is simple and not necessarily the most beautiful or aesthetic.

Random tips:

If you want cleaner look, you can disable/enable wires from bottom right on comfyui.

Updates📫 V. 1.1

- Added spectrum MOSS-Image node for speeding the generation

- Added Load image for Bounding Boxes and IMG2IMG

- Some cleaning

📫 V. 1.0 Fix

- Fixed negpip not working for positive prompt

📫 V. 1.0

- Initial version

1. Custom nodesThe workflow uses minimal amount of custom nodes from popular nodepack. All of them can be installed via comfyui manager. 
1

Added on V1.1Moss Spectrumhttps://github.com/Rkkss/ComfyUI-Spectrum-MOSS

1.1 rgthreehttps://github.com/rgthree/rgthree-comfy

Nodes used from rgthree:

Power lora loader, for loading loras efficiently---

Any switch to save either 1st pass image (if 2nd pass is disabled) or 2nd pass image (if second pass is enabled) to reduce image saving.---

Fast groups bypasser for enabling/disabling features on the workflow

1.2 Comfyrollhttps://github.com/Suzie1/ComfyUI_Comfyroll_CustomNodes

Nodes used from Comfyroll:

Simple image upscaler, used for second pass latent. If you like some other upscaler, you can use that.

1.3 PPMhttps://github.com/pamparamm/ComfyUI-ppm

For creation of bounding boxes with nodes 1.0. The comfyui native only works with nodes 2.0. If you use nodes 2.0 you can replace it with that.

---

Negpip. Enables usage of weights with MOSS. example: (long hair:1.5)

2. How to useFast showcase on how to use

2.1 Loading models, loras, settingsOn left side of workflow you can load all necessary models and loras.

Fast groups bypasser to enable or disable 2nd pass and saving

2.2 Loading latentUnder the model loading you can find empty latent size. With this you decide the size of your image. It is used to size the bounding boxes and prompt.

2.3 Using bounding boxesYou can simply draw boxes to the bounding boxes and write to box what you want there to be.

You do not need to put all the prompt in the bounding boxes.

You can use the box to guide the generation with simple prompt.

Above the bounding boxes there is preview:

If you don't want to use bounding boxes, you can leave it empty and it does not hinder your generation.

2.4 Positive, negative and negpipFor positive prompt and negative prompt. With negpip you can use weights with MOSS model. exmple: (long hair:1.5).

2.5 1st pass1st pass of generation. Simple sampling

2.6 2nd pass2nd pass of generation. Has upscale and sampling with lower denoise.

2.7 Save imageSimple image saving that has switch for saving 1st pass OR 2nd pass, depending on if second pass is enabled.

2.8 IMG2IMG (Added on v1.1)You can load image and use it as reference latent for generation

You can enable IMG2IMG from the bypasser node

2.8 Load reference image to bounding boxes (Added on v1.1)Load image works for both IMG2IMG and reference for bounding boxes.
