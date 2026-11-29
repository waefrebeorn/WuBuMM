# Multiples LoRAS + ControlNet + DDetailer + Upscale + Save Image Metadata (v2.0)

_query: ControlNet_

Workflow based on adding multiple LoRAS according to your needs, mixing styles and designs leaving your image with a more original format

The workflow has Upscale resolution initial to 1024 x 1024 and metadata compatible with the Civitai website (upload) after saving the image.

I added the node clip skip -2 (as recommended by the model), remembering that in ComfyUI the value -2 is equal to 2 (positive) in other generators (Civitai, Tensorart, etc).

After several tests, I realized the need to have a specific group of nodes for detailing faces, especially when using the Ponny model or some realistic SDXL model. This workflow has ComfyUI Impact installed with the DDetailer feature to detect faces and automatically refine them.

For more details and to know how the tool works, visit the tool's author's GitHub:

https://github.com/ltdrdata/ComfyUI-Impact-Pack

NOTE: An interesting detail is that you can make the lines of the nodes “cleaner”, in other words, straighter. To do this, just follow these steps:

1 - Click on the ComfyUI “settings” gear, the icon is above the QUEUE PROMPT button, next to the name QUEUE SIZE: 1.

2 - In settings, scroll down to almost the bottom of the page and check the following option: LINKS RENDER MODE

3 - From the various options, choose STRAIGHT

4 - Click Close to exit the settings and you will now see the lines of the nodes “straight”, making it easier to understand the flows.

Some observations:

- Adding the ControlNet node to create images from methods such as pose, edge detection and depth maps

- Adding a new, completely reformulated version that has all the data (metadata) recognized by Civitai.

v1.0

- Workflow now has 6 LoRAS in which you can fully customize image generation

- LoRAS that are disabled so as not to be included in the final image results can be reactivated, to do this simply left-click on the node and click on the BYPASS option (The BYPASS option allows you to disable a node that is connected without stopping the Workflow execution)

v1.0 - workflow-multiples-loras-ddetailer-upscale-save-image-metadata-KQ6VUXDsSkbgIBa52U2k-homer_26-openart.ai.json

v2.0

- Addition of Lora Stacker which has the facility to add or remove multiple LORAS in just one node, facilitating workflow design

- Lora Stacker is now compatible with the Save With Metadata node mainly used in Civitai, it now recognizes all added LORAS

- If you use the Workflow only to generate images without using ControlNet, disable the nodes using BYPASS:

Load Image

Apply ControlNet (Advanced)

Load ControlNet Model

V2.0 - MultiplesLoras_ControlNet_DDetailer_Upscale_Save_Metadata_v2.json

The following additional nodes will be required:

- Lora Stacker

- ControlNet

- Efficient Loader

- KSampler (Efficient)

- rgthree ComfyUI

- Face Detailer

- Ultimate SD Upscale

- Save Image With Metadata
