# Anime And MiniMax? Everything You Need To Know [Ai-ToolKit]

Lets Start With Quick Q&amp;A [From My Reserech]1. Is this for anime?
No. I trained a LoRA for about 6,000 steps and never got the results I wanted. More steps weren't the answer

2. Is it MiniMax bias?
Mostly, yes. MiniMax leans photoreal and semi-real. In tests the model without a LoRA gives photo-like images, so an anime LoRA has to fight the base model's defaults.

3. Is it too censored?
Yes and no.

Prompt enhancer: heavily censored, but you can swap it for an uncensored one.

Text encoder and model: partially censored in my experience, and not trained on NSFW, so they can't make it.

Getting NSFW: the realistic route is a finetune (expensive) or a LoRA for photoreal. For anime it's very difficult, and I wouldn't bet on it.

License: the license bans bypassing safety guardrails and currently excludes the US, EU, UK and South Korea. Read it yourself before building on it.

4. Can you train and run it locally?
Not realistically on my RTX 5070 Ti. Training and generation were both extremely slow.

5. Is it worth it compared to Qwen-Image 2.1, Anima and Illustrious for anime?
Definitely not. Those are the better choices for anime.

Hardware and costI tried three setups. My local RTX 5070 Ti (16 GB) was extremely slow: both training and generation took hours. An RTX PRO 6000 was extremely fast at both, but at roughly $1.69 to $2.09 per hour on RunPod it is the expensive option.

I recommend the RTX A40 with 48 GB of VRAM. RunPod lists it at roughly $0.35 to $0.79 per hour depending on the tier and region, and I paid about $1 per hour all-in. I used it for training and for testing lots of parameter combinations, and the whole project cost me about $6. If you are careful, one training run plus testing can be done for around $3. Rates change often, so check the current price before you start.

Training a LoRA on RunPod with AI Toolkit1. Create the podPick the RTX A40 (48 GB).

Choose the PyTorch 2.8.0 template.

Mine was runpod/pytorch:2.1.0-cu1320-torch280-ubuntu2404 (CUDA 13.2).

Add persistent storage (300 Gb or Anything Comfortable) because everything lives in /workspace

2. Set the portsUnder Set overrides, Networking configuration, every port needs a label. A red outline means one is missing. Leave UDP unchecked.

HTTP port, label jupyter, number 8888

HTTP port, label ai-toolkit, number 8675

TCP port, label ssh, number 22

3. Install AI ToolkitOpen Jupyter Lab (port 8888), open a terminal and run:

# 1. Go to persistent storage so files survive pod restarts
cd /workspace

# 2. Install Node.js 20 (needed for the UI) if it's missing
if ! command -v node &gt;/dev/null 2&gt;&amp;1; then
  apt-get update &amp;&amp; apt-get install -y curl git
  curl -fsSL https://deb.nodesource.com/setup_20.x | bash -
  apt-get install -y nodejs
fi

# 3. Clone AI Toolkit
git clone https://github.com/ostris/ai-toolkit.git
cd ai-toolkit

# 4. Install Python requirements
pip install -r requirements.txt

# 5. Build and start the UI on port 8675
cd ui
npm run build_and_startThis runs in the foreground, so closing the terminal stops the UI. To keep it alive, start the last command with nohup npm run build_and_start &gt; /workspace/ui.log 2&gt;&amp;1 &amp;

4. Open the UIIn the pod's Connect tab, both ports should show Ready. Click the HTTP Service link next to port 8675.

5. Caption and upload the datasetI caption on my own PC first, then send the finished dataset to the pod. For captioning I use my Windows build of Joycaption. It needs Windows 10 or 11 and an NVIDIA GPU. VRAM needs are 8 GB for NF4, 12 GB for 8-bit and 16 GB for BF16. Run the batch files in order: GetConda.bat, SetEnv.bat, InstallRequirements.bat, then StartTextCaptioner.bat, which opens the web interface.

When the captions are done, check that every image has a matching .txt file with the same name, and that every caption starts with your trigger word. Add your image count here.

Next, select the images and .txt files and zip them directly, without wrapping them in a folder. Upload the zip at filebin and copy the file link. Then open the pod terminal in Jupyter and run:

cd /workspace/ai-toolkit/datasets
mkdir -p your-dataset
wget -O dataset.zip "https://filebin.net/YOUR-BIN/dataset.zip"
unzip dataset.zip -d your-dataset
rm dataset.zipReplace the link with your own filebin file link. If unzip is missing, run apt-get update and then apt-get install -y unzip. The last line deletes the zip so it does not use up storage.

Anyone with a filebin link can download the file, and bins expire after a while. Do not upload anything private, and delete the bin once the files are on the pod.

6. Configure the jobThese are all the settings I ran. Change the name, trigger word and dataset folder for your own project, and add your own sample prompts in the UI.

Job:

Name: your project name

Trigger word: your own word

Device: cuda

Output folder: /workspace/ai-toolkit/output

Performance log every 10 steps

Model:

Base: Comfy-Org/MiniMax-H3-Image, arch minimax_h3_image

Transformer quantization: on, convrot8

Text encoder quantization: on, nvfp4

Low VRAM, layer offloading and compile: all off

Training adapter: ostris/minimax_h3_training_adapter v1 (without it, faces turn into caricatures)

LoRA:

Type: LoRA, rank 32, alpha 32

Ignore layers containing adaln_proj

Dataset:

Folder: /workspace/ai-toolkit/datasets/your-dataset (the folder from step 5)

Caption extension: txt, no default caption

Caption dropout: 0.05

Resolutions: 768, 1024, 512

Cache latents to disk: on

Repeats: 1, network weight: 1, regularization images: off

Flip X and Flip Y: off

Mask: none (min value 0.1)

Frames: 1 (images, not video)

Training:

Steps: 6,000, batch size 1, gradient accumulation 1

Learning rate: 1e-4, optimizer AdamW 8-bit, weight decay 0.0001

Noise scheduler: flowmatch, timestep type: shift

Content or style: balanced

Loss: MSE, dtype bf16

Train transformer: on, train text encoder: off

Gradient checkpointing: on

EMA: off, diff output preservation: off

Cache text embeddings: on, unload text encoder: off

Saving:

Every 500 steps, keep the last 8

Format: diffusers, dtype bf16

Push to hub: off

Sampling:

Sampler: flowmatch, every 500 steps, starting at step 0

Size: 2048 x 2048, 6 steps, guidance 1

Sampling is on, but the first sample is skipped

Logging: log every step, UI logger on

The training adapter matters. Without one, a LoRA trained straight on MiniMax-H3-Image turns faces into caricatures.

7. Test, Download, Shut down [Ai-ToolKit Genration Engine]Use the same prompts and seeds on early, middle and late checkpoints. Download the best one through Jupyter, then stop or terminate the pod so you stop paying.

MiniMax in ComfyUI (My workflow)This needs ComfyUI 0.45.0 or newer. My workflow file is Minimax_Image_TI2Edit.json, which covers text to image and image edit.

Backup and downloads (Civitai breaks attachments): LINK HERE

Prompt enhancer: swap it for Qwen3-VL-2BYou can replace the official prompt enhancer with Qwen3-VL-2B-Instruct, run through the ComfyUI-QwenVL extension by AILab. It is already wired into my workflow. The enable_PE switch is off by default, so your prompt is used exactly as typed. Turn it on and QwenVL rewrites your prompt into a detailed caption first. The model downloads itself the first time you run with it on (about 5 GB), so you do not have to fetch it by hand.

1. Install the custom nodesOpen the workflow, then use ComfyUI Manager, Install Missing Custom Nodes, or install them by name:

ComfyUI-QwenVL by AILab: github.com/1038lab/ComfyUI-QwenVL. This is the prompt enhancer.

ComfyUI-GGUF: github.com/city96/ComfyUI-GGUF. It provides the GGUF loaders. Restart ComfyUI afterwards.

rgthree-comfy: used for the Groups Bypasser switch.

2. Download the modelsImage model (11.6 GB, goes in models/unet): MiniMax-H3-Image-Pruned-Q4_K_M.gguf

Text encoder (12.6 GB, goes in models/text_encoders): MiniMax-H3-TextEncoder-Qwen3VL-32B-abliterated-Q3_K_S_vis.gguf

VAE (1.17 GB, goes in models/vae): minimax_h3_image_vae_fp16.safetensors

Prompt enhancer (about 5 GB, downloads itself into models/LLM/Qwen-VL/): Qwen3-VL-2B-Instruct

The text encoder has the vision tower built in, so the same file works for text to image and image edit.

3. Settings6 steps, CFG 1, euler sampler, simple scheduler, no negative prompt. Write what to avoid in the prompt itself.

Text to image: the size comes from the resolution selector. MiniMax-H3-Image works best at roughly 4 to 20 MP, and about 16 MP gives the best results. The workflow starts at 4 MP, so raise it if your GPU has room.

Image edit: the output size follows Picture 1, scaled to 4 MP by default. Refer to images as &lt;Picture 1&gt;, &lt;Picture 2&gt; and so on. With extra reference images, keep enable_PE off.

Edit group: it is switched off by default. Use the Groups Bypasser node on the left to turn it on.

Using your LoRA: put the file in models/loras and select it in the LoRA node inside the text to image subgraph. It is empty by default, with strength 1.

NOTE : I have tried many configs and many GPUs, and this is what has worked best for me. If you have a better config, please let me know in the comments. I have also uploaded a sample LoRA so you can see the results: click here
