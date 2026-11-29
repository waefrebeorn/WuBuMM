# Qwen-Image 2.1 : Trains on your own PC [AiToolKit]

Unlike MiniMax, you do not need to rent a GPU for this one. I trained the whole LoRA on my own RTX 5070 Ti (16 GB) on Windows, at about 2 to 3 seconds per step, so it cost me nothing but electricity. The sample images during training were also made on my own card.

Quick Answers1. Can you train Qwen-Image 2.1 on your own PC?
A: Yes. I trained mine on an RTX 5070 Ti with 16 GB VRAM, using AI Toolkit on Windows with low VRAM mode on and both the model and the text encoder in convrot8 quantization.

2. Do you need to rent a GPU like RunPod?
A: No. Unlike MiniMax, everything ran on my own PC, so it cost nothing except electricity.

3. How fast is it?
A: Normally about 2 to 3 seconds per step, so 250 steps take roughly 12 minutes. A full 4,000 steps is about 3-4 hours if nothing slows your PC down.

4. How big was your dataset?
A: 239 captioned images. (20-30 also works)

5. How many steps did you train?
A: The job was set to 4500 steps (the template default is 3,000). I saved a checkpoint every 250 steps so I could compare them.

6. Is it good for anime?
A: Yes. This is the model I trained my finished anime LoRA on, and it gave me the results I wanted, which MiniMax never did.

7. Do the crashes and slowdowns ruin the training?
A: No. If the job slows down, click save checkpoint at next step, stop it and start it again. It resumes from the last checkpoint, so nothing is lost.

Qwen 2.1 vs MiniMax, My experienceWhere I trained: Qwen on my own 16 GB PC. MiniMax on a rented 48 GB RTX A40.

Cost: Qwen cost nothing but electricity. MiniMax cost about $6 in total.

Model size: the Qwen transformer file is 6.76 GB and its text encoder is 8.71 GB. MiniMax loads a 66 GB model for training.

Result: MiniMax gave me nothing I wanted after 6,000 steps. Qwen is the one I finished my anime LoRA on.

Training on Windows with AI Toolkit1. Install AI ToolkitYou need Git, Python 3.10 or Newer, Node.js and an NVIDIA driver installed first. Open a terminal where you want the folder (mine is D:\Ai-Toolkit) and run these one by one:

git clone https://github.com/ostris/ai-toolkit.git

cd ai-toolkit

python -m venv venv

.\venv\Scripts\activate

Install PyTorch with CUDA. RTX 50 series cards (like my 5070 Ti) need the CUDA 12.8 build: pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128. Older cards can use the command from the AI Toolkit page.

pip install -r requirements.txt

Start the interface: cd ui, then npm run build_and_start

Open http://localhost:8675 in your browser.

Set The Basic Pre-Requirement Settings

Full instructions are on the official page: Ai-toolkit. Your first run needs a working internet connection to download the model.

2. Caption your imagesI caption on my own PC with my Windows build of Joycaption. Every image needs a matching .txt file with the same name, and every caption starts with your trigger word.

To install and run it: git clone https://github.com/official-imvoiid/Joycaption, cd Joycaption, then run GetConda.bat, SetEnv.bat, InstallRequirements.bat and StartTextCaptioner.bat in that order. Then:

Open the Bulk tab and select all your images

Type what you want the model to tag or focus on

Run captioning

Download the caption ZIP at the end

Unzip it and move all the .txt files into the same folder as your images

Trigger word: add it with my Trigger Word Script: TriggerWordEditor. It is pure Python, so nothing to install. Run it and paste the path of your folder. Type the trigger word with a comma and a space after it, for example kuruword, Correct: kuruword, other-tags, ..

3. Add the datasetPut the images and captions in a folder inside D:\Ai-Toolkit\datasets. Mine is called KuruDS

4. Create the jobUse the settings below. Change the name, trigger word/sentance and dataset folder to your own.

My settingsThis is the config I ran. The dataset folder and name are yours to change.

Job:

Name: your project name

Trigger word: your own word/s

Device: cuda

Performance log every 10 steps

Model:

Base: Comfy-Org/Qwen-Image-2.1, arch qwen_image_2

Transformer quantization: on, convrot8

Text encoder quantization: on, convrot8

Low VRAM: on

Layer offloading and compile: off

RGBA: off

LoRA:

Type: LoRA, rank 32, alpha 32

Conv rank 16, conv alpha 16

No layers ignored

Dataset:

Caption extension: txt, no default caption

Caption dropout: 0.05

Resolutions: 512, 768, 1024

Cache latents to disk: off

Repeats: 1, network weight: 1, regularization images: off

Flip X and Flip Y: off

Mask: none (min value 0.1)

Frames: 1 (images, not video)

Training:

Steps: 5,000 (the template default is 3,000), batch size 1, gradient accumulation 1

Learning rate: 1e-4, optimizer AdamW 8-bit, weight decay 0.0001

Noise scheduler: flowmatch, timestep type: shift

Content or style: balanced

Loss: MSE, dtype bf16

Train transformer: on, train text encoder: off

Gradient checkpointing: on

EMA: off, diff output preservation: off

Cache text embeddings: on

Saving:

Every 250 steps, keep the last 8

Format: diffusers, dtype bf16

Push to hub: off

Sampling:

Sampler: flowmatch, every 1,000 steps (or off to save time)

Size: 832 x 1216, 30 steps, guidance 3

Seed 42, walk seed on, first sample skipped

Logging: log every step, UI logger on

NOTE : I have tried many configs and this is what has worked best for me. If you have a better config, please let me know in the comments.

5. Sampling: Faster without itSamples are made with 2-4 prompts at 832 x 1216. That took about 6 minutes each time on my card, around 90 seconds per image. Training is faster and more stable with sampling turned off, so I recommend turning it off and testing the saved checkpoints in ComfyUI instead.

Memory leak tip: on my PC the job slowed down badly after a while, and it looked like memory building up. If your speed starts dropping, do this: Save checkpoint in next step, then stop the job and start it again. It resumes from that checkpoint and the speed comes back to normal. I did this several times (see the next step).

6. Stop and resume any timeIf you stop the job, restart it with the same name. It reloads the last saved checkpoint and the optimizer and carries on from that step. In my logs it resumed from steps 3,000, 4,500 this way. Do not stop in the middle of a save interval: you lose everything since the last checkpoint.

Warning: do not delete or move the job's folder in your output folder. If you remove it or delete important files, you cannot resume or edit the training and it restarts from step 0. You can still use the saved .safetensors files directly.

7. Pick the best checkpointOnly the last 8 checkpoints are kept, so older ones are deleted automatically. Raise max_step_saves_to_keep if you want to compare early checkpoints. Test them with the same prompt and seed in ComfyUI.

EXTRA/S: Community models you can use in ComfyUIQwen-image-2.1-step90000-INT8-ConvRot-comfy.safetensors (7.26 GB)

Qwen-Image-2.1-Text-Encoder-Heretic-int8-convrot (8.71 GB)

PE-Heretic-INT8-ConvRot-for-Qwen-Image-2.1 (9.47 GB)

I have also uploaded a sample LoRA so you can see the results: Link Here

Backup and downloads (Civitai breaks attachments): LINK HERE
