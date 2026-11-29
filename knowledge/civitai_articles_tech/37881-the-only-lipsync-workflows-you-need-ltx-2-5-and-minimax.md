# The Only Lipsync Workflows You Need: LTX-2.5 and MiniMax H3

_query: workflow_

I’ve been making a lot of music videos lately all because models can finally hear. If you’re one of the few who follow my work, you may know by now that I like to use the K-I-S-S method and like to work fast. This allows me to experiment and produce projects more efficiently. Messy overly complex or convoluted workflows come with a learning curve and sometimes the end result is about the same. So, For me these are the only workflows that I have needed for lipsync.

Both of these workflows are updated, and both run on stock ComfyUI nodes. No node packs to install, no dependency mess, and no 80-node spaghetti graph.

What's NewLTX-2.5 First/Last Frame + Lipsync

You pick a first frame, a last frame and a song, and the model fills in the motion between them while the character sings. There are two versions, because I couldn’t pick between speed and quality:

SinglePass HQ: one full-resolution pass. It’s cleaner, higher image and audio quality but takes longer.
TwoStage Fast: a low-res pass, then a 2x latent upscale. It’s slightly softer and the audio output isn’t great, but it’s much much faster.

MiniMax H3 ref2va - Lip Sync + TURBO (v2.0)

Audio Start (s): begin the reference audio from anywhere in the audio file you choose. This helps continue scenes where the last one left off or to generate from a specific timestamp.

Second reference image added: use &lt;Picture 1&gt; and &lt;Picture 2&gt; in your prompt as scene, style and or character references. In theory you should be able to add more, as well as reference video, but I haven’t tested that.

How I use themYou don’t need a 50-series card. I run these workflows on a 3090. If that’s busy, my 3060 can handle them too, with some setting changes and patience.

Start with the audio

Create a song or dialogue first. I use a custom YuE2 workflow for music; it’s fast and can produce great results if you’re patient. For dialogue, generate it with TTS. Export your audi as a .wav file its less compressed then most formats making it a good choice for lipsync.

Create the frames

I’ve been using Krea2 Turbo. It does a great job of keeping characters consistent across generations, even without a LoRA, and a detailed description is often enough.

I used to spend too long perfecting the starting images, only for the video model to change them. Now I’m more willing to let the video model make changes during inference.

Prompt for lip-sync

I’ve wasted time generating videos where the character wouldn’t sing or say the lines. One mistake was using prompt enhance, which changed the prompt and removed my dialogue. Another was not being specific enough.

LTX 2.5 needs to know what to say and when. I include wording like “says” or “is saying,” then put the dialogue in quotation marks.

For MiniMax H3, I use dialogue tags and put the language before the lyrics or dialogue:

&lt;d&gt;[English] lyrics/dialogue right here&lt;/d&gt;.Render, then stitch

I’ve combined clips in ComfyUI, but for clear music or dialogue, I prefer editing software to layer and sync the audio. In my experience, some generators; especially when using a Turbo LoRA, re-encode or resample the audio, which can hurt its quality.

MiniMax handles audio well when it generates it itself, but I’ve had less success when supplying audio for it to integrate.

Editing software

I use open-source tools for personal projects. I spent decades using Adobe Creative Suite professionally, and I still think Audition, After Effects, and Premiere Pro are hard to beat. But I’ve moved to Linux and do less client work now, so I use Audacity and Waveform 13 for audio, and Kdenlive and DaVinci Resolve for video. Kdenlive is fully open source; DaVinci Resolve isn’t, but it has a free version.

Choosing a video model

I use LTX when speed matters; its rendering speed is hard to beat. I use H3 for complex animation, cinematic results, or reliable prompt-following. It understands detailed prompts exceptionally well. It runs slowly on my 3090, though, so I often use clips from both models.

Less is moreWhy don’t I use more complex workflows? I like to work quickly, and juggling dozens of tabs and workflows can get messy. Sometimes less really is more: a workflow with a dozen nodes you understand can be better than one with hundreds you don’t. When something breaks, it’s easier to troubleshoot and updates to ComfyUI feel less risky.

That’s not to say complex workflows are bad. I’ve seen incredible ones that generate faster, use fewer resources, or produce amazing videos. I encourage you to try them. I render locally, so I work with the resolution I have and don’t use upscalers. They can sharpen an image or reduce noise, but they can’t magically turn low-resolution video into a high-resolution masterpiece.

If I were making something professionally, I’d do it right from the start: generate high-resolution images, use a rented machine for 4K+ generation, and spend hours on color correction and audio. But that takes time. For now, I’m just having fun exploring AI tools.

LIPSYNC EXAMPLES: I was going to include examples of videos using these workflows in this write up but honestly...just hit my profile and anything in my showcase will have used them.

DownloadLTX-2.5 FLF2V Lipsync: 
SinglePass HQ: [link]
TwoStage Fast: [link]

LTX-2.5 I2V Lipsync: [link]

MiniMax H3 ref2va - Lip Sync + TURBO (v1.0): [link]
MiniMax H3 ref2va - Lip Sync + TURBO (v2.0): [link]

Let me know what you think, and give my workflows a like if you find them useful. I’ve had good feedback about their simplicity. Many people are just starting out with ComfyUI and want something simple, so let’s keep beginners in mind when creating and sharing workflows—we were all beginners once.
