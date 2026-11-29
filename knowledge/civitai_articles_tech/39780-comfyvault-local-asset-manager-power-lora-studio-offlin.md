# ComfyVault: Local Asset Manager, Power LoRA Studio & Offline Reverse-Prompter for ComfyUI

_query: ComfyUI_

If you generate locally with ComfyUI, you probably know the pain: thousands of PNGs and videos buried in ComfyUI/output/, dozens of character &amp; style LoRAs with different sweet-spot weights, and 40-node workflows you have to open every time you just want to nudge a LoRA from 0.68 to 0.55 or test a new pose.

I built ComfyVault — a fast, 100% local web studio (http://127.0.0.1:8189) that runs right beside ComfyUI and turns your outputs, workflows, and LoRAs into a clean, searchable darkroom + non-destructive remix studio.

GitHub (Free &amp; MIT Open Source): https://github.com/BeckMint/comfyvault

Current Version: v0.1.29

Privacy: 100% local (127.0.0.1). No cloud uploads, no accounts, no telemetry.

Why Creators &amp; LoRA Users Will Like It1. Interactive Power LoRA Editor (Built for .civitai.info)Stop hunting through giant node graphs just to test LoRA weights. Open any workflow or past output in ComfyVault's clean form editor:

Full rgthree Power LoRA support: add, remove, reorder, toggle, and fine-tune weights down to 0.01 precision.

Automatic per-LoRA min/max range detection directly from your local .civitai.info, .metadata.json, .rgthree-info.json, or your own generation history.

LoadImage thumbnail previews with direct upload to ComfyUI/input (works even while ComfyUI is offline).

Save edited prompts, LoRAs, and parameters back to your .json workflow atomically with one click.

2. Image Reverse-Prompting + LoRA Character Lock (------)Want to recreate the exact composition, camera angle, lighting, and photography style of a reference photo using your own character LoRA?

ComfyVault includes a built-in AI Prompt Converter &amp; Reverse-Prompter:

Upload, drag &amp; drop, or press Ctrl+V to paste any reference image (plus optional text tweak instructions).

3 Switchable Engines:

Local Qwen3-VL (Offline / Uncensored): Connects directly to your local ComfyUI ComfyUI-QwenVL-Mod (Qwen3-VL-4B-Instruct-Abliterated) node — 100% offline, zero cloud safety-filter rejections, auto-resizes large inputs to 1024px for fast inference, and automatically unloads VRAM when finished so your GPU is immediately free for generation.

Gemini Web &amp; ChatGPT Web: Optional local browser-profile integration that reuses your own web login and keeps a single persistent chat thread (auto-rotating after 20 turns).

Camera Geometry &amp; Photography Lock: Explicitly reverse-engineers framing/aspect ratio feel, exact crop boundaries, camera height &amp; pitch, horizontal azimuth vs torso/head/gaze direction, lens focal length, lighting, color grading, and storytelling mood.

LoRA Character-Lock (------) Awareness: If your workflow prompt uses a ------ divider line above the scene prompt, ComfyVault keeps your fixed character trigger block intact above the line and instructs the VLM to strictly omit the reference person's facial features and body proportions — so your LoRA keeps its own face and figure 100% faithfully.

3. 60fps Multi-Folder Gallery, A/B Diff &amp; WebGL2 DarkroomMulti-Folder Indexing: Watches ComfyUI/output plus any number of extra local archive/album folders via watchdog with incremental scanning and background WebP thumbnails.

Faceted Filtering: Filter by folder tree, model family (Krea2, Flux, Qwen-Image, Wan, MiniMax H3, LTX, MOSS, etc.), LoRA, checkpoint, workflow #hash, star rating, pick/reject flags, hidden toggle, and custom tags.

Seed Recipe Grouping: Collapse 20 seed variations of the same prompt/params into a single tidy card.

A/B Visual + Metadata Diff: Select any two outputs for a split-slider visual comparison right next to a prompt, LoRA weight, and parameter diff.

WebGL2 Hardware-Accelerated Lightbox: Picasa-style smooth pan &amp; 400% anchor-locked zoom, plus silky 3D rotate/flip (Q/E/H/V) that losslessly saves orientation back without stripping embedded ComfyUI PNG metadata.

4. Non-Destructive Remix &amp; Live ComfyUI ControlClick Remix on any past output to tweak prompts, LoRAs, or parameters and queue directly to ComfyUI without touching the original file.

Real-time WebSocket progress bar showing the currently executing node &amp; step count, one-click interrupt, automatic custom --port detection from run_nvidia_gpu.bat, and Start / Stop / Restart controls.

Bilingual EN / 中文 UI, Dark/Light themes, 4-level font scaling, and an optional bilingual Windows System Tray Launcher.

1-Minute Quick Start (No Node.js Needed!)The compiled frontend (frontend/dist) is already included in the repo, so you only need Python.

For ComfyUI_windows_portable (Recommended)Open PowerShell inside your ComfyUI_windows_portable/ folder:

powershellgit clone https://github.com/BeckMint/comfyvault.git ComfyVault

.\python_embeded\python.exe -m pip install aiohttp watchdog pillow pyyaml

cd ComfyVault

..\python_embeded\python.exe -s run_vault.py

(Optional: install playwright if you also want the Gemini / ChatGPT web engines.)

Then open http://127.0.0.1:8189/ in your browser!

For Standard Python venv / Linux / macOSbashgit clone https://github.com/BeckMint/comfyvault.git ComfyVault

pip install aiohttp watchdog pillow pyyaml

cd ComfyVault &amp;&amp; python run_vault.py

Feedback &amp; Contributions Welcome!ComfyVault is open-source under the MIT License and actively updated (v0.1.29). If you try it out with your own LoRAs or workflows, drop a comment below or open an issue/PR on GitHub:

👉 https://github.com/BeckMint/comfyvault
