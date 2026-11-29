# Fast model hot-swapping on a single 16 GB GPU in ComfyUI 0.46

_query: ComfyUI_

Over the past week I timed a bunch of multi-model poster runs on my RTX 5080 (16 GB VRAM, 48 GB DDR5, Ryzen 9800X3D) in ComfyUI 0.46.0. When you chain a 5B base generator like MOSS-Image with an edit model like FLUX 3 Image Klein or Fibo 2.0 on one 16 GB card, the KSampler steps aren't what make the machine feel slow. Almost all of the waiting comes from 20 to 29 second pauses every time one checkpoint gets evicted and read back off SSD.

Tracking down a quirk in how ComfyUI 0.46 sets its RAM-cache headroom got rid of those disk reloads and cut four-model switching to 0.15 to 0.61 seconds over pinned DDR5. After that, I swapped Pass 1 to a 12-step OPD LoRA, kept a 7-step refine pass on Pass 2, and cropped local edits down to 16px-aligned patches. A full 1152x1680 poster went from roughly 45 seconds down to 6.5 to 9.1 seconds on one card.

I packaged all four graphs from these runs (6.10s OPD 12+7 poster base, 10.22s 25+7 style-LoRA two-pass, 0.15s hot-swap FLUX 3 Klein keep resolution BBox edit, and a zero-custom-node 12+8 fallback) into a companion Civitai Workflow release ([MOSS Image + Klein] 0.15s Single-GPU Hot-Swap &amp; 6.1s Two-Pass Poster Workflows), shipping both drag-and-drop *.ui.json frontend canvases and matching *.api.json files:

Why bare --cache-ram still evicts modelsMost local scripts that mix several big models on a 16 GB GPU either run separate ComfyUI ports or send POST /free {"unload_models": true, "free_memory": true} between stages. That avoids CUDA OOMs, except /free throws away the host RAM copy too, so switching back to MOSS-Image or Fibo 2.0 pays a 23.2s to 29.5s cold read off disk every time.

At first I put all four model families into one ComfyUI 0.46.0 process (torch 2.10.0+cu130, comfy-aimdo 0.6.0) and passed --cache-ram with no arguments, figuring 48 GB of DDR5 would keep at least two models warm. Switching from Klein back to MOSS still took 14.13s instead of the 10.00s warm baseline. Reading main.py and comfy_execution/caching.py explained what happened. When you pass --cache-ram without numbers, ComfyUI sets ram_inactive_headroom to 100% of physical RAM. As soon as node 1 of the next workflow runs, RAMPressureCache.ram_release() tags inactive ModelPatcher instances with oom_ram_usage = 1e30 and evicts the old model even with 27 GiB of free RAM sitting idle.

Passing both GiB thresholds explicitly fixes that. I pointed one ComfyUI 0.46.0 instance at all my model folders via extra_model_paths.yaml, removed /free from my client scripts, and launched with:

python main.py \
  --port 8188 \
  --reserve-vram 2.5 \
  --cache-ram 4.0 8.0 \
  --use-sage-attention \
  --fast fp16_accumulationOn a 48 GB or 64 GB desktop, --cache-ram 4.0 8.0 keeps MOSS-Image (12.1 GiB), FLUX 3 Klein (9.8 GiB), Fibo 2.0 (7.8 GiB), and Qwen-Image-2.1 (13.3 GiB) hot in comfy_aimdo pinned memory at the same time with 21.86 GiB of free RAM left over. ComfyUI only drops the oldest inactive model if free RAM falls below 8.0 GiB. If your machine has 32 GB of RAM, --cache-ram 4.0 6.0 comfortably pins a two-model working set (MOSS + Klein or MOSS + Qwen) without hitting swap.

Pinned host memory makes a much bigger difference on PCIe 5.0 x16 than I expected before timing it directly. Copying a 2.0 GiB tensor from ordinary pageable RAM takes 455.8 ms (4.39 GiB/s), whereas streaming from CUDA pinned DDR5 takes 37.4 ms (53.54 GiB/s, 12.2x faster).

Workflow Transition (1152x1680 Poster Pipeline)  Legacy /free or Bare --cache-ram  Tuned --cache-ram 4.0 8.0  Pure Switch Cost  Peak VRAM (16 GB)  Free DDR5 (48 GB)
-----------------------------------------------  --------------------------------  -------------------------  ----------------  -----------------  -----------------
MOSS-Image 2-Pass Warm Baseline (25+7)           10.06 s                           10.00 s                    0.00 s            12.3 GiB           26.5 GiB
Switch Klein -&gt; MOSS-Image (New Seed)            14.13 s (evicted)                 10.45 s (cached=10)        +0.45 s           14.8 GiB           24.0 GiB
Switch MOSS -&gt; FLUX 3 Klein (8-step BBox)        10.62 s (cold)                    3.74 s                     &lt;0.15 s           14.6 GiB           23.8 GiB
Switch MOSS -&gt; Fibo 2.0 Turbo (4-step Edit)      23.20 s (disk reload)             2.87 s (cached=5)          +0.27 s           14.7 GiB           23.4 GiB
All 4 Model Families Resident -&gt; MOSS            OOM / 29.5 s reload               10.61 s (cached=10)        +0.61 s           14.7 GiB           21.9 GiB2. Two-Pass MOSS-Image Base: 10.2s Standard vs 6.1s OPD + RefineRunning an 8-step DMD checkpoint across both passes gets under 3.3s, though stacking DMD weights onto style LoRAs smooths out gouache brushwork and 1990s cel linework (sharpness 0.45x - 0.52x). Separating coarse composition on Pass 1 (832x1216) from partial-denoise texture recovery on Pass 2 (1152x1680, denoise 0.35, 7 steps) gives two clean operating points.

When I want full style-LoRA texture, I run 25 steps on Pass 1 (CFG 2.5, er_sde / simple) with MOSSImageAccelerate set to fast, then Lanczos-upscale to 1152x1680 and run 7 steps on Pass 2 (denoise 0.35, CFG 2.5) with a second MOSSImageAccelerate node set to refine. That finishes in 10.22s (10.58s at 1024^2 -&gt; 1456^2, +53.1% throughput over the 16.20s plain baseline) at 0.985x sharpness.

For rapid poster iteration, swapping Pass 1 to a 12-step OPD LoRA at CFG 1.0 (euler / normal) cuts Pass 1 from 5.71s down to 1.97s, while keeping the same un-distilled 7-step refine Pass 2 (3.52s + 0.61s VAE) brings the whole 1152x1680 base render to 6.10s (1.68x faster, 12.8 GiB peak VRAM). Because Pass 2 runs at denoise 0.35 without distilled smoothing, hair strands, wet neon reflections, and foliage keep crisp edges (tiles 04 to 06 above).

One hard boundary applies to comfyui-moss-accel: don't set preset="refine" on a full-denoise (1.0) first pass. Dropping the negative branch before composition settles will swap the portrait subject. The node checks schedule density via percent_to_sigma (equivalent_steps = steps / coverage) and steps aside on its own at CFG = 1, &lt; 6 steps, or second-order samplers (heun, dpm_2).

3. Localized Klein Editing: 1.8s ROI Crop vs 6.5s Full-FrameOn FLUX 3 Image Klein (8 steps, CFG 1.0, euler / simple), leaving ReferenceMultiLatent on default auto-bucketing resizes a 1152x1680 poster and raises background character drift from 7.0 to 11.3 while still taking 12.0 GiB VRAM. Setting "resolution": "keep resolution" fixes the resolution mismatch (6.49s full-frame).

For local fixes like hands, props, or street signs, running full-frame attention over 1.93 megapixels wastes compute and runs the untouched face through a second VAE pass. If the target &lt;obj_1&gt; box covers less than 45% of the image area and at most 70% of the canvas width, cropping a 16px-aligned window (192px context padding, 768x768 minimum) and pasting it back with rim luminance matching plus a 96px raised-cosine feather is both faster and cleaner.

On the LINE 04 neon sign prop cell (768x768 crop), runtime drops from 6.50s to 1.78s (3.66x faster, 3.28x fewer visual tokens) at 1.09x local sharpness, while the compact top-sky NIGHT TRAM title (1152x768 crop) drops from 6.49s to 2.61s (2.49x faster, 1.10x sharpness) with every pixel outside the crop staying bit-identical (0.00 MAE, tiles 01 to 06). Note that open-palm hand redraws inside a tight 768x768 crop can still flip left/right thumb chirality when shoulder context is clipped, so keep wider arm context or inspect chirality on hand repairs.

Tile 08 shows why we cap ROI crop width at 70%: cropping a full-width bottom banner (LAST TRAIN) removes horizontal margin context and crowds the glyphs together, so wide titles stay on full-frame keep resolution (6.5s). For Chinese and Japanese poster titles ([#01] tiles 02 to 04), generative DiTs tend to fall back to yellow-gold tourist calligraphy and mutate medium-frequency strokes, so I render clean bone-white Mincho lettering (0.02s) beneath an isnet-anime.onnx subject mask (0.30s on CPU) for a 6.5s zero-typo finish. When painted 3D or impasto CJK lettering is actually needed, pre-stamping flat glyphs onto the sky and restyling them as "type": "obj" prevents stroke errors.

4. Blackwell SM120 CUDA &amp; Attention Cache Audit: Winners vs Dead EndsI also ran interleaved control -&gt; candidate -&gt; control benchmarks (n=6 warm cells per arm) across four lower-level kernel and cache ideas on the RTX 5080 to see what survives visual inspection.

Caching reference image KV tensors in Klein after 2 warmup steps with zero refresh (4.78s, 1.35x) looks tempting in timing tables, until you check late-step drift. Bidirectional feature drift climbs from 0.13 at step 2 to 0.44 by step 7, softening background lantern bokeh and coat folds (0.92x mean sharpness, 0.83x on tile 03). Packing that cache into fp8_e4m3fn is slower (5.01s) and softer (0.89x). Refreshing every second step (refresh_stride=2, 5.81s, 1.13x) keeps relL2 at 0.056 and sharpness at 0.98x (tiles 02 and 04), provided you call comfy.model_prefetch.cleanup_malloc_graph() on mode transitions so comfy-aimdo 0.6.0 doesn't trip over changed allocation shapes.

Post-training static NVFP4 on MOSS-Image 5B was a clear dead end. Even with AdaLN mean-centering, ConvRot256, and rank-64 SVDQuant residual branches, dynamic E2M1 4-bit activation rounding hits an irreducible 11.7% single-layer error floor compared to 1.25% on INT8 ConvRot, breaking faces across 42 layers.

On LoRA switching, ComfyUI 0.46.0's GPU INT8 requantization already cuts LoraLoaderModelOnly switch cost to +0.50s (1.52s warm vs 2.02s switched at 1024^2, 8 steps), whereas a Python BF16 bypass runs at 2.84s (+1.32s slower). Stick to LoraLoaderModelOnly for speed, and save BF16 bypass for delicate style LoRAs where skipping INT8 requantization keeps +0.3% to +11.7% extra micro-sharpness (stock load_bypass_lora_for_models silently drops all 126 fused qkv slices on INT8 MOSS checkpoints unless unpacked by offset). Finally, if you run isnet-anime.onnx on CUDAExecutionProvider, don't cap gpu_mem_limit at 512 MiB (Conv_83 needs a 134 MB workspace and OOMs); 1536 MiB runs in 0.052s warm (6.07x faster than 0.314s CPU) for persistent servers, while one-shot CLI calls should stay on CPU to skip the 6.27s cuDNN cold init.

Downloads &amp; Open-Source CodeSynchronized ComfyUI 0.46 workflow pack (*.ui.json canvas + *.api.json graphs): Download Workflow Pack on Civitai (https://civitai.com/models/3065351) (ships drag-and-drop frontend canvases and matching API graphs compiled with cwc for 01 6.10s OPD 12-step + 7-step refine poster base, 02 10.22s 25+7 full style-LoRA two-pass, 03 0.15s hot-swap FLUX 3 Klein keep resolution BBox editing, and 04 a zero-custom-node built-in 12+8 fallback).

12-step OPD speed LoRA (moss_opd_fast12_v1.safetensors): MOSS Image Fast-12 Turbo (OPD) v1.0 on Civitai.

MOSS-Image two-pass node (comfyui-moss-accel): Hugging Face and GitHub (Apache-2.0, zero external pip dependencies).

ComfyUI workflow compiler, A-B-A benchmark harness &amp; release privacy scanner (agent-genops): GitHub (`agent-genops`).
