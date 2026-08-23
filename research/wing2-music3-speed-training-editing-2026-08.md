# WuBuMM Research Wing 2 — MiniMax Music3 Speed / Training / Editing Ecosystem
Compiled: 2026-08-23. Rig context: RTX 2080 Super 8GB; Music3 Turbo LoRA folded into F16 GGUF (8-step, corr 0.65 vs 16-step, 239.7s per 30s stereo ≈ 8× realtime deficit).

**Legend:** ✅ VERIFIED (official repo/paper/docs or reproducible numbers) · ⚠️ CLAIMED-UNVERIFIED (community post/blog, no independent measurement) · 🚩 DA risk noted.

---

## A. Speeding up Music3 generation

### A1. Step distillation / Turbo LoRAs
| Item | Status | Details |
|---|---|---|
| guillaume127/MiniMax-Music-3-Turbo-FP8 + 8-step LoRA | ⚠️ | HF: https://huggingface.co/guillaume127/MiniMax-Music-3-Turbo-FP8 — "Turbo FP8 & 8-Step LoRA (ComfyUI Optimized)" (X post by riddi0908, ~Aug 2026). This is the LoRA we already folded. No published training details/metrics beyond community eyeballing. 🚩 FP8 targets Ada+ (fp8 matmul); on Turing/2080S it must dequant → no speed win from the FP8 part itself, only from step count. |
| **No Music3-specific 4-step or rank>64 turbo found** | ✅ (absence) | Extensive search: nothing beyond guillaume127's 8-step for the *Music* DiT as of Aug 2026. The 4-step work is all on H3 (video), not Music3 audio-only. Open lane for us. |
| larryvrh/MiniMax-H3-Turbo-Lora | ✅ | https://huggingface.co/larryvrh/MiniMax-H3-Turbo-Lora — 4–8 step sampling vs ~20 baseline (~5× claimed). Checkpoint guidance: v4-600 for 6–8 steps; v1-850 friendlier at 4-step heavy motion. Relevant if we ever render H3 music videos; also a recipe template (step-schedule-aware checkpoint selection) for a Music3 v2 distill. |
| lightx2v MiniMax H3 8-step Turbo v1.0 | ⚠️ | Reddit r/StableDiffusion 1vlga9z — trained at 544p; users say "audio got a lot better" with the LoRA. Confirms audio branch tolerates few-step distillation. |
| ModelTC/Minimax-H3-Turbo | ✅ | https://github.com/ModelTC/Minimax-H3-Turbo — official-style LoRA checkpoints + Diffusers batch inference + ComfyUI workflows. Batch inference code here is directly portable to our Music3 pipeline. |

### A2. LLM skipping / caching (Global 8B)
| Item | Status | Details |
|---|---|---|
| ACE-Step 1.5 skip-LM precedent | ✅ | ACE-Step-1.5 repo (PR #886 extract, #1287 complete/lego, Aug 16 2026): LM skip promoted to default for source-conditioned tasks — `use_lm = (thinking or need_lm_for_cot) and not skip_lm`. Trade-off documented: lose CoT caption enrichment, keep DiT conditioning via params. **Directly transferable pattern:** Music3's 8B Global LLM mainly emits lyric-alignment/caption tokens; caching its output per (lyrics, caption) pair makes repeat renders of the same song nearly LLM-free. No Music3-specific skip implementation exists yet. |
| KV-cache reuse across segments | ⚠️ (inference only) | Standard causal-LM prefix caching applies since lyrics are processed sequentially; nobody has published Music3 numbers. 🚩 unverified that Music3's Global LLM uses plain causal attention (may be bidirectional over lyrics). Verify before investing. |

### A3. Quantized GGUF runs
| Item | Status | Details |
|---|---|---|
| Abiray/MiniMax-Music3-GGUF (DiT only, 2.46B) | ✅ | ModelScope mirror + HF: Q3_K_M→F16 for the Music3 DiT via city96 ComfyUI-GGUF; arch string `minimax_music3` first-class in patched llama.cpp builds (joeygambino/MiniMax-H3-GGUF notes ~40% of model is per-block adaln modulation 96768×2688/block, quantized like official int8_convrot). Q8_0 DiT ≈ 2.6GB — fits 8GB alongside text encoder easily. |
| unsloth MiniMax-H3 pruned GGUF (video model, NOT Music3) | ✅ | Pruned Q3_K_M 8.12–8.90 GiB fl2va/ref2va. Listed here to avoid confusion: these are the 33B H3 video DiTs, not our 2.4B Music DiT. |
| Official int8_convrot DiT + int8_convrot pruned text encoder | ✅ | ComfyUI docs: `minimax_music3_dit_int8_convrot.safetensors`, `minimax_music3_text_encoder_pruned_int8_convrot.safetensors` (https://docs.comfy.org/tutorials/audio/minimax/minimax-music-3). Baseline low-VRAM path. |
| DiffSynth-Studio Music3 pipeline with disk-offload VRAM config | ✅ | https://github.com/modelscope/DiffSynth-Studio docs/en/Model_Details/MiniMax-Music3.md — full component list confirms our architecture mapping: language_model (8B Global), rvq_depth_decoder, transformer (DiT), condition_encoder, vocoder. Runs with offload_dtype=disk → proof Music3 can run on small VRAM but slow. Default recipe: num_inference_steps=30, cfg_scale=1.7. |

🚩 DA risk: "8GB minimum" claims circulating (intelligentliving.co review) refer to aggressive offload, not resident inference. On 2080S expect heavy offload unless DiT GGUF Q4/Q8 + offloaded 8B LLM.

### A4. Batching
- ✅ ModelTC Minimax-H3-Turbo ships Diffusers **batch inference** — pattern portable.
- ⚠️ No measured Music3 batch-throughput numbers anywhere. With 2.4B DiT at 8 steps, batching 2–4 segments on 8GB is plausible only at Q4/Q5 quant. Unverified.
- ✅ (internal) Our own data point stands: 239.7s/30s stereo at 8 steps F16 → realtime needs ≥8× more. Candidate levers ranked: (1) Q8→Q4_K_M DiT + int8 text encoder resident, (2) LLM output caching/skip, (3) fewer flow steps via better distill (4-step target), (4) segment batching.

---

## B. Training / fine-tuning Music3

| Item | Status | Details |
|---|---|---|
| **RVQ tokenizer NOT released → full Music3 training blocked** | ✅ | Ostris (@ostrisai, X, ~Aug 2026): "the unreleased RVQ tokenizer is needed to train MiniMax Music3." Without the Flow-VAE/RVQ encoder side you cannot build (audio, latent) pairs for distillation or adaptation. 🚩 Implication: our Turbo-LoRA fold was possible only because guillaume127's adapter exists; training our OWN Music3 distill requires either MiniMax releasing the RVQ encoder or training a proxy tokenizer (large effort). |
| MiniMaxAI HF Spaces: MiniMax-Music3 Space + H3-Turbo-Lora Gradio LoRA-finetune Space | ⚠️ | Per LLM Daily newsletter (Aug 14 2026, buttondown.com/agent-k): companion spaces enable LoRA fine-tuning via Gradio — but these are H3/video-side and hosted inference; no local Music3 trainer shipped. |
| DiffSynth-Studio | ✅ | Supports Music3 inference; DiffSynth historically adds LoRA trainers for supported models — watch this repo for a Music3 train entry point. None visible yet (checked Aug 2026). |
| ComfyUI native LoRA training ecosystem | ✅ (adjacent) | ComfyUI changelog shows HunyuanVideo 1.5 meanflow distil + Qwen LoRA trainers — the meanflow-distill tooling is the closest open template for a Music3 flow-matching distill IF the RVQ encoder problem is solved. |
| Cross-pollination: ACE-Step 1.5 LoRA training | ✅ | arXiv 2602.00744: "train a LoRA from just a few songs to capture your style"; fm9.ai guide: 20–50 tracks min for style capture, 50–100 robust; WAV/FLAC 44.1k, loudnorm −14 LUFS, captions w/ genre/tempo/key/mood. Best-documented local music-LoRA workflow to copy for dataset prep discipline regardless of base model. |
| Voice/style adaptation via RVC instead of finetune | ✅ (strategy) | Consensus path (RVC WebUI guides, AICoverGen): generate instrumental+vocal stems, convert vocal stem via RVC, remix. Avoids touching Music3 weights entirely — this is exactly our WuBuRVC lane. |

---

## C. Editing generated music

| Capability | Status | Where |
|---|---|---|
| Repaint / Extend / Cover (inpaint-outpaint of regions) natively in the model | ✅ (ACE-Step only) | ACE-Step 1.5 repo features: "Repaint & Edit — selective local audio editing and regeneration", "Track Separation", plus Extend/Cover tasks. ComfyUI nodes ship all of it (blog.comfy.org Purz post; r/StableDiffusion 1qxs5qv; ryanontheinside video "native repaint/extend/cover"). **Music3 has NO equivalent public editing tasks** — text-to-music only. |
| Stem separation | ✅ | ACE-Step 1.5 built-in track separation (vocals/drums/bass/other, custom stem lists per tobias-weiss production guide). Standalone alternative remains Demucs/MDX23 for arbitrary audio incl. Music3 output. |
| Music3 extend/re-generate region | ❌ gap | No public Music3 inpainting/outpainting workflow found. Workarounds: generate overlapping segments and crossfade (community practice, ⚠️ unverified quality); or use ACE-Step 1.5's edit stack on Music3 output (it accepts src_audio — but cross-model latent semantics don't transfer; would be regeneration, not true inpainting). 🚩 treat any "Music3 editing" marketing claims as false until a workflow appears. |
| Timeline/frame edits | ✅ (generic) | Pure post-processing (DAW/ffmpeg) unaffected by model choice. |

---

## D. Model combos & cross-pollination

| Combo | Status | Notes |
|---|---|---|
| Music3 + RVC (WuBuRVC) | ✅ strategy | Established chain: gen song → stem-split vocals (Demucs/ACE-Step sep) → RVC voice conversion → remix. AICoverGen (github SociallyIneptWeeb) is the reference CLI pipeline (pitch, index_rate, RMS mix, protect, reverb params). Our C11 engine already covers the RVC leg. |
| Music3 → H3 music-video (joint AV) | ✅ | ComfyUI workflows pair Music3 audio with H3 Turbo 4-step video (YouTube W2UdoMqN8CE; facebook comfyui groups). H3 Turbo LoRA gives ~5× on the AV leg. Optional future lane. |
| ACE-Step 1.5 as the editing/completion engine | ✅ | <4GB VRAM, <10s/full-song on RTX 3090, <2s on A100 (paper arXiv 2602.00744); turbo 2B variant targets 6–8GB GPUs with 0.6B 5Hz LM (official VRAM table). Strong candidate to sit beside Music3: Music3 for quality long-form generation, ACE-Step for repaint/extend/separate/lego-completion. 🚩 paper speed numbers are vendor-reported; Clore guide's "GTX 1060 in 15–20s" is optimistic-tier — verify on 2080S ourselves before planning around it. |
| YuE | ✅ (deprioritized) | 7B, 16GB fp16 min, ~12× slower than realtime even on RTX 4090 (it-jim 2026 test). Not useful on 8GB. |
| Stable Audio Open 1.5 | ✅ (niche) | ~1.1B, 47s cap, sound design/textures — not a song model; useful for fills/SFX stems only. |
| DiffRhythm 2 / HeartMuLa | ⚠️ | Mentioned in it-jim comparison; fast full-song candidates worth a follow-up probe if ACE-Step disappoints. Not researched deep here. |

---

## E. Action items for WuBuMM
1. **Speed**: quantize Music3 DiT to Q4_K_M/Q8 GGUF (Abiray quants ready) + keep int8_convrot pruned text encoder resident; implement Global-LLM output cache keyed on (caption, lyrics) — biggest untapped win since LLM likely dominates our 239.7s. Measure split first (LLM vs DiT vs vocoder).
2. **Distill**: no 4-step Music3 LoRA exists — attempt own meanflow/LCM-style distill blocked by missing RVQ encoder (Ostris). Alternative: continue folding external LoRAs when they appear; monitor guillaume127 + larryvrh + ModelTC repos.
3. **Editing**: adopt ACE-Step 1.5 (turbo 2B) as the edit/extend/separate engine next to Music3; benchmark on 2080S before committing.
4. **Training**: dataset-prep discipline from fm9.ai ACE-Step guide (−14 LUFS loudnorm, 20–100 clips, tagged captions) reusable for any future Music3-side finetune if RVQ encoder releases.

## Key URLs
- https://huggingface.co/guillaume127/MiniMax-Music-3-Turbo-FP8
- https://huggingface.co/larryvrh/MiniMax-H3-Turbo-Lora · https://github.com/ModelTC/Minimax-H3-Turbo
- https://github.com/modelscope/DiffSynth-Studio (docs MiniMax-Music3.md) · https://docs.comfy.org/tutorials/audio/minimax/minimax-music-3
- ModelScope Abiray/MiniMax-Music3-GGUF · https://github.com/MiniMax-AI/awesome-minimax-h3-integration
- https://github.com/ace-step/ACE-Step-1.5 · https://arxiv.org/html/2602.00744v1 · https://fm9.ai/ace-step/lora-training · https://blog.comfy.org/p/ace-step-15-is-now-available-in-comfyui
- https://github.com/SociallyIneptWeeb/AICoverGen · @ostrisai X post (RVQ tokenizer training blocker)
