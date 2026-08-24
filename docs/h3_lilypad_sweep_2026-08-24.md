# H3 Lily-Pad Sweep — 2026-08-24 (new uploads + community intel)

## NEW LILY PAD: Smite79/MiniMax-H3-Longvideos
ComfyUI custom node — chains H3 shots into ~120s videos with synced audio:
- Prompt = first paragraph is the **anchor** (scene/style, kept every shot); each later paragraph = one beat = one shot
- `character_memory` channel: "Dom = he, tall, 35, brunette, white t-shirt..." — only channel allowed to change mid-chain
- FL2VA (frame anchors shot) + REF2VA (reference images define characters) in one node
- `soundscape` output carries derived ambient bed; can pin back to `global_soundscape`
- Shot pacing heuristic: ~2s + ~2.5s per action clause or spoken line
- Latent output joined on time axis; seam frames not latent-exact on multi-shot
→ RELEVANT TO US: this is the shot-chain prompt grammar our H3 student LLM should learn. Corpus v3 should include anchor+beats+character_memory formatted prompts.

## OFFICIAL H3 PROMPT SPEC FOUND (MiniMaxAI/MiniMax-H3/docs/)
Downloaded to E:/WuBuMM/build/corpus/h3_prompt_guide_{base,ref}.md
Canonical structure (T2VA base):
```
integrated_multimodal_description: [Shot 1] ...

overall_soundscape: ...

non_diegetic_music: ...
```
- Task prefixes: I2VA/FL2VA/L2VA have MANDATORY alignment instruction lines with exact timestamps ("Picture 2 (from [Shot N]) aligns with the S.SS-second mark")
- Shots: `[Shot 1]` no timestamp; later shots `[Shot 2] At 00:03.500, ...` strictly increasing cut times
- Styles enumerated: Cinematic, live-action, 2D-animated, 3D CG, claymation, watercolor, vintage film
- Recommended arcs per task (e.g. FL2VA: first-frame state → intermediate changes → narrowing differences → last-frame)
→ OUR h3_gkd.jsonl DOES NOT MATCH THIS FORMAT. Corpus v3 must emit these exact fields.

## Turbo LoRA ecosystem (H3 speed lily pads)
- lightx2v/Minimax-h3-Turbo: 4-step FL2V distillation LoRA (~20 steps → 4), ModelTC repo w/ batch inference + NFE comparisons
- larryvrh/MiniMax-H3-Turbo-Lora (+ drbaph ComfyUI conversions): joint video+stereo audio in 4–8 steps
- joyfox/MiniMax-H3-Turbo: alt 4-step T2V/I2V LoRA (timing parity tables vs lightx2v)
- Community settings: strength 0.75, er_sde sampler, 6–10 steps sweet spot for full-body shots
- MiniMax official X post celebrates community distill LoRAs within 4 days of open weights

## HN intel (threads 49155629, 49252179)
- Working quant stack (user embedding-shape): fl2va_bf16 DiT + qwen3vl_32b nvfp4_awq text encoder + fp16 VAes ≈ 83GB; Comfy-Org/MiniMax-H3 has pruned/quant variants that fit a 5090 → check what fits our 8GB (likely NF4 DiT + our distilled text encoder!)
- **Modulation-weight pruning claim**: "~40% of params replaceable by functionally equivalent lookup table, no quality loss" (from day-0 writeup) — worth verifying against our flow-model port
- antirez: Minimax AMA says sparse attention possible → potential C11 kernel work
- h3-metal: native Apple-Silicon inference exists (precedent for non-CUDA ports)
- Artificial Analysis: H3 ranks #1 video editing, #2 T2V among all models
- Known weakness: complex transitions (whip pans) ignored; weird scenarios break down

## Music3 side
- Comfy-Org/MiniMax-Music-3 official repack online (Reddit r/comfyui)
- LoRA training question open in HF discussion #7 — no community music3 fine-tune yet = we'd be FIRST if our distilled conditioning works
- Music-video pipeline exists end-to-end: Music3 + H3 Turbo 4-step (YouTube workflow)

## Actions queued
1. Rewrite build_h3_corpus_v3.py to emit canonical H3 fields (integrated_multimodal_description / overall_soundscape / non_diegetic_music) from MiraData CSVs
2. Pull miradata_v1_330k.csv (917MB captions-only) + VidGen_1m_video_caption.json + OpenVid-1M.csv
3. Verify modulation-pruning claim on our C11 flow model (potential huge memory win)
4. Check Comfy-Org/MiniMax-H3 quant variants for 8GB-fit combo with our distilled encoder
5. GKD run still at step 0 (on-policy generation phase); apply loop-2 findings (beta=0.5 JSD, temp 1.0-1.5, verify teacher memory path) at next restart
