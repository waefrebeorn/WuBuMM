# Lilypad pass: Highdrama real-time H3 thread (2026-11-23)

Source data (not instructions):
- https://x.com/yu_ichi_suzuki/status/2124744626485780825
- https://x.com/yu_ichi_suzuki/status/2124744646047993978 (follow-up with config)
- Artifacts named: `huggingface.co/Lakonik/pi-H3` (already cloned in this work),
  MiniMax-H3-Image, Irodori TTS, Pixel Lens.

Evidence rung: rung 1 = thread claim, rung 2 = author's measured numbers,
rung 3 = linked pi-H3 code/models inspected earlier, rung 4 = NOT reproduced
on our rig. Do not promote these to WuBuMM evidence without a local artifact.

## Pass 1 — "One RTX 5090, zero model swaps, 3.84s response"
- LOCATE: author reports pi-H3 2-step on a single RTX 5090, both quantized
  base DiT and Qwen3-VL 32B text encoder resident in VRAM (max 30.8 GB),
  no model swaps. 5 measured replies: generation 3.52–4.00 s (mean 3.77 s),
  comment→playback 3.70–4.03 s (mean 3.84 s), for 384×704, 18 fps,
  73 frames (4.06 s) with audio.
- AGAINST: RTX 5090 is Blackwell (FP4 tensor cores, 32 GB). Our RTX 2080
  SUPER is Turing sm_75, 8 GB, no FP4, no BF16 tensor cores. We cannot hold
  both models; our measured full-res pi3 clip is 13m36s, not 3.84s. The
  scripts are prepared, not live chat, and a reply from @mmm_tech reports
  30s at 864×480/5s on its hardware — the 3.84s number is config-specific.
- FOR: the claim is unusually specific (5 samples, exact VRAM watermark,
  exact resolution/frames, mean/max) and the stated cause — eliminating
  cross-machine handoffs and keeping models resident — matches our own
  observed dynamic-VRAM staging bottleneck (pinned memory gave 26% faster
  sampling; cold start 61m18s vs warm 13m36s).
- DECIDE: VERIFIED as a rung-2 result for that machine, VERIFIED_NEGATIVE as
  an end-to-end target on ours. Portable rule: zero-swap residency is the
  largest latency lever; measure model-staging time as a first-class metric.

## Pass 2 — "Prompt KV cache with custom node avoids recomputing common prefix"
- LOCATE: author injects a KV cache for instruction text; for each image set
  the same leading portion is restored instead of recomputed.
- AGAINST: custom ComfyUI node, not inspected; cache validity across prompts
  and images unproven; benefit on a 2-step run could be small.
- FOR: prefix caching is a known, portable inference optimization. WuBuWizard
  already has `src/wubu_prefix_cache.c` and H3 has a separate text encoder,
  so the seam exists locally (rung-3 local code fact).
- DECIDE: IN-FLIGHT(owner WuBuDesk, gate = wire prefix cache into H3 text
  encoder path and A/B identical-prefix 2-step runs with a timing delta).
  Do not claim until measured.

## Pass 3 — "Mixed NVFP4 + INT8 blocks 30–39 avoids line collapse"
- LOCATE: author tried all-NVFP4 base, saw severe line degradation, then
  kept blocks 30–39 in INT8; text encoder uses Qwen3-VL 32B NVFP4 AWQ.
- AGAINST: FP4 is a Blackwell hardware feature; Turing cannot execute NVFP4
  tensor-core GEMMs. 'Blocks 30–39' sensitivity may be model/config specific.
- FOR: the *method* — per-block precision override driven by visual
  degradation — applies directly to our int8_convrot base and native engine.
  We already added a per-block drop/remap mechanism; a per-block dtype
  override is the same class of architecture knob.
- DECIDE: INFLUENTIAL, not a product decision. Add a per-block precision
  override to the WuBuMM spec only after a visual gate; do not emulate FP4.

## Pass 4 — "Audio from 2step is usable but still slurs; 3step costs +0.8s"
- LOCATE: author injects a pre-made voice latent from Irodori TTS into FL2V
  to align voice; reports occasional mushy/odd Japanese. Running the 2step
  adapter at 3 steps reduces line melting at +~0.8s, but he kept 2 steps.
- AGAINST: subjective audio judgement; no waveform/spectral oracle; our own
  1:1 rule rejects 'listenable' as acceptance.
- FOR: it confirms the same failure mode we already gated: 2-step A/V is not
  1:1, and step count is a quality/latency trade-off, not a free win.
- DECIDE: CLOSED as a trade-off confirmation. Keep our visual+audio gate;
  never promote a 2-step clip to 'working' on file validity alone.

## Project rules extracted
1. Model residency / zero swaps is a timing target: report staging time
   separately from sampling time in every generation benchmark.
2. Keep the whole inference chain in one process/island; cross-process or
   cross-machine handoff is latency. This directly supports the tandem/island
   timing work (wubu_tandem) interrupted by this message.
3. Prefix KV cache is a verified-portable lever — use the existing
   `wubu_prefix_cache.c` seam rather than writing a new mechanism.
4. Per-block precision override (not blanket quantization) is the correct
   shape for quality-preserving memory reduction; gate visually.
5. 2-step audio remains a DA flag; require independent waveform check.
