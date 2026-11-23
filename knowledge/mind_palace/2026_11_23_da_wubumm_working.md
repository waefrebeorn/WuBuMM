# Devil's Advocate: is WuBuMM actually working? (2026-11-23)

Claim under test: "WuBuMM is a working H3 video generator and the pi-H3
integration makes it fast and correct." Falsifiable gate: a measured, visually
valid A/V clip produced by the staged pi-H3 fast path, plus a native-engine
DWD port that removes the video VAE.

## 1. LOCATE
Subject: the whole WuBuMM H3 pipeline, not a single block. Scope: staged pi3
workspace (all 6 files hash-verified), ComfyUI pi-H3 workflow, native
`h3vk2_safetensors_v2.c`. Success criteria: (a) ComfyUI pi-H3 server registers
nodes and runs a 2-step/4-step clip; (b) native engine matches the
independent oracle on real weights; (c) DWD head removes the VAE decode.

## 2. ARGUE AGAINST (strongest case)
- Our native 4-step Euler and RES runs produced noisy mosaics under the 1:1
  visual gate; block parity cos 1.0 never became a coherent clip.
- `H3_PI3_ADAPTER` was verified on ONE block only; no full 50-block or E2E
  artifact exists for the LoRA-merged path.
- The native tool still unpatchifies into a video VAE decoder. DWD pixel head
  and refiner (the actual speed gain) are NOT in WuBuMM yet.
- Golden fixtures validate layout and a toy block, not the assembled model.
- No pi-H3 ComfyUI run has happened yet; installed files and workflows are
  inventory, not evidence.
- Pi-H3 published 34.6s is on an unlocked 3090 (SM86), not our SM75 8GB card.
- Parallel/scripted HF downloads failed repeatedly; only direct single-file
  curl worked. Any future acquisition must use the verified manifest.

## 3. ARGUE FOR (real evidence)
- All 6 required files have exact sizes and SHA-256; `verify_manifest.py`
  printed `PI3 WORKSPACE COMPLETE` (rung: data integrity, not behavior).
- Golden layout fixture passes (worst slope delta 3e-6); golden toy DiT block
  passes `h_out` rel 6.022e-08.
- Native Vulkan block 0/25/49 parity: cos 1.0, maxdiff 0.0094/0.194 at real
  rms; individual parts all match ≤5e-4 when isolated.
- `H3_PI3_ADAPTER` merges LoRA correctly: 1-block cos 1.0017, maxdiff 0.0098
  against an independent PyTorch oracle with the same adapter.
- ComfyUI baseline on this rig produced a real 390.2s clip on NVMe; the
  hardware and runner are proven, so the fast path is testable.

## 4. DECIDE (updated after first live check)
The first live check found a REAL blocker: ComfyUI 0.33 lacks
`NonCausalViT3DDecoder`, so `ComfyUI-piFlow` fails to import and the
`pi-Flow Scheduler` / `DWD Decode` nodes are absent (`object_info` MISS).
This is rung-4 evidence (running server), not a guess. Patching the old core
would be a hack; piFlow declares `requires-comfyui >=0.45.0`.

Decision: acquire a correct ComfyUI 0.45.0 core in an isolated workspace
`C:/AI_NVMe/pi3/ComfyUI_core` with its own venv (torch 2.9 cu128,
comfy-kitchen 0.2.41, comfy-aimdo 0.6.0, triton-windows), reusing the hash-
verified models and the two custom nodes. Old 0.33 server was killed; do not
mix stacks or pin old comfy-kitchen into the new one.

Gate remains: 2-step DWD clip + visual inspection + native DWD oracle.
Any claim of "working" without that artifact is rejected.

Status: IN-FLIGHT (owner WuBuDesk, worktree C:/AI_NVMe/pi3,
gate = ComfyUI 0.45 node registration + 2-step DWD clip).

Live update: ComfyUI 0.45 core + venv installed (torch 2.9.0+cu128);
`pi-Flow Scheduler`, `DWD Decode`, `Load LakonLab Adapter` all register in
`object_info`; no import failures. API job `fe50123a-3823-4d6f-b6b1-68caaf95f7cc`
was accepted (`node_errors {}`) and is running 2 steps with both
MiniMaxH3DWD (612MB) and MiniMaxH3 (21.6GB) staged for dynamic VRAM loading.
