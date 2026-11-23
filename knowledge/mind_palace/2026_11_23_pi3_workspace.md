# pi-H3 workspace organization (2026-11-23)

User order: "ACQUIRE all needed files and organize". No generation until the
manifest is complete. Workspace: `C:\AI_NVMe\pi3` (NVMe, not HDD).

## Acquired / staged
- Text encoder: `models/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors`
  (hard link to hash-verified C:\AI_NVMe copy; 15,687,142,551 B,
  sha256 35a88d51044231fe332301d7a62aa81e3f2cba62febeb446e2c1e3e0ef76f2c6).
- 4-step DWD adapter: `models/loras/pi_h3_4step_dwd_adapter_int8_convrot.safetensors`
  (hard link; 2,192,176,240 B,
  sha256 a2fa1caae2cd4a12f85cc3eccd2a360fe9dabf430623d47deca619605e96ee6d).
- Audio VAE FP32: `models/vae/minimax_h3_audio_vae_fp32.safetensors`
  (605,254,808 B expected).
- Workflows: all `pi-H3*.json` copied from `Lakonik/ComfyUI-piFlow`; use
  `pi-H3-DWD-KJ-Sol.json` on this SM75 card.
- Custom nodes installed: `ComfyUI-piFlow`, `ComfyUI-SolAttn_triton`;
  `triton-windows` 3.9.0 installed in `.venv_wubumm`.
- ComfyUI `extra_model_paths.yaml` has a `pi3:` root pointing at the workspace.

## Acquisition complete
- Base DiT: 20,970,379,616 B, sha256
  `e889202c41dafb67b10d67b97f0d8541508036a6090af23425a5c2615d03c47a`.
- Video VAE int8 convrot: 2,811,065,184 B, sha256
  `52a2c8c73583c86e4f41cdcce3a6ad0ea562987bc0bf3d60a0cef5f5c8e60c0e`.
- 2-step adapter: 2,192,176,240 B, sha256
  `ef98527409eee4eaec8183265f4ee22d265680524237fae7149dbc203e11e739`.
- Audio VAE: 605,254,808 B, sha256
  `8e505d95dd1561d47abd43d4238fd40d9bb1ae9e147ed0a4cba778d76ae4db48`.
- Parallel/sequential scripts failed for the two large files (`got=0`); direct
  sequential `curl.exe -L` retries succeeded. Record this: scripted parallel
  HF downloads are unreliable on this host, direct one-at-a-time works.
- `verify_manifest.py` checks all six sizes + hashes, workflows and custom nodes.

## Rules
- Generation gate: `verify_manifest.py` must print `PI3 WORKSPACE COMPLETE`.
- Use the KJ-Sol BF16 workflow, not built-in INT8 Sol (quality fix 9f211e98).
- Native WuBuMM engine already merges the pi-H3 LoRA via `H3_PI3_ADAPTER`;
  DWD pixel head/refiner remains the port target.
