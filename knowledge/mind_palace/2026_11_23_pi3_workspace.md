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

## Downloading in parallel (proc_92bdc58d62f7)
- `models/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors` — 20,970,379,616 B
- `models/vae/minimax_h3_video_vae_int8_convrot.safetensors` — 2,811,065,184 B
- `models/loras/pi_h3_2step_dwd_adapter_int8_convrot.safetensors` — 2,192,176,240 B
- audio VAE recheck (already complete)
- `logs/acquire.log` records size + SHA-256 for every file and ends with
  `ACQUIRE DONE`.

## Rules
- Do not start generation until every file's size line says `match=YES`.
- Use the KJ-Sol BF16 workflow, not built-in INT8 Sol (quality fix 9f211e98).
- Native WuBuMM engine already merges the pi-H3 LoRA via `H3_PI3_ADAPTER`;
  DWD pixel head/refiner remains the port target.
