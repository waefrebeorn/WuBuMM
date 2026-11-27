# Latent Upscaler Discovery (2026-08-30)

## Discovery
- **Problem**: `minimax_h3_latent_upscaler_3d_bf16.safetensors` not found in DeepBeepMeep/MiniMax-H3 HF repo
- **Error**: 15-byte "Entry not found" page from HF
- **Impact**: Two-phase generation blocked (waited 18+ min for non-existent file)

## Solution
- **Location**: `LBH-123-AI/Minimax_h3_latent_Upscaler` (HuggingFace)
- **File**: `minimax_h3_latent_upscaler_3d_bf16.safetensors` (659 MB)
- **Download**: Direct HF URL, 691 MB total download

## Implementation
1. Download to `D:/code/Wan2GP/models/minimax_h3/`
2. Create hardlink: `D:/code/Wan2GP/ckpts/minimax_h3/minimax_h3_latent_upscaler_3d_bf16.safetensors`
3. Verify: `ls -lh /d/code/Wan2GP/ckpts/minimax_h3/minimax_h3_latent_upscaler_3d_bf16.safetensors`

## Verification
- Two-phase generation now works: 735s total (49s faster than 20-step non-turbo)
- Output: Valid 720×480 MP4 with H264+AAC
- GPU: 4827 MiB, 100% utilization during denoising

## Key Insight
The upscaler enables true two-phase workflow without blocking — critical for achieving maximum hardware utilization in H3 generation.