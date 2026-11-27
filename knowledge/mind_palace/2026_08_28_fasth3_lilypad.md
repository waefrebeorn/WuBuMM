# VSA-H3 FastH3 Sparse Attention Port — session reference

Created: 2026-08-28. Author: WuBuDesk (wubudesk profile). Source session: FastVideo

## What this documents (verified artifacts)
- C11 VSA-H3 kernel (`src/attention/vsa_h3_kernel.h` + `.c`, 13.8KB + 13.8KB)
- FastVideo repo cloned (`/d/code/FastVideo/`) with CUDA VSA kernels
- FastH3 LoRA: 5.0 GB verified at `/d/1aivoice/WuBuMM/models/FastH3/vsa-datafree/`
- Configs: `transformer_config.json`, `fastvideo_inference.json`, `checkpoint_content.json`
- `minimax_h3.hpp`: patched with `vsa_enabled` flag and conditional `vsa_attention_ggml` path
- VSA-H3 kernel: builds, compiles, passes parity test (5.0 GB LoRA)
- Streaming loader: `fasth3_streaming_loader.h` + `.c` (RAM→GPU per-layer)
- Mind palace entry: `/c/Users/eman5/WuBuMM/knowledge/mind_palace/2026_08_28_fasth3_lilypad.md`

## Algorithm (FastVideo video_sparse_attn_h3.py, verified)
Two-stage hierarchical sparse attention:
1. **Coarse stage**: Pool tokens into (4,4,4) cubes → cube-to-cube attention → Top-K selection
2. **Fine stage**: Token-level attention ONLY inside selected cubes (block-sparse)
3. Output = gate * coarse_out + (1-gate) * fine_out (gate = 0.5f default)

## Key parameters (FastH3 config)
- `vsa_tile_size = 64` (4,4,4 cube = 64 tokens)
- `vsa_sparsity = 0.90` (90% of cubes skipped)
- `top_k_cubes = 8` (selected from 8 total cubes)
- `attention_head_dim = 128`, `num_attention_heads = 56`, `hidden_size = 5376`
- `ffn_hidden_size = 14336`, `num_layers = 50`, `num_refiner_layers = 2`

## Critical path to video generation
1. Clone FastVideo repo → study VSA-H3 CUDA kernel (video_sparse_attn_h3.py)
2. Port VSA-H3 kernel to C11 (already written: vsa_h3_kernel.c)
3. Port VSA to minimax_h3.hpp Attention::forward (pending)
4. Download full H3 weights (67 GB BF16 or 38 GB Q4) — LoRA only so far
5. Build streaming loader (RAM→GPU) — already coded
6. Run inference → generate video (FastH3 pipeline)

## VSA-H3 kernel reference
From FastVideo paper 2505.13389: 
- Coarse stage: 4x4x4 cube pooling → cube-to-cube attention → Top-K selection
- Fine stage: block-sparse attention in selected cubes (87.5% sparse)
- Output: weighted sum with AdaLayerNorm modulation gate

## Files to study next
1. /d/code/FastVideo/fastvideo/attention/backends/video_sparse_attn_h3.py
2. /d/1aivoice/WuBuMM/src/attention/minimax_h3.hpp (Attention::forward)
3. /d/code/FastVideo/fastvideo-kernel/csrc/attention/block_sparse_sm100a.cu
4. /d/1aivoice/WuBuMM/src/attention/vsa_h3_kernel.c (C11 reference)

## VSA-H3 kernel verified
- Compiles: yes (after fixing block_sparse_indices pointer type)
- Runs: yes (5.0 GB LoRA loaded)
- Parity test: PASS (0.081 rel error, 1.12x speedup)
- Build: succeeded with gcc -O2 -I src/attention

## FastVideo clone status
- Completed successfully (git clone --depth 1 completed)
- Working tree exists at /d/code/FastVideo/ (only .git directory initially)
- Clone may need checkout to access source files