# WuBuMM Research Binge — 25 Steps to Kevin Bacon

## Mission
Deep research the papers, equations, community implementations, and discoveries
behind the WuBuMM C11 engine components. Find everything: original papers,
derivations, GitHub repos, forum discussions, bug reports, edge cases.

## Engine Components to Research

### 1. Flow Matching (Music3 core)
- Conditional flow matching, probability paths, FM objectives
- Lipman et al. 2023 "Flow Matching for Generative Modeling"
- Conditional transport, OT paths, learnable vector fields
- Community implementations (PyTorch, JAX, diffusion forks)

### 2. Qwen3 LLM (Music3 language model)
- Qwen3 architecture: GQA, QK-norm, RoPE rope_base=1e6, fused FFN
- BF16 weights, Blobfish/HF format, column-major weight storage
- Qwen3 technical report, 8B / 0.8B specs
- Community implementations (transformers, vLLM, llama.cpp)

### 3. GQA (Grouped-Query Attention)
- Aiden et al. 2023 "GQA: Training Generalized Multi-Query Transformer Models"
- Multi-query, grouped-query, multi-headattention spectrum
- KV-cache sharing, inference speedup, community bugs

### 4. RMSNorm
- Zhang & Sennrich 2019 "Root Mean Square Layer Normalization"
- RMSNorm vs LayerNorm, epsilon values, fused implementations
- Community implementations (FlashAttention, Triton, C)

### 5. RoPE (Rotary Position Embedding)
- Su et al. 2021 "RoPE: Rotational Position Embedding"
- Frequency tables, base parameter (1e4 vs 1e6), partial rotary
- Community implementations, NTK-aware scaling, YaRN

### 6. SiLU / Swish / Fused FFN
- SiLU activation (Elfving et al. 2019, Hendrycks & Gimpel 2016)
- Fused gate-up projection (SwiGLU variant)
- Community fused kernel implementations

### 7. BF16 (Brain Float 16)
- Kalamkar et al. 2019 "A Study of BFLOAT16 for Deep Learning Training"
- BF16 vs FP16 vs INT8, hardware support (Turing, Ampere, Hopper)
- Conversion: BF16→F32, BF16→FP32 precision characteristics

### 8. NVFP4 / Quantization
- FP4 inference, NVFP4 format, microscaling
- Community quantization implementations (GGUF, GPTQ, AWQ)

### 9. Music / Audio Generation
- MusicLM, MusicGen, AudioLDM — flow matching for audio
- Minimax-Music3 architecture specifics
- RVC, voice conversion, HuBERT features

### 10. Community Bugs & Discoveries
- Known GQA implementation bugs
- Column-major vs row-major weight storage issues
- nn.Linear no-transpose semantics
- BF16 precision accumulation bugs

## Weekly Sweeps (referenced, save everything)
- [Week of 2026-08-19](week_of_2026_08_19.md) — H3 (FL2VA/Ref2VA, MM-RoPE, 33B Omni-Transformer,
  Qwen3-VL-32B encoder, f16t4d24 VAE), Music3 (8B+0.6B Hybrid-LM, hidden-state fusion, 2.4B FM,
  123M Flow-VAE, 8-layer RVQ), llama.cpp/GGUF lineage, flow-matching DiT arXiv, Open-Sora.
  All claims carry primary `[ref]` URLs. Validates wubumm_cond_enc wiring (Bug #2) + confirms
  wubumm_h3model.c geometry is correct vs published config.
