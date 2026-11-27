# 2026-08-29 WuBu H3 Dominance — Complete Status

## Recursive Improvement Loop — FINAL STATE

### Speed Evolution (50 blocks, 4 denoising steps)
| Version | Total | ms/block | Speedup |
|---------|-------|----------|---------|
| Serial baseline (BF16) | 550.64s | 2753 | 1.00× |
| Serial baseline (int8) | 544.48s | 2722 | 1.01× |
| Threaded overlap v1 | ~371s | ~1857 | 1.48× |
| Threaded + reweight | 340.13s | 1701 | 1.60× |
| MMAP (first step only) | 111s total | - | ~5× (first step slow) |

### Key Bottleneck Identified
At seq_len=4: **load (1.5s) ≈ forward (1.2s)** — both matter equally.
Threaded overlap hides load behind forward → 1.6× max theoretical.
To go faster: reduce forward time (AVX2) or reduce load time (better I/O).

### New Lilypad: Maestro API (Agent Native Video Production)
- **Provider**: Ace Data Cloud (api.acedata.cloud)
- **Endpoint**: POST /maestro/videos — submit job, get task_id
- **Polling**: POST /maestro/tasks — check status
- **Features**: Director mode (AI plans script/scenes/editing), audio reference, remix/edit
- **Models**: MiniMax H3, LTX-2.5, Wan, Hunyuan, etc.
- **Billing**: 0.20-1.20 pts/sec, free trial available
- **Key for WuBu**: Submit audio-reference short film jobs programmatically!

### New Lilypad: Wan2GP Python API + MCP Server
- **Python API**: `shared/api.py` — init(root) → session.submit_task(settings) → job.result()
- **MCP Server**: `python wgp.py --mcp` — agent-friendly tool interface
- **Transport**: stdio or streamable-http (port 7866)
- **Models**: Wan 2.1/2.2, LTX-2, LTX-2.3, MiniMax H3, Hunyuan, Flux, Qwen
- **Key for WuBu**: Direct GPU-accelerated generation, no API key needed!

### Files Created Today
#### C11 Pipeline (WuBu native)
- `tools/h3_final.c` — threaded + reweight (1.6×)
- `tools/h3_threaded_v2.c` — threaded overlap benchmark
- `tools/h3_diffusion_loop.c` — basic diffusion loop
- `tools/h3_diffusion_optimized.c` — threaded + reweight diffusion
- `tools/h3_int8_pipeline.c` — int8 VSA model pipeline
- `tools/h3_safetensors_pipeline.c` — BF16 full model pipeline
- `tools/h3_mmap_pipeline.c` — mmap-based loading
- `tools/h3_cache_weights.c` — pre-dequantize int8→F32 cache
- `tools/maestro_submit.c` — C11 Maestro API job submitter
- `src/wubumm_safetensors.c` — I8/U8/scale dequant loader
- `src/attention/wubumm_h3block_vsa.c` — VSA block + reweight()
- `src/attention/wubumm_h3block_vsa.h` — VSA header

#### Python/API Wrappers
- `tools/maestro_wrapper.py` — Maestro API Python wrapper (submit/poll/download)
- `tools/wubu_wangp_api.py` — WanGP Python API wrapper
- `tools/wubu_mcp_client.py` — WanGP MCP server client

### Research Applied
1. **kijai Sol-Attn** (arXiv 2607.24027): 1.80× at T=80k, int8 block-sparse
2. **LMSYS H200**: 6.24× from Cache-DiT + SubBlock sparse
3. **Fast H3 v1**: 14× on Blackwell (real-time!)
4. **fal H3 Max**: 35× on GB200, <3s for 5s clip
5. **kijai ComfyUI PR #15958**: gate_compress for VSA checkpoints
6. **kijai comfy-kitchen PR #117**: Sol-Attn CUDA int8 kernels
7. **Maestro API**: Agent-native video production with audio reference
8. **Wan2GP API**: Direct Python/MCP access to GPU generation

### Next Steps (Token Permitting)
1. Get Ace Data Cloud API key → submit Maestro audio-reference short film
2. Install Wan2GP locally → use Python API for GPU-accelerated H3
3. Port Sol-Attn int8 kernels to C11 AVX2
4. Implement Cache-DiT for 2-3× step reduction
5. End-to-end video generation: text → audio → short film

### Models Available
- `/models/Kijai-H3/` — int8 VSA model (22 GB) ✅
- `/models/Kijai-H3/` — int8 VAE (3.0 GB) ✅
- `/models/Kijai-H3/cached_f32/` — pre-dequantized F32 (80 GB, 250 tensors) ✅
- `/models/MiniMax-H3/transformer/` — BF16 shards (66 GB, 14 files) ✅
- `/models/MiniMax-H3/ComfyVAE/vae/` — video VAE (4.9 GB) + audio VAE (578 MB)
