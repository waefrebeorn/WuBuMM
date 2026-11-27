# 2026-08-29 H3 Recursive Improvement Loop — Progress

## Speed Evolution
| Version | Total (4 steps) | Per step | ms/block | Speedup |
|---------|----------------|----------|----------|---------|
| Serial baseline | 550.64 sec | 137.66 sec | 2753 ms | 1.00× |
| + FTZ+DAZ | ~550 sec | ~137 sec | ~2750 ms | ~1.00× (no win at seq=4) |
| + Threaded overlap v2 | ~371 sec est | ~93 sec | ~1857 ms | 1.48× |
| + Threaded + reweight | 353.82 sec | 88.45 sec | 1769 ms | 1.55× |
| **TARGET** | **<100 sec** | **<25 sec** | **<500 ms** | **>5×** |

## Bottleneck Analysis (seq_len=4)
- **Load**: ~1500 ms/block (disk I/O + int8→F32 dequant) — 55% of time
- **Forward**: ~1200 ms/block (GEMM + attention) — 45% of time
- **Threaded overlap**: load hidden behind forward → ~1700 ms/block effective

## Remaining Optimizations (Priority Order)
1. **Cache dequantized weights** — write F32 weights to disk once, mmap on subsequent runs
   - Eliminates int8→F32 dequant on every load
   - Expected: load 1500ms → 300ms (5× faster disk read of pre-dequantized)
2. **AVX2 GEMM for attention QK^T** — currently scalar at seq_len=4
   - Only matters at longer seq_len
3. **Parallel dequant** — use multiple threads to dequantize int8→F32
4. **Memory-map weights** — mmap the safetensors file, page on demand
5. **Cache-DiT** — skip denoising steps (2-3× at diffusion level)
6. **Quantized attention** — int8 QK dot product (like kijai's Sol-Attn)

## Research Applied
- kijai Sol-Attn (arXiv 2607.24027): 1.80× at T=80k, cos≈0.97
- LMSYS H200: 6.24× from Cache-DiT + SubBlock sparse
- Fast H3 v1: 14× on Blackwell (real-time!)
- fal H3 Max: 35× on GB200, <3 sec for 5s clip

## Files Created Today
- `tools/h3_diffusion_loop.c` — basic diffusion loop
- `tools/h3_diffusion_optimized.c` — threaded + reweight (1.55×)
- `tools/h3_threaded_v2.c` — threaded overlap benchmark
- `tools/h3_int8_pipeline.c` — int8 VSA model pipeline
- `tools/h3_safetensors_pipeline.c` — BF16 full model pipeline
- `src/wubumm_safetensors.c` — I8/U8/scale dequant support
- `src/attention/wubumm_h3block_vsa.c` — reweight() added
- `tests/test_seq_scaling.c` — benchmark harness

## Models Downloaded
- `/models/Kijai-H3/` — int8 VSA model (22 GB) ✅
- `/models/Kijai-H3/` — int8 VAE (3.2 GB, downloading)
- `/models/MiniMax-H3/transformer/` — BF16 shards (66 GB) ✅
- `/models/MiniMax-H3/ComfyVAE/vae/` — video VAE (4.9 GB) + audio VAE (578 MB)
