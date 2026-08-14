# WuBuMM KERNEL RESEARCH BASE

> The fastest, best kernels — synthesized from WuBuRVC's hard-won lessons,
> wubuwizard's H3/MM kernels, and fresh analysis for the two MiniMax models.
> Status: 2026-08-14. Method: Triple-DA, isolate-then-compare (boss's method).

## The two targets

| Model | Compute profile | Hot ops | Native kernel targets |
|-------|----------------|---------|-----------------------|
| **MiniMax-Music3** (song, 32kHz stereo) | 8B Qwen3 LLM + 0.6B local + 2.4B Flow-Matching transformer + RVQ depth decoder + Flow-VAE vocoder | GQA attention, FFN GEMMs, flow-matching denoise steps, RVQ codes, vocoder convs | AVX2 GEMM (have), GQA attention, RMSNorm (have), SiLU/tanh (have), conv1d/convT1d (Vulkan from WuBuRVC) |
| **MiniMax-H3** (video+audio, 24fps) | 20B diffusion transformer + 32B Qwen3-VL text encoder + video/audio VAEs | patch embed (have), 3D MM-RoPE (have), H3 hyperbolic act (have), diffusion denoise loop, VAEs | MM-RoPE (have), H3 act (have), patch embed (have), attention, conv VAEs |

## The kernel speed pillars (proven in WuBuRVC — DO NOT reinvent)

### P1. Folded Polynomial — range reduction is free accuracy
Source: WuBuRVC `knowledge/FOLDED_POLYNOMIAL.md` (KazeN64 / Silas Lock).
- Halve the polynomial domain at order n → accuracy × 2^(n+1). A 2nd-order
  poly over half the range beats a 3rd-order over the full range.
- sin/cos pair: cos on [0, π/4] + even symmetry + sin=cos(x−π/2) + quarter-rot
  bit-math. cos = sqrt(1−sin²) keeps the pair EXACTLY normalized.
- **Why it matters for Music3/H3**: the Flow-VAE vocoder and diffusion
  schedulers call sin/cos/exp/SiLU millions of times. libm sinf ≈ 30-40 cycles;
  a folded AVX2 poly is 5-8 FMA. Snake activation (2 sinf/element) is a
  potential 2.5s-per-track win on the vocoder path.
- AVX2 8-wide folded sin/cos/exp is a **P0 kernel** for WuBuMM.

### P2. Conv microkernel — register accumulation, im2col→GEMM
Source: WuBuRVC `knowledge/50_CPU_SPEED_FIXES.md` (items 1-10, 51 total).
- Register-accumulated microkernel (taps accumulate in YMM, output written once)
  = **160× on WuBuRVC's conv1d, bit-exact**. THE conv kernel pattern.
- im2col + GEMM for wide kernels; direct conv for small in_ch·k (pick per-layer).
- Output-channel blocking (input traffic ÷4); 2+ independent FMA chains for ILP.
- **Applies to**: Music3 vocoder convs (the 123M Flow-VAE decoder), H3 video/audio
  VAEs. These are the same conv1d/convT1d shapes WuBuRVC already cracked.

### P3. Vulkan accelerator — sync, fusion, staging (the GPU path)
Source: WuBuRVC `knowledge/VULKAN_KERNEL_OPTIMIZATION_RESEARCH.md`.
The verified truth (WuBuRVC measured, not guessed):
- **GPU is correct-but-slow when the CPU is idle** — user 0.015s on a 21s run
  means GPU-side waiting, not compute. Fix sync, not math.
- Single command buffer, submit once, wait once (removes ~294 submit+waitIdle).
- **Narrow barriers**: COMPUTE_SHADER→COMPUTE_SHADER with SHADER_WRITE→
  SHADER_READ|WRITE, not ALL_COMMANDS (up to 50%+ cost on barriers).
- **Device-local weight staging**: upload weights ONCE at load into
  DEVICE_LOCAL; never re-upload per chunk (WuBuRVC re-uploaded 110MB/chunk!).
- **Kernel fusion**: fuse lrelu/snake epilogue into the conv store (MDPI:
  2.91-3.13× for linear+ReLU fusion). One dispatch + one global round-trip saved
  per conv.
- Fence (not waitIdle) + double-buffered command buffer to overlap CPU recording
  with GPU execution.
- The **five bugs that bite** (from wubuwizard-engine-porting skill): init every
  Vulkan struct ={0}, per-dispatch descriptor pools, allocate all buffer slots at
  max size up-front, push constants must be the shader's declared bit patterns,
  submit-per-op is the only verified-correct sync on this NVIDIA driver.

### P4. The five-way backend (WuBuRVC's architecture — replicate in WuBuMM)
Three kernel backends with the SAME math, A/B verified:
- C11 CPU (`wubu_rvc_real.c`) — portable everywhere
- CUDA (`wubu_rvc_cuda.cu`) — NVIDIA sm_75 (our 2080S)
- **Vulkan (`wubu_vk.c` + GLSL)** — C-native, vendor-neutral, one kernel source
  on NVIDIA/AMD/Intel. Khronos: 85-100% of CUDA on NVIDIA.
- WuBuMM should be: **C11 CPU (AVX2) + Vulkan compute** — matches the boss's
  "hard acceleration of the graphics card in Vulkan as well as the CPU".

### P5. Memory/layout (51 fixes items 11-18)
- 64-byte cache-line alignment for all AVX buffers.
- Weight repacking ONCE at load, never during inference.
- Buffer pooling / arena instead of per-call malloc/free.
- mmap read-only weights (llama.cpp pattern) — no page faults in the hot loop.
- Fuse activations into the conv epilogue (one pass).
- Kill redundant memcpy — reuse buffers in place.

## WuBuMM kernel roadmap (priority order)

1. **P0 — AVX2 folded sin/cos/exp** (vocoder + scheduler + snake hot path). DONE:
   none yet. This is the single biggest scalar win.
2. **P0 — Qwen3 GQA attention** (the 8B LLM is the Music3 bottleneck; GQA
   kernels exist in wubuwizard to mine). 
3. **P0 — Vulkan conv1d/convT1d** from WuBuRVC (vocoder + VAEs).
4. **P1 — flow-matching transformer block** (Music3's 2.4B denoiser): GEMM +
   attention + layer norm, the diffusion loop.
5. **P1 — MM-RoPE + H3 act + patch embed** (already ported, 29/29 tests).
6. **P1 — Flow-VAE decoder** (vocoder, the RVQ codebook + depth decoding).

## Done in WuBuMM src/ (2026-08-14, 29/29 tests, zero warnings)
- `wubumm_nf4` — NF4 dequant (16 inverse-CDF levels, 2 codes/byte)
- `wubumm_h3norm` — H3 hyperbolic act `SiLU(gate)·tanh(up)` (F32+NF4). **Fixed
  tanf→tanhf bug from wubuwizard.**
- `wubumm_mmrope` — 3D MM-RoPE (temporal + H + W)
- `wubumm_patchembed` — ViT patch embedding (full + grid)
- `wubumm_matmul` — AVX2 F32 gemv + NF4 gemv + fused bias
- `wubumm_rmsnorm` — AVX2 RMSNorm single + batch

## Cross-repo debt (learnings to feed back to wubuwizard / WuBuRVC)
- wubuwizard `wubu_h3_norm.c` uses `tanf()` not `tanhf()` — real numeric bug,
  fixed in WuBuMM port, flagged for main dev.
- WuBuRVC's Vulkan weight re-upload per chunk is THE tax — the device-local
  staging fix (item 7) should land in wuburvc.
