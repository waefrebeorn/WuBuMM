# Custom CUDA/Vulkan kernel speedups — research 2026-08-19

> Mandate: "look for speed ups; we are designing custom code that runs on Vulkan and CUDA."
> Live web research. Every claim referenced.

## 1. FlashAttention — the fused-attention kernel to port
- **FlashAttention-4** (2026): 1.1-1.3x over cuDNN 9.13, 2.1-2.7x over Triton across seq lengths.
  Key: **kernel pipelining co-design for asymmetric hardware scaling** — directly applicable to
  splitting work across CUDA (NVIDIA) + Vulkan (AMD/Intel/Qualcomm) paths.
  [ref: https://arxiv.org/html/2603.05451v1, https://www.together.ai/blog/flashattention-4]
- **FlashAttention-2 in CuTe, from scratch** — the port template: GMEM/SMEM async copies, tiled
  MMAs, swizzling, online softmax, epilogue store. AMD ROCm has a Composable Kernel backend
  (head_dim up to 256, fwd+bwd). [ref: https://blog.echen.io/p/flashattention-2-in-cute-from-scratch/]
- NVIDIA tuning guide: causal + GQA attention skips masked tiles = 2x algorithmic speedup.
  [ref: https://developer.nvidia.com/blog/tuning-flash-attention-for-peak-performance-in-nvidia-cuda-tile/]

## 2. Portability: CUDA <-> HIP <-> Vulkan
- **HIP**: `cuda*` -> `hip*` is near-mechanical; `HIP_PLATFORM=nvidia` -> nvcc, `=amd` -> hipcc.
  One codebase targets both. [ref: https://gpuopen.com/learn/amd-lab-notes/amd-lab-notes-hipify-readme/]
- **Vulkan compute**: SSBO = global memory (CUDA global equiv), `push_constant` = params. Most
  portable (NVIDIA/AMD/Intel/Qualcomm/Mali). WGSL/GLSL shaders. [ref:
  https://orchestrator.dev/blog/2026-05-24-gpu-compute-platforms-comparison/,
  https://vulkan-tutorial.com/Compute_Shader]
- **wgpu-llm**: from-scratch LLM inference via **wgpu + WGSL compute shaders** for the full
  transformer forward — the Vulkan-compatible shader path we can adapt. [ref:
  https://github.com/Beledarian/wgpu-llm]
- Custom Vulkan LLM kernels: tiled matmul + fused softmax-attention + mmap weight loading bypass
  overhead. [ref: https://mvpfactory.io/blog/custom-vulkan-compute-kernels-for-on-device-llm-inference-on-android-bypassing/]
- Vulkan ML inference tutorial (Path 2: custom compute shaders). [ref:
  https://docs.vulkan.org/tutorial/latest/ML_Inference/introduction.html]

## 3. Quantized inference kernels (our Q4_K_M weights)
- **MARLIN**: FP16 x INT4 GEMM kernel, near-ideal ~4x speedup up to batch 16-32. The reference
  for our fused dequant-GEMM. [ref: https://github.com/IST-DASLab/marlin, arxiv 2408.11743]
- **APEX4 (W4A4)**: INT4 TC = 4x peak but group-dequant on CUDA cores is the bottleneck; fused
  dequant into MMA hides it. W4A8/W4A16 often beat pure W4A4. [ref: https://arxiv.org/html/2606.08761v1]
- INT4 without optimized kernels can be SLOWER than INT8 — the kernel is the whole game.
  [ref: https://apxml.com/courses/quantized-llm-deployment/.../hardware-constraints-kernel-availability]

## 4. DiT / video streaming distillation (H3 speedup, sibling of RAVEN)
- **StreamDiT** (arxiv 2507.03745): adaLN DiT + window attention + multistep distillation ->
  **16 FPS real-time streaming, 8 sampling steps, no CFG**. Directly the H3 video speed path.
  [ref: https://arxiv.org/html/2507.03745v4]
- **DCM (Dual-Expert Consistency Model)**: few-step causal video via asymmetric distillation
  (9.4 FPS streaming on one GPU). [ref: https://vchitect.github.io/DCM/]
- **Awesome Consistency Models**: step distillation 50->1-4 steps (15-50x), consistency
  distillation (RAVEN uses this). [ref: https://github.com/G-U-N/Awesome-Consistency-Models]

## 5. Synthesis for WuBuMM custom kernels
- Write **FA-style fused attention** in CUDA (CuTe) AND a Vulkan/WGSL port (via HIP-or-wgpu),
  gated by cosine vs the reference attention output.
- Write a **MARLIN-style fused dequant GEMM** for our Q4_K_M (replaces the dequant-then-gemv
  path that's likely our current bottleneck).
- Adopt **StreamDiT/RAVEN distillation** to cut H3 sampling steps (few-step, no CFG).
- All components are Legos: cosine-gate each swap.
