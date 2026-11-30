# Making the C11 VAE decoder fast: the exact swap, with measured numbers

## Where the time goes (measured on the 7x16x16 tile, 1.412 s/block)
    linears  qkv(3*2048x2048) + out(2048x2048) + fc1(2048->8192) + fc2(8192->2048)
             = 1797 * 5.03e7 MAC   = 9.04e10 MAC  = 181 GFLOP
    attention QK^T + AV = 2 * 1797^2 * 2048       = 1.32e10 MAC  =  26 GFLOP
    total 207 GFLOP in 1.365 s of compute        = ~152 GFLOPS

So 87% of the work is the four GEMMs and they run at ~152 GFLOPS -- fp32 shared-memory tiling. The 2080
SUPER's fp16 tensor peak is ~26 TFLOPS. This is a kernel-selection problem, not an algorithm problem.

## What already exists in the engine (do not write a new kernel)
    src/wubumm_vk2.c:1833
        int wubumm_vk_gemm_coopmat_v6(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *c_f32,
                                      wubumm_vk_buf_t *a_f16, wubumm_vk_buf_t *w_f16,
                                      uint32_t M, uint32_t N, uint32_t K);
    shaders/gemm_coopmat_v9.comp  (8 warps, 128x64 tile, accumulators in registers)
    shaders/f32_to_f16.comp       (activation conversion)
Its own comment records: v6 sits at 17% of tensor peak AND 44% of DRAM peak simultaneously, so the limiter
is work-in-flight -- doubling the tile in M halves weight re-reads and doubling the warps doubles the
in-flight work. That is the same "279 GFLOPS is starvation, not synchronisation" conclusion reached for
the H3 transformer.

## The swap, in order
1. Keep the four projection weights as f16 on the device. They are ALREADY f16 in
   minimax_h3_video_vae_fp16.safetensors; h3_vae_gpu_v3.c currently LOAD_W's them into f32 arrays and
   uploads f32, which doubles both VRAM and per-block weight traffic (measured 45 ms/block of upload).
2. Convert the activation tile once per GEMM with f32_to_f16.comp (1797x2048 f16 = 7.4 MB) and call
   wubumm_vk_gemm_coopmat_v6 for qkv, out, fc1, fc2. Output stays f32 so the existing residual/norm
   shaders are untouched.
3. Leave attention alone for now: it is 13% of the work. Tile it later with online softmax.
4. Gate: cos >= 0.999 vs the current f32 path on the same tile (not merely "faster"), and record s/block.

## Expected result, stated so it can be checked
f16 tensor cores at even 10% of peak (2.6 TFLOPS) turn 207 GFLOP/block into ~80 ms: 36 blocks in ~3 s per
tile instead of 51 s. Even at 17% of peak as measured for v6 (4.4 TFLOPS) it is ~47 ms/block.

## Do NOT do first (ranked below the swap, per arXiv 2409.02227)
Multi-queue GEMM overlap (~10% geomean for two concurrent GEMMs) and CPU-side threading (0.3% of a block)
are both smaller than the 10x+ available from simply selecting the coopmat kernel.
