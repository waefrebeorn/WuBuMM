# LEDGER — provenance for every quoted number

Monotonic id space. Never reset, never renumber. One id = one measurement as taken.
If a number is re-measured under different conditions, add a **new** id.

Convention: `id | value | command/flags | machine | commit | date`

Machine for all rows unless noted: Ryzen 5 3600, 64 GB DDR4, RTX 2080 SUPER 8 GB
(TU104, sm_75) at **PCIe Gen3 x16**, ckpt `C:/AI_NVMe/models/h3/minimax_h3_pi2step_f16.safetensors`.

---

**L01** | `pci.bus_id=08:00.0, gen 3, width 16/16, replays 0` | `nvidia-smi --query-gpu=…` + 34 samples under load | 2026-11-26 | `3cf7b9b` (pre-fix) |
GPU is in the CPU slot (ACPI `GPP8`/`03.1`), not the chipset slot. Bus is 08, NOT the predicted 01 — do not use a bus number as the acceptance test.

**L02** | `3.19 -> 13.155 GB/s` H2D pinned 1 GiB; 13.198 D2H | `./pcie_bw.exe` (same binary before and after the move) | 2026-11-26 | `44f0c17` |
The clean link A/B: same exe, 4.12x. D2H pre-move was not separately measured.

**L03** | FP16 tensor `34-41 TFLOPS` (f32 accum), `74-77` (f16 accum), **BF16 `6.8-7.1`** | `nvcc -arch=sm_75 bench_gemm_tc.cu -lcublas`; shapes 944x28672x5376, 944x5376x14336, 944x21504x5376, 944x5376x7168 | 2026-11-26 | `44f0c17` |
Turing has FP16 tensor cores and no BF16 tensor path. Vulkan FP32 engine GEMM is ~3.6 TFLOPS, so the tensor-core lever is ~10x. First run reported 5,331 TFLOPS — invalid: `CUBLAS_COMPUTE_16F` reads alpha/beta as half pointers, float 1.0f read as 0.0, BLAS short-circuited. Re-measured with `__half` alpha/beta.

**L04** | `exact == n, max_abs == 0.0, cos == 1.000000000` on qkv Q/K/V, out, fc1, fc2 | `H3_WIDEN_PARITY=1 ./build/h3vk2_pi_tiled.exe <ckpt> 1 out.bin` | 2026-11-26 | `44f0c17` |
GPU F16->F32 widen is exact vs `wubbum_st_get_f32`. Before the fix the same probe gave cos 7.1e-5 / 2.9e-4 / -2.6e-4 and exactly 0.0 for fc1/fc2 (untouched VRAM).

**L05** | `12.60 GB/s` on the real upload path (38.54 GB / 3.06 s); per batch median `61.2 ms` | `H3_UPLOAD_SPLIT=1`, 2-step run, 100 batches | 2026-11-26 | `44f0c17` |
Per-batch range 9.79-12.82 GB/s, none below 8. Pre-move same path: 3.197 GB/s (77.07 GB / 24.11 s).

**L06** | staging `12.7 s/step` (3.03 GB/s) vs raw file read `5.97 GB/s` | `H3_UPLOAD_SPLIT=1`; `time cat <ckpt> > /dev/null` twice (6.4 s each) | 2026-11-26 | `44f0c17` |
Cold first run after reboot: 33.0 s cold -> 12.7 s warm. Staging is disk-read bound, not code bound.

**L07** | `1 step = 77.3 s` (cpu memcpy 12.69 s + submit 3.06 s, rest compute) | `time ./build/h3vk2_pi_tiled.exe <ckpt> 1 out.bin` | 2026-11-26 | `44f0c17` |
Correct latent. Pre-move, F32 path, older binary: 100.2 s (not a clean A/B — different exe).

**L08** | `2 steps: F16 126.0 s vs F32 172.7 s`, latent identical `4d106bd70db5c2bd…` | same exe, `H3_NO_GPU_WIDEN=1` for the F32 arm | 2026-11-26 | `8ecd2a0` |
Byte-identical at 2 steps; the F16 widen path is 46.7 s faster because it skips host dequant/unrotate.

**L09** | `1-step latent = eebe29c574f980750456e3a07ecf486de1a3e39dd0e40a45b593ce21cf66f4a5` | `sha256sum build/h3_dit_output_vae_format.bin` | 2026-11-26 | `44f0c17` |
The golden reference for every future 1-step gate.

---

**L10** | FP16 tensor-core GEMM vs FP32, **real H3 qkv data** (784x21504x5376): `cos 0.999999987`, rms|diff| `1.29e-3`, max|diff| `1.37e-2`; **5.02 ms vs 41.20 ms = 8.2x** (36.10 vs 4.40 TFLOPS) | `tools/gemm_parity.cu` — A = real RMSNorm dump, B = real `blocks.0.attn.qkv_proj.weight` (F16) | 2026-11-26 | `18ee29b` |
Gate PASS at cos >= 0.999. Activation cast to FP16 alone costs rms err 1.96e-4 / max 4.46e-3; max|RE| is meaningless here (2.8e3) because it is relative to near-zero outputs — judge on cos and rms|diff|.

**L11** | cuBLAS row-major `A@B^T` convention = `OP_T, OP_N`, m=N, n=M, k=K, lda=ldb=K, ldc=N | `tools/test_gemm_layout.cu` (hand-checkable 2x3x4: expects [[1,2,10],[5,6,26]]) | 2026-11-26 | `18ee29b` |
Three other flag/ld combinations compiled and returned SUCCESS while producing garbage (T,T gave [[1,5,6],[2,6,8]]; N,T gave [[8,7,15],[10,8,18]]). A cos comparison between two arms CANNOT catch this because both arms share the layout — only an independent CPU double-dot can. Any GEMM added to this engine gets the unit test first.

**L12** | FP16 tensor throughput on H3 shapes, correct layout: `34-41 TFLOPS` (f32 accum) | `tools/bench_gemm_tc.cu` | 2026-11-26 | `18ee29b` |
Supersedes L03's numbers only in that L03 was measured through a transposed layout (sizes identical, so the TFLOPS stand); BF16 6.8-7.1 TFLOPS unchanged.

**L13** | CUDA kernels in a full 1-step run: `h3_qknorm_rope` 848.7 ms (50 calls, avg 16.97 ms) + `h3_attn_tiled_kernel` 718.4 ms (50, avg 14.37 ms) = **1.567 s total, ~2% of the 77.3 s run** | `nsys profile --trace=cuda,vulkan,nvtx` (Nsight Systems 2023.4.4), then `nsys stats --report cuda_gpu_kern_sum` | 2026-11-26 | `65b0a71` |
Two consequences: (1) the CUDA side is NOT the bottleneck, so any CUDA optimisation is noise; (2) the logged `CUDA_INTEROP: attn call ~30 ms` includes ~15.6 ms of host/interop overhead per call on top of the 14.4 ms kernel (~780 ms/step of pure overhead).

**L14** | **Vulkan API tracing is NOT available on Windows** in Nsight Systems 2023.4.4 — `vulkan_api_sum` reports "does not contain Vulkan API trace data" even with `--trace=vulkan` | same profile | 2026-11-26 | `65b0a71` |
So the Vulkan compute side (the GEMMs) is invisible to nsys here. To attribute it: NVTX ranges (nsys does honour NVTX) plus synced host timers around each Vulkan stage, or Nsight Compute per-dispatch. This is why the ~28 s remainder must be attacked with host-side synced timing first.

**L15** | Vulkan staging memory type, measured: `type 3 flags=0x6` (HOST_VISIBLE|HOST_COHERENT, not cached) = **3.03 GB/s**; `type 4 flags=0xe` (+HOST_CACHED) = **2.69 GB/s (worse)**. Latent hash unchanged (`eebe29c5…`) both ways | `VK-UPLOAD-STG` diagnostic in `upload_stg_alloc` + `H3_UPLOAD_SPLIT=1`, full 1-step runs | 2026-11-26 | pending commit |
Null result, recorded so it is never re-tried: for a pure streaming memcpy, write-combined beats host-cached (no read-for-ownership traffic). Staging is bound by the **source** read (5.97 GB/s raw), not the destination type. The genuinely dangerous variant is a `HOST_VISIBLE|DEVICE_LOCAL` (BAR) mapping as CPU staging — wubuwizard measured that at 125 s/GiB, 193x. The selector now excludes DEVICE_LOCAL and still does not demand HOST_CACHED.

**L16** | block 1 compute: 23,662.81 ms WITH debug vs 295.69 ms with H3_NO_DEBUG=1 (80x). Blocks 2,3 clean: 272.30, 273.45 ms | `H3_TIMING=1 H3_STAGE_TIMING=1 H3_SYNC_STAGES=1 ./build/h3vk2_pi_tiled.exe <ckpt> 2 out.bin   vs   adding H3_NO_DEBUG=1` | Ryzen 5 3600 / 64 GB / RTX 2080 SUPER Gen3 x16 | uncommitted | 2026-11-26 |
The long-standing '43.8 s per-step first block' is a DEBUG ARTIFACT. do_debug = (bl_logical == start_bl && !H3_NO_DEBUG) runs full buffer downloads + .bin writes inside block 1 of every step. Big GEMMs (qkv 23 ms, gateup 94 ms) were normal even with debug; elementwise stages were 1000-6000x slower (mod 2122 ms, swiglu 3228 ms, resid 1774 ms), which is the signature of readback, not compute. Debug only reads, so latent hashes are unaffected.

**L17** | 2-step wall 80.6 s (was 126.0 s with debug on), latent still 4d106bd70db5... ; upload cpu 17.12 s + link 6.37 s over 2 steps | `H3_NO_DEBUG=1 H3_UPLOAD_SPLIT=1 time ./build/h3vk2_pi_tiled.exe <ckpt> 2 build/h3_clean2.bin` | Ryzen 5 3600 / 64 GB / RTX 2080 SUPER Gen3 x16 | uncommitted | 2026-11-26 |
NEW PERFORMANCE BASELINE. Supersedes L07/L08 for speed (their latents are still valid). Steady step ~23 s, of which compute ~13.7 s (50 x 273 ms) and upload 6.6-11.7 s. The ~34 s process/init is one-time and is what residency removes.

**L18** | H3_BATCH_DISPATCH=1: 2-step wall 79.34 s vs 80.60 s clean (1.6% faster), latent identical 4d106bd7 | `H3_NO_DEBUG=1 H3_BATCH_DISPATCH=1 time ./build/h3vk2_pi_tiled.exe <ckpt> 2 build/h3_batch2.bin` | Ryzen 5 3600 / 64 GB / RTX 2080 SUPER Gen3 x16 | uncommitted | 2026-11-26 |
Single A/B, so 1.6% is within noise - needs 3 runs to claim. Explains itself: the batched path only merges the 3 QKV GEMMs into one submit, which is ~18 ms of a 273 ms block. Per-block budget from the synced attribution: ffn 117.6 ms (43%), attn 68.3 (25%), adaln 37.5 (14%), qkv 18.3 (7%), outproj 18.2 (7%), norm 7.5. Measured GEMM rates: qkv 11.9 TFLOPS, but fc1/fc2/outproj only ~4.0 TFLOPS - those are the tensor-core targets (36 TFLOPS available).

**L19** | Per-block sync structure: 3 serialized round-trips (vkQueueWaitIdle @2092 -> cuda_h3_qknorm_rope -> cuda_h3_attn_device_tiled which cudaDeviceSynchronize()s internally @cuda_h3_attn_tiled.cu:166 -> vkQueueWaitIdle @2124). GPU util median 47%, max 65%, never >90%; VRAM peak 4489/8192 MiB (3703 MiB headroom) | `H3_NO_DEBUG=1 H3_TIMING=1 run + nvidia-smi polling at 0.5 s (build/vram_trace.csv)` | Ryzen 5 3600 / 64 GB / RTX 2080 SUPER Gen3 x16 | uncommitted | 2026-11-26 |
Not compute-bound. 500 dispatches/step each fenced-waited, plus 3 full drains per block. 3703 MiB VRAM headroom means a resident VAE + donor encoder + exported GEMM buffers all fit - no need to trade.

**L20** | VK_KHR_cooperative_matrix: 11 configs on RTX 2080 SUPER. Key rows: 16x16x16 f16/f16/f32/f32 (subgroup), 16x8x16 and 16x8x8 f16/f16/f32/f32, s8/u8 integer variants, and 16x16x16 bf16/bf16/f32/f32 (component type 1000141000) | `./build/probe_coopmat.exe (tools/probe_coopmat.c, built with tools/build_probe_coopmat.bat)` | Ryzen 5 3600 / 64 GB / RTX 2080 SUPER Gen3 x16 | uncommitted | 2026-11-26 |
Vulcan can reach the tensor cores directly - the GEMM does NOT need cuBLAS or CUDA buffer export. f16/f16/f32 at 16x16x16 is the target config for H3 (weights are already F16). The BF16 config is surprising on Turing, which has no BF16 tensor cores: cuBLAS BF16 measured 6.9 TFLOPS (L03), so the Vulkan path is either driver-emulated or genuinely faster - MEASURE before assuming. Do not treat a reported config as a speed claim.

**L21** | GL_KHR_cooperative_matrix compiles on this toolchain and emits real MMA: glslangValidator 16.4 -> SPIR-V with Capability CooperativeMatrixKHR, TypeCooperativeMatrixKHR (float16 A/B, float accumulator), OpCooperativeMatrixLoadKHR, OpCooperativeMatrixMulAddKHR (2200 bytes from shaders/mintest_coopmat.comp) | `glslangValidator -V --target-env vulkan1.3 -o build/mintest_coopmat.spv shaders/mintest_coopmat.comp ; glslangValidator -H ... | grep CooperativeMatrix` | Ryzen 5 3600 / 64 GB / RTX 2080 SUPER Gen3 x16 | uncommitted | 2026-11-26 |
Toolchain de-risked for the S3 GEMM. Caveat recorded: glslang 16.4 has NO coopMatFill - initialise the accumulator with coopMatLoad from a zeroed buffer instead. Do not 'fix' that by dropping the load; coopMatMulAdd requires C pre-initialised.

**L22** | Vulkan coopmat f16 GEMM: pipeline creates and dispatches (rc=0), push constants arrive (M/N/K verified via sentinel), SSBO reads verified in-shader (gpu[4]=-0.553711 == a16[0], gpu[5]=0.095215 == w16[0]), SPIR-V correct (TypeCooperativeMatrixKHR float acc 16x16 use=25, f16 A/B use=19/12, 1 MulAdd + 1 Store) - but the result is ALL ZEROS | `./build/test_coopmat_gemm.exe 16 16 16 (tools/test_coopmat_gemm.c + shaders/gemm_coopmat_f16.comp)` | Ryzen 5 3600 / 64 GB / RTX 2080 SUPER Gen3 x16 | uncommitted | 2026-11-26 |
Bisected the failure to the cooperative-matrix ops specifically, not plumbing: attribute of KHR coopmat MulAdd/Store on this Turing driver returns zero. Buffers, bindings, push constants and plain SSBO access all verified working in the same shader. NEXT TEST: the same GEMM via GL_NV_cooperative_matrix (coopmatNV), since VK_NV_cooperative_matrix is also exposed and is NVIDIA's native path - the KHR implementation on Turing may be the emulated/broken one. Do not delete this test; it is the gate.

**L23** | Vulkan tensor-core GEMM WORKS: KHR and NV both give cos=0.999999947 vs CPU double reference (64x64x64), identical outputs element-for-element, accumulate verified with a 7.0 sentinel. BUT the naive kernel is 1.96 TFLOPS on fc1 (944x28672x5376) - slower than the ~4 TFLOPS FP32 path | `./build/test_coopmat_gemm.exe 64 64 64 and 944 28672 5376 5` | Ryzen 5 3600 / 64 GB / RTX 2080 SUPER Gen3 x16 | uncommitted | 2026-11-26 |
ROOT CAUSE of the zero output: coopMatMulAdd RETURNS the result and does not accumulate in place. The shader called it as a statement, discarding the result. Fix is one assignment: C = coopMatMulAdd(A, B, C). Research found the required feature set too (shaderFloat16 + storageBuffer16BitAccess + uniformAndStorageBuffer16BitAccess) - enabling them alone did NOT fix the zeros, but they are required for legality and are now enabled. The sentinel test (seed C with 7.0, skip zeroing) is what proved the accumulator was untouched rather than the load/store being broken - keep it. NEXT: shared-memory tiling + multiple accumulators + K-chunking to beat 4 TFLOPS; correctness gate already green.

**L24** | Coopmat GEMM tile-size ladder on fc1 (960x28672x5376, 5 iters): v1 16x16/1warp/global 1.57-1.96 TFLOPS; v2 16x64/1warp/global 1.53; v3 32x32/1warp/shared-mem 1.21; v4 64x64/4warps/shared-mem 3.21 TFLOPS (2.0x v1). All four are element-for-element identical and cos 0.999999947. v4 still below the ~4.0 TFLOPS FP32 in-engine path, so NOT wired in yet | `./build/test_coopmat_gemm.exe 960 28672 5376 5` | Ryzen 5 3600 / 64 GB / RTX 2080 SUPER Gen3 x16 | uncommitted | 2026-11-26 |
Bigger tiles win: 64x64 with 4 warps doubles throughput over 1-warp 16x64. But 3.21 TFLOPS is only ~100 GB/s effective against 496 GB/s peak, so the kernel is NOT bandwidth-bound yet - it is INSTRUCTION-bound in the staging loop: each thread does 16 separate 16-bit global loads + 16 shared stores per buffer per K-chunk. NEXT LEVER (concrete): vectorise staging to 8 halves per load (uvec4) by binding the same buffer a second time as a uint array, and widen the tile to 64x128 (8 accumulators/warp) for ~43 FLOP/byte. Predicted >6 TFLOPS; verify before wiring.

**L25** | VECTORISED STAGING WINS: v5 (4 warps, 64x64 tile, uvec4 staging via unpackHalf2x16) = 7.72 TFLOPS on fc1 (960x28672x5376), vs v4 3.19, v1 1.53-1.96, FP32 in-engine path ~4.05. That is 2x the FP32 path - f16 tensor cores are now worth wiring into H3 | `./build/test_coopmat_gemm.exe 960 28672 5376 5` | Ryzen 5 3600 / 64 GB / RTX 2080 SUPER Gen3 x16 | uncommitted | 2026-11-26 |
The 3.21 TFLOPS of v4 was ~100 GB/s effective vs 496 peak, so it was INSTRUCTION-bound in the staging loop, not bandwidth-bound, exactly as diagnosed. Replacing 16 scalar 16-bit loads per thread with 2 uvec4 loads (8 halves each) + unpackHalf2x16 took it to 7.72. glslang 16.4 has no float16BitsToFloat16 - use unpackHalf2x16 (f16->f32->f16 is lossless). The uvec4 view needs the SAME VkBuffer bound a second time (bindings 3,4) declared as uvec4[]; a uint[] cannot assign to uvec4. All five kernels remain element-identical (cos 0.999999946). NEXT: wire into H3 fc1/fc2/outproj (M=944 must pad to 960, M%64) but NOT qkv, which already runs 11.9 TFLOPS and would regress. Then double-buffer the K loop.

**L26** | REGRESSION CHECK PASSED: enabling VK_KHR_cooperative_matrix + VK_NV_cooperative_matrix + shaderFloat16 + 16-bit storage features at device creation, and registering 5 tensor-core shaders, leaves the H3 engine byte-identical - latent 4d106bd70db5c2bd56fe6468eb9fb56f09822d4733c37590b2a2252564d553a2 reproduced twice, wall 1m20.4s, cpu memcpy 16.93s, link 6.39s | `H3_NO_DEBUG=1 H3_UPLOAD_SPLIT=1 ./build/h3vk2_pi_tiled.exe <ckpt> 2 build/h3_verify2.bin` | Ryzen 5 3600 / 64 GB / RTX 2080 SUPER Gen3 x16 | uncommitted | 2026-11-26 |
A first run after the build measured 1m36.8s with cpu memcpy 33.3s, which looked like a 20% regression. It was cold page cache on the checkpoint: the immediate re-run returned to 16.93s memcpy / 1m20.4s. Always measure twice before blaming a code change - and note that cpu memcpy dominates upload (17s vs 6.4s link), so upload-side work should target the source read, not the GPU.

**L27** | H3 f16 tensor-core FFN wired in (H3_VK_F16=1, default off): 2-step wall 76.7s vs 80.4s baseline = -3.7s (4.6%), latent cos 0.999893 vs baseline (1-step cos 0.999932, rel_rms 1.16e-2; 2-step 1.46e-2). Passes the cos>=0.999 gate. Upload time UNCHANGED (17034.8ms vs 16929.6ms) | `H3_VK_F16=1 H3_NO_DEBUG=1 ./build/h3vk2_pi_tiled.exe <ckpt> 2 build/h3_f16.bin` | Ryzen 5 3600 / 64 GB / RTX 2080 SUPER Gen3 x16 | uncommitted | 2026-11-27 |
RETRACTION: I first reported cpu memcpy dropping 16.9s -> 1.17s. That 1169ms was a MID-RUN CUMULATIVE sample from head -4, not the total; the real final cumulative is 17034.8ms vs 16929.6ms baseline. Upload does not change because the same f16 bytes cross the link either way - only the destination buffer and the skipped f32 widen differ. Error analysis: the isolated kernel measures cos 0.9999999 (rel ~1e-3); the engine gets 1.16e-2 after ONE step, which is sqrt(~150 GEMMs)*1e-3 - the expected accumulation of f16 rounding across 50 blocks x 3 GEMMs in a residual stream, not a bug. 1 step -> 2 steps only goes 1.16e-2 -> 1.46e-2, consistent with sqrt growth. Cost of the win: pad_rows 896 vs 784 tokens means ~14% wasted GEMM work, and each v5 call zeroes its f32 C (51 MB) because glslang has no coopMatFill. Gain is real but modest; the video has NOT been checked visually.

**L28** | PERCEPTUAL GATE PASSED for H3_VK_F16: VAE-decoded both latents through the same decoder and unpatchify path. Decoder-space cos 0.998882, PSNR 39.44 dB, mean|diff| 3.4e-2. Per-frame PSNR over all 28 frames: min 35.66 dB (frame 25), median 36.44, max 37.76. Frame 0 and the worst frame 25 inspected visually: indistinguishable, no banding, striations, blur or structural change | `python tools/compare_vae_out.py build/vae_base.bin build/vae_f16.bin build/ab_f16` | Ryzen 5 3600 / 64 GB / RTX 2080 SUPER Gen3 x16 | uncommitted | 2026-11-27 |
Tool: tools/compare_vae_out.py applies the SAME decoder + unpatchify to both latents, so the delta is attributable to the latent only. CAVEAT: my unpatchify clips raw decoder values to 0..1 without denormalisation, so the PNGs look solarised/high-contrast - valid for A/B comparison, NOT a faithfulness check of how the final video looks. A proper visual sign-off still needs the denormalised path (tools/unpatchify_3d_blend.py or the ComfyUI decoder). 39 dB with an identical worst frame is strong evidence the f16 FFN does not alter content; it is one prompt, so the flag stays opt-in.

**L29** | CORRECTION to L27: padding waste is 4.0%, not ~14%. total_tokens is 860 (784 patches + 76 text tokens), padded to 896 for M%64. I had quoted 14% by assuming the 784 patch rows were the whole sequence and ignoring the 76 text rows | `grep 'total_tokens will be' build/f16run.log` | Ryzen 5 3600 / 64 GB / RTX 2080 SUPER Gen3 x16 | uncommitted | 2026-11-27 |
Consequence: the padding overhead was never the reason the end-to-end win was 4.6% rather than larger. Both figures were guesses until measured; quote the engine's own printed total_tokens before reasoning about tile waste.

**L30** | v6 accumulator constructor works: poisoning C with 7.0 then dispatching without any clear returns the reference (cos 0.999999946), proving the in-register zero init. v6 output is BIT-IDENTICAL to v5 in-engine (max|diff|=0.0, same hash twice). Engine with H3_VK_F16 now 76.0s vs 80.2s baseline = -5.5%. Standalone: v5 7.74 / v6 7.84 TFLOPS | `H3_VK_F16=1 H3_NO_DEBUG=1 ./build/h3vk2_pi_tiled.exe <ckpt> 2 build/h3_v6w.bin` | Ryzen 5 3600 / 64 GB / RTX 2080 SUPER Gen3 x16 | uncommitted | 2026-11-27 |
glslang 16.4 DOES support the cooperative-matrix constructor coopmat<...>(0.0) - the earlier 'no coopMatFill' note was too broad and only applies to the fill FUNCTION. So the caller-side buf_zero is unnecessary: 3 fewer dispatches + fences per block and 153 MB less memset. The v5 timing loop had been passing zero_c=0, so 'v5 7.74 TFLOPS' never measured the zeroing at all - v6's real engine benefit is the removed dispatch+sync, not the kernel. Also: a rebuild evicts the checkpoint from page cache, so the first post-build run reads ~96s and looks like a 26% regression; always re-run warm before believing a timing.
