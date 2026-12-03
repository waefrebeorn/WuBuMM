#ifndef CUDA_H3_ATTN_H
#define CUDA_H3_ATTN_H
#ifdef __cplusplus
extern "C" {
#endif
/* Q/K/V/O are host F32 arrays in native [token][head][dim] layout.
 * Returns 0 on success, negative on error. */
int cuda_h3_attn_f32(const float *Q, const float *K, const float *V,
                     float *O, int tokens, int heads, int dim);
/* Import a Vulkan-exported Win32 NT handle; devptr maps the same VRAM. */
int cuda_h3_import_win32(void *handle, size_t bytes, void **devptr);
/* Fused QK norm + RoPE on device; norm_q/norm_k are [D], cs is [N][96]. */
int cuda_h3_qknorm_rope_fast(void *Q, void *K, const float *norm_q,
                                        const float *norm_k, const float *cs,
                                        int tokens, int heads, int dim, int rot_dim);
int cuda_h3_qknorm_rope(void *Q, void *K, const float *norm_q,
                        const float *norm_k, const float *cs,
                        int tokens, int heads, int dim, int rot_dim);
/* Zero-copy device path: Q/K/V/O are F32 device pointers in native [t,h,d] layout. */
int cuda_h3_attn_device(const void *Q, const void *K, const void *V,
                        void *O, int tokens, int heads, int dim);
/* Bit-exact-style path mirroring the Vulkan shader reduction order. */
int cuda_h3_attn_device_exact(const void *Q, const void *K, const void *V,
                              void *O, int tokens, int heads, int dim, int stride);
/* FP32 SIMT path for full-precision 1:1 parity (no tensor cores). */
int cuda_h3_attn_device_f32(const void *Q, const void *K, const void *V,
                            void *O, int tokens, int heads, int dim);
/* Tiled flash-style attention: K/V staged in shared memory per 32-key tile,
 * one warp per query row, float4 loads. cos 1.0000000 vs dense fp32 at
 * T=944/H=56/D=128 and ~190x faster than the per-(token,head) shader path. */
int cuda_h3_attn_device_tiled(const void *Q, const void *K, const void *V,
                              void *O, int tokens, int heads, int dim);

/* Tensor-core flash attention (wmma m16n16k16, online softmax in fragments). Same
 * signature and same f32 device layout as the tiled path above. Measured at the a15
 * engine's real geometry (T=13190, H=56, D=128): 1,344 ms vs 33,017 ms for the SIMT
 * tiled kernel, 24.6x faster, cos 0.99999997 against it. */
int cuda_h3_attn_device_flash(const void *Q, const void *K, const void *V,
                              void *O, int tokens, int heads, int dim);
#ifdef __cplusplus
}
#endif
#endif
