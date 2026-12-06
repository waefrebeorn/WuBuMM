/* cuda_h3_stubs.c -- the CUDA entry points, as constants, for the Vulkan-only build.
 *
 * The header cuda_h3_attn.h is the API contract; this file satisfies it without CUDA,
 * without nvcc, and without cudart/cublas. Every function returns a hard failure so that a
 * call reaching one is LOUD ("attention failed rc=-1"), never a silent success.
 *
 * These are unreachable by construction: h3vk2_safetensors_v2.c forces interop off,
 * attn=cm2 and qknorm=Vulkan under -DH3_VULKAN_ONLY, and the CUDA branches are the
 * non-taken arms of the backend ternaries. A stub firing means a switch leaked.
 *
 * Do not "improve" these into no-ops that return 0. Returning success without doing the
 * work is precisely the silent-wrong failure mode this engine has been burned by: the block
 * completes, the numbers look plausible, and the attention is simply not there.
 */

#include <stddef.h>
#include "cuda_h3_attn.h"

#define H3_CUDA_GONE (-1)

int cuda_h3_attn_f32(const float *Q, const float *K, const float *V,
                     float *O, int tokens, int heads, int dim)
{
    (void)Q; (void)K; (void)V; (void)O; (void)tokens; (void)heads; (void)dim;
    return H3_CUDA_GONE;
}

int cuda_h3_import_win32(void *handle, size_t bytes, void **devptr)
{
    (void)handle; (void)bytes; (void)devptr;
    return H3_CUDA_GONE;
}

int cuda_h3_qknorm_rope(void *Q, void *K, const float *norm_q,
                        const float *norm_k, const float *cs,
                        int tokens, int heads, int dim, int rot_dim)
{
    (void)Q; (void)K; (void)norm_q; (void)norm_k; (void)cs;
    (void)tokens; (void)heads; (void)dim; (void)rot_dim;
    return H3_CUDA_GONE;
}

int cuda_h3_qknorm_rope_fast(void *Q, void *K, const float *norm_q,
                             const float *norm_k, const float *cs,
                             int tokens, int heads, int dim, int rot_dim)
{
    (void)Q; (void)K; (void)norm_q; (void)norm_k; (void)cs;
    (void)tokens; (void)heads; (void)dim; (void)rot_dim;
    return H3_CUDA_GONE;
}

int cuda_h3_attn_device(const void *Q, const void *K, const void *V,
                        void *O, int tokens, int heads, int dim)
{
    (void)Q; (void)K; (void)V; (void)O; (void)tokens; (void)heads; (void)dim;
    return H3_CUDA_GONE;
}

int cuda_h3_attn_device_exact(const void *Q, const void *K, const void *V,
                              void *O, int tokens, int heads, int dim, int stride)
{
    (void)Q; (void)K; (void)V; (void)O; (void)tokens; (void)heads; (void)dim; (void)stride;
    return H3_CUDA_GONE;
}

int cuda_h3_attn_device_f32(const void *Q, const void *K, const void *V,
                            void *O, int tokens, int heads, int dim)
{
    (void)Q; (void)K; (void)V; (void)O; (void)tokens; (void)heads; (void)dim;
    return H3_CUDA_GONE;
}

int cuda_h3_attn_device_tiled(const void *Q, const void *K, const void *V,
                              void *O, int tokens, int heads, int dim)
{
    (void)Q; (void)K; (void)V; (void)O; (void)tokens; (void)heads; (void)dim;
    return H3_CUDA_GONE;
}

int cuda_h3_attn_device_flash(const void *Q, const void *K, const void *V,
                              void *O, int tokens, int heads, int dim)
{
    (void)Q; (void)K; (void)V; (void)O; (void)tokens; (void)heads; (void)dim;
    return H3_CUDA_GONE;
}

int cuda_h3_attn_device_flash_bn16(const void *Q, const void *K, const void *V,
                                   void *O, int tokens, int heads, int dim)
{
    (void)Q; (void)K; (void)V; (void)O; (void)tokens; (void)heads; (void)dim;
    return H3_CUDA_GONE;
}

/* The one exception: "is CUDA work finished?" on a machine with no CUDA is trivially 0
 * (nothing is in flight). Returning -1 here would make the fence report a spurious
 * failure on every block. */
int cuda_h3_sync(void)
{
    return 0;
}
