#ifndef CUDA_H3_ATTN_H
#define CUDA_H3_ATTN_H
#ifdef __cplusplus
extern "C" {
#endif
/* Q/K/V/O are host F32 arrays in native [token][head][dim] layout.
 * Returns 0 on success, negative on error. */
int cuda_h3_attn_f32(const float *Q, const float *K, const float *V,
                     float *O, int tokens, int heads, int dim);
#ifdef __cplusplus
}
#endif
#endif
