/* wubumm_h3block_q8.c — H3 block with native INT8 quantized weights.
 *
 * Key insight: weights are INT8, activations are FP32.
 * Instead of dequantizing weights to F32 (wasting 4× memory bandwidth),
 * we accumulate in INT32 and dequantize ONCE at the output.
 *
 * For y = W @ x where W is INT8 with per-row scale:
 *   y_f32 = (W_int8 @ x_f32) * scale
 *   
 * But even better: quantize x to INT8 too, do INT8×INT8 → INT32 dot product,
 * then dequantize: y = (dot_int32) * (scale_w * scale_x)
 *
 * This is exactly how GGUF/llama.cpp works.
 *
 * For H3 specifically:
 *   - QKV projection: W_int8 [IH, H] × x_fp32 [H] → acc_int32 [IH] → scale → fp32
 *   - FFN: same pattern
 *   - Attention: stays in fp32 (small matrices, precision-critical)
 *   - AdaLN: stays in fp32
 */

#ifndef WUBUMM_H3BLOCK_Q8_H
#define WUBUMM_H3BLOCK_Q8_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* INT8 quantized weight set for one H3 block */
typedef struct {
    /* Quantized weights [rows, cols], row-major */
    const int8_t *q_q, *q_k, *q_v, *q_out;  /* [IH, H] or [H, IH] */
    const int8_t *q_ff1, *q_ff2, *q_ffg;     /* [FD, H] or [H, FD] */
    /* Per-row scale factors (one per output row) */
    float q_q_scale, q_k_scale, q_v_scale, q_out_scale;
    float q_ff1_scale, q_ff2_scale, q_ffg_scale;
    /* Block scales (per-row would be ideal, but per-tensor is simpler) */
    const float *row_scales_q, *row_scales_k, *row_scales_v, *row_scales_out;
    const float *row_scales_ff1, *row_scales_ff2, *row_scales_ffg;
    
    /* FP32 weights (small, keep as-is) */
    const float *nq_w, *nk_w;       /* [HD] */
    const float *ada_w, *ada_b;     /* [6*MOD*H, TE] */
    const float *norm1_w, *norm2_w; /* [H] */
    
    int hidden, heads, head_dim, ffn_dim, te_dim;
} wubumm_h3block_q8_t;

/* Initialize from raw weight files */
int wubumm_h3block_q8_init(wubumm_h3block_q8_t *blk, int hidden, int heads, int head_dim, int ffn_dim, int te_dim);

/* Forward pass with INT8 GEMV
 * x: [seq, H] fp32 input/output
 * temb: [TE] fp32 timestep embedding
 * adaln_idx: [seq] modality tags
 * rot_cos/sin: [seq, 96] rotary
 * scratch: preallocated scratch buffer
 */
/* Forward pass with manual scratch management
 * Returns 0 on success, -1 on error */
int wubumm_h3block_q8_forward(
    wubumm_h3block_q8_t *blk,
    float *x, const float *temb, const int *adaln_idx,
    const float *rot_cos, const float *rot_sin,
    int seq_len, int rotary_dim, float *scratch, size_t scratch_size);

void wubumm_h3block_q8_close(wubumm_h3block_q8_t *blk);

#ifdef __cplusplus
}
#endif

#endif
