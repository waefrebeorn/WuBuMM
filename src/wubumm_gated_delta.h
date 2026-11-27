#ifndef WUBUMM_GATED_DELTA_H
#define WUBUMM_GATED_DELTA_H

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Gated DeltaNet forward for one token, one layer.
 *
 * x: [hidden] input token embedding
 * S: [num_kv_heads][v_head_dim][qk_head_dim] recurrent state (modified in-place)
 * out: [hidden] output (caller allocates)
 *
 * All weight pointers are F32.
 * scratch: caller-allocated workspace (see gated_delta_scratch_size())
 */
void gated_delta_forward(
    const float *x, float *S, float *out,
    const float *wq, const float *wk, const float *wv,
    const float *w_gate, const float *w_beta, const float *w_alpha,
    const float *A_log, const float *dt_bias,
    const float *out_proj, const float *norm_weight,
    float *q_buf, float *k_buf, float *v_buf,
    float *gate_buf, float *beta_buf,
    int hidden, int num_kv_heads, int qk_head_dim, int v_head_dim,
    int gate_dim);

/* Required scratch size in floats */
static inline int gated_delta_scratch_size(int num_kv_heads, int qk_head_dim, int v_head_dim, int gate_dim) {
    return num_kv_heads * qk_head_dim      /* q_buf */
         + num_kv_heads * qk_head_dim      /* k_buf */
         + num_kv_heads * v_head_dim       /* v_buf */
         + gate_dim                         /* gate_buf */
         + num_kv_heads * v_head_dim       /* beta_buf */
         + num_kv_heads * v_head_dim       /* y_buf (reuses out) */
         + v_head_dim                       /* kv_mem */
         + v_head_dim;                      /* delta */
}

/* State size in floats */
static inline int gated_delta_state_size(int num_kv_heads, int v_head_dim, int qk_head_dim) {
    return num_kv_heads * v_head_dim * qk_head_dim;
}

#ifdef __cplusplus
}
#endif

#endif /* WUBUMM_GATED_DELTA_H */
