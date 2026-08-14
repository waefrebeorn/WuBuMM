/*
 * wubumm_h3norm.h — MiniMax H3 hyperbolic activation for WuBuMM.
 *
 * Self-contained C11 module.
 *
 * H3 activation formula:
 *   gate = sigmoid(W_gate * x + b_gate)   // standard gate (SiLU/Swish)
 *   up   = tanh(W_up  * x + b_up)         // hyperbolic branch (H3 innovation)
 *   out  = gate * up                      // elementwise multiply
 *
 * The gate uses SiLU (swish) like standard LLaMA MLP; the up branch uses
 * tanh instead of SiLU — that is what makes H3 "hyperbolic".
 *
 * Supports F32 weights (caller-owned, no copy) and NF4-quantized weights
 * (dequantized per-row via wubumm_nf4).
 *
 * Ripped from wubuwizard (wubu_h3_norm) into the WuBuMM native path.
 */
#ifndef WUBUMM_H3NORM_H
#define WUBUMM_H3NORM_H

#ifdef __cplusplus
extern "C" {
#endif

typedef struct wubumm_h3norm wubumm_h3norm_t;

/* F32 weights path. gate_w/up_w are [out_dim, in_dim] row-major (caller owns). */
wubumm_h3norm_t *wubumm_h3norm_init(const float *gate_w, const float *gate_b,
                                    const float *up_w, const float *up_b,
                                    long in_dim, long out_dim);

/* NF4 weights path. gate_raw/up_raw are packed NF4 codes (row_bytes each). */
wubumm_h3norm_t *wubumm_h3norm_init_nf4(const unsigned char *gate_raw,
                                        float gate_scale,
                                        const unsigned char *up_raw,
                                        float up_scale,
                                        long in_dim, long out_dim);

/* Apply: x[in_dim] -> out[out_dim]. */
void wubumm_h3norm_apply(const wubumm_h3norm_t *ctx, const float *x, float *out);

void wubumm_h3norm_close(wubumm_h3norm_t *ctx);

#ifdef __cplusplus
}
#endif

#endif /* WUBUMM_H3NORM_H */
