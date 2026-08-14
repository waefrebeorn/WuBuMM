/*
 * wubumm_mmrope.h — 3D Multimodal RoPE for MiniMax H3 (WuBuMM).
 *
 * H3-Omni-Transformer encodes positional relationships across temporal and
 * two spatial dimensions (t, h, w). Head dim split into 3 equal segments:
 *   - First 1/3:  temporal RoPE (position varies by frame)
 *   - Middle 1/3: spatial height RoPE (position varies by row)
 *   - Last 1/3:   spatial width RoPE (position varies by column)
 *
 * Ripped from wubuwizard (wubu_mmrope) into the WuBuMM native path.
 */
#ifndef WUBUMM_MMROPE_H
#define WUBUMM_MMROPE_H

#ifdef __cplusplus
extern "C" {
#endif

typedef struct wubumm_mmrope wubumm_mmrope_t;

/* head_dim must be divisible by 3 and by 2. pos_* arrays hold seq_len pos. */
wubumm_mmrope_t *wubumm_mmrope_init(int head_dim,
                                    float theta_t, float theta_h, float theta_w,
                                    int num_tok_t, int num_tok_h, int num_tok_w,
                                    const int *pos_t, const int *pos_h,
                                    const int *pos_w);

/* Apply in-place to qk [seq_len, n_heads, head_dim]. */
void wubumm_mmrope_apply(const wubumm_mmrope_t *ctx,
                         float *qk, int seq_len, int n_heads);

void wubumm_mmrope_close(wubumm_mmrope_t *ctx);

#ifdef __cplusplus
}
#endif

#endif /* WUBUMM_MMROPE_H */
