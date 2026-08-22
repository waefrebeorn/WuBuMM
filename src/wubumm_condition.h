/*
 * wubumm_condition.h — WuBuMM engine: Condition Encoder.
 *
 * Projects LLM hidden states [4096, L] → flow matching condition [2048, L].
 */
#ifndef WUBUMM_CONDITION_H
#define WUBUMM_CONDITION_H

#ifdef __cplusplus
extern "C" {
#endif

typedef struct wubumm_condition wubumm_condition_t;

wubumm_condition_t *wubumm_condition_create(const float *proj_w, const float *proj_b, float scale);
void wubumm_condition_free(wubumm_condition_t *c);

/* hidden: [4096, L] (column-major: hidden[ch * L + t]) */
/* cond: [2048, L] output */
void wubumm_condition_forward(wubumm_condition_t *c, const float *hidden, float *cond, int n_frames);

#ifdef __cplusplus
}
#endif

#endif
