#ifndef WUBUMM_DEPTH_DEC_H
#define WUBUMM_DEPTH_DEC_H

typedef struct wubumm_depth_dec wubumm_depth_dec_t;

wubumm_depth_dec_t *wubumm_depth_dec_create(const char *weight_dir);
void wubumm_depth_dec_destroy(wubumm_depth_dec_t *dec);
void wubumm_depth_dec_forward(wubumm_depth_dec_t *dec, const float *inputs, float *output,
                               int seq_len);
void wubumm_depth_dec_logits(wubumm_depth_dec_t *dec, const float *hidden, float *logits,
                              int codebook_idx);

#endif
