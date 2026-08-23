#ifndef WUBUMM_COND_ENC_H
#define WUBUMM_COND_ENC_H

#define WUBUMM_COND_LAYERS 8

typedef struct wubumm_cond_enc wubumm_cond_enc_t;

wubumm_cond_enc_t *wubumm_cond_enc_create(const char *weight_dir);
void wubumm_cond_enc_destroy(wubumm_cond_enc_t *enc);
void wubumm_cond_enc_forward(wubumm_cond_enc_t *enc, const float *hidden,
                              float *out, int num_frames);
int wubumm_cond_enc_latent_length(int num_frames);

#endif
