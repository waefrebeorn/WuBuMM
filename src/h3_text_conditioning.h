/*
 * h3_text_conditioning.h — Text conditioning pipeline for H3 DiT
 */
#ifndef H3_TEXT_CONDITIONING_H
#define H3_TEXT_CONDITIONING_H

#include "wubumm_safetensors.h"

typedef struct {
    /* condition_proj */
    float *cond_w;  /* [H, TEXT_DIM] */
    float *cond_b;  /* [H] */
    
    /* token_refiner blocks */
    float *ref_norm1[2];   /* [H] each */
    float *ref_norm2[2];   /* [H] each */
    float *ref_qkv[2];     /* [3*H, H] each */
    float *ref_out[2];     /* [H, IH] each */
    float *ref_qn[2];      /* [HDIM] each */
    float *ref_kn[2];      /* [HDIM] each */
    float *ref_fc1[2];     /* [2*FD, H] each */
    float *ref_fc2[2];     /* [H, FD] each */
    float *ref_final_norm; /* [H] */
} TextConditioner;

int h3tc_init(TextConditioner *tc, wubumm_st_t *st);
void h3tc_free(TextConditioner *tc);
void h3tc_cond_proj(TextConditioner *tc, float *out, const float *text_emb, int text_len);
void h3tc_refine(TextConditioner *tc, float *emb, int text_len);

#endif
