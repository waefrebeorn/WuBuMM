/*
 * wubumm_h3_snake.h - WuBuMM engine: Snake activations + anti-aliased resampling for H3.
 */
#ifndef WUBUMM_H3_SNAKE_H
#define WUBUMM_H3_SNAKE_H

#include <stddef.h>

/* Snake1d: x + (alpha + 1e-9)^-1 * sin(alpha*x)^2 */
void h3_snake_forward(const float *x, float *y, const float *alpha, int ch, int T);

/* SnakeBeta: x + (exp(beta) + 1e-9)^-1 * sin(exp(alpha)*x)^2 */
void h3_snake_beta_forward(const float *x, float *y, const float *alpha, const float *beta, int ch, int T);

/* Anti-aliased upsample by ratio x */
int h3_up_full_length(int T, int ratio, int kernel_size);

void h3_upsample(const float *x, float *y, int ch, int T, int ratio, int kernel_size, const float *filt_in);

/* Anti-aliased downsample by ratio x */
void h3_downsample(const float *x, float *y, int ch, int T, int ratio, int kernel_size, const float *filt_in);

/* Alias-free activation: upsample -> SnakeBeta -> downsample.
 * up_filt/down_filt are the CHECKPOINT's stored filters (NULL = generate Kaiser-sinc,
 * legacy behaviour): the release audio VAE stores per-activation filters and ignoring
 * them produced cos 0.07 vs the torch oracle. */
void h3_alias_free_activation(const float *x, float *y, int ch, int T,
                              const float *alpha, const float *beta,
                              int ratio, int kernel_size,
                              const float *up_filt, const float *down_filt);

#endif /* WUBUMM_H3_SNAKE_H */
