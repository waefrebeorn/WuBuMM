/*
 * wubumm_snake.h — WuBuMM engine: Snake activation for audio models.
 *
 * Snake activation (Learnable Oscillations): x + (1/alpha) * sin(alpha*x)^2
 * Used in the vocoder for audio generation. The alpha parameter controls
 * the frequency of oscillation — learned during training.
 *
 * We use the folded sin for speed: sin_folded avoids libm.
 *
 * Pure C11 + AVX2, self-contained.
 */
#ifndef WUBUMM_SNAKE_H
#define WUBUMM_SNAKE_H

#ifdef __cplusplus
extern "C" {
#endif

/* Snake activation: out[i] = x[i] + (1/alpha) * sin(alpha * x[i])^2
 * alpha: learned parameter (per-channel, shape [1, channels, 1]).
 * Done in-place for memory efficiency. */
void wubumm_snake(const float *x, float *out, const float *alpha,
                  int n, int channels);

/* Snake with AVX2 vectorization. Processes 8 elements at a time. */
void wubumm_snake_avx2(const float *x, float *out, const float *alpha,
                       int n, int channels);

#ifdef __cplusplus
}
#endif

#endif /* WUBUMM_SNAKE_H */
