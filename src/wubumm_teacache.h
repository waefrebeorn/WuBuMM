/*
 * wubumm_teacache.h — WuBuMM engine: TeaCache adaptive step skipping.
 *
 * TeaCache (CVPR 2025): tracks the L1 residual change between consecutive
 * denoising steps. When the change is below a threshold, the model output
 * from the previous step is reused instead of running the full transformer.
 *
 * This is the #1 speedup for flow-matching inference: 2-3x faster with
 * negligible quality loss. The key insight is that later denoising steps
 * make smaller changes, so we can skip them.
 *
 * For Music3 (flow-matching): we track the velocity difference between steps.
 * When velocity is "stable" (low relative change), we skip the transformer.
 *
 * Pure C11, self-contained. Opaque struct.
 */
#ifndef WUBUMM_TEACACHE_H
#define WUBUMM_TEACACHE_H

#ifdef __cplusplus
extern "C" {
#endif

typedef struct wubumm_teacache wubumm_teacache_t;

/* Create a TeaCache tracker.
 * threshold: relative L1 change threshold (e.g. 0.15 = skip when <15% change)
 * coeff: scheduler coefficient for the current step
 * steps: total number of denoising steps */
wubumm_teacache_t *wubumm_teacache_create(float threshold, int steps);

/* Reset for a new generation */
void wubumm_teacache_reset(wubumm_teacache_t *tc);

/* Ask whether to skip this step.
 * prev_output: the model output from the previous step [n_elements]
 * Returns: 1 if we should skip (reuse prev), 0 if we should compute.
 * Also stores the current output for next comparison. */
int wubumm_teacache_should_skip(wubumm_teacache_t *tc,
                                 const float *current_output,
                                 int n_elements, int step_idx);

/* Update threshold based on current step (adaptive mode).
 * Later steps naturally have smaller changes, so we scale the threshold. */
void wubumm_teacache_adapt(wubumm_teacache_t *tc, int step_idx, int total_steps);

/* Get the number of steps skipped so far (for logging) */
int wubumm_teacache_skipped(const wubumm_teacache_t *tc);

void wubumm_teacache_destroy(wubumm_teacache_t *tc);

#ifdef __cplusplus
}
#endif

#endif /* WUBUMM_TEACACHE_H */
