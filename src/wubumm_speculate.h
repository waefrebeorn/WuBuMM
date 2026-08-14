/*
 * wubumm_speculate.h — WuBuMM engine: speculative decoding for Qwen3 8B.
 *
 * Speculative decoding (Leviathan et al. 2023): a smaller "draft" model
 * proposes K tokens, the large model verifies them in parallel. Accepted
 * tokens are kept; rejected tokens and one bonus token from the draft.
 *
 * For WuBuMM: we use the SAME model as both draft and verifier, but the
 * draft runs with TeaCache skipping (fast, approximate) while the verifier
 * runs the full transformer. This gives 1.5-2x token generation speedup
 * without quality loss (same distribution).
 *
 * Pure C11, self-contained.
 */
#ifndef WUBUMM_SPECULATE_H
#define WUBUMM_SPECULATE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct wubumm_speculate wubumm_speculate_t;

/* Create a speculative decoder.
 * max_batch: max tokens to verify in parallel (typically 4-8)
 * temperature: sampling temperature (0 = greedy) */
wubumm_speculate_t *wubumm_speculate_create(int max_batch, float temperature);

/* Reset for a new generation */
void wubumm_speculate_reset(wubumm_speculate_t *sd);

/* Get the number of tokens to draft in the next round */
int wubumm_speculate_draft_len(const wubumm_speculate_t *sd);

/* Record that a draft token was accepted (adjusts draft length) */
void wubumm_speculate_accept(wubumm_speculate_t *sd, int accepted);

/* Record that a draft token was rejected (adjusts draft length) */
void wubumm_speculate_reject(wubumm_speculate_t *sd);

void wubumm_speculate_destroy(wubumm_speculate_t *sd);

#ifdef __cplusplus
}
#endif

#endif /* WUBUMM_SPECULATE_H */
