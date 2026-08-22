/*
 * wubumm_speculate.h — WuBuMM engine: speculative decoding (LLM speedup).
 *
 * Implements the EXACT algorithm from Leviathan, Kalman, Matias 2023,
 * "Fast Inference from Transformers via Speculative Decoding"
 * (https://arxiv.org/abs/2211.17192). Distribution of the generated tokens is
 * IDENTICAL to greedy/temperature sampling from the TARGET model — no quality
 * loss, just fewer target forward passes.
 *
 * For WuBuMM: TARGET = the 8B Global LLM (Qwen3-8B), DRAFT = the 0.8B
 * (Qwen3.5-0.8B, D:/1aivoice/WuBuMM/models/Qwen3.5-0.8B-Q4_K_M.gguf). The 0.8B
 * proposes K tokens; the 8B verifies all K in K parallel forward passes
 * (one per position) and accepts the prefix that matches. Accepted tokens are
 * "free" — the 8B only does ~1 forward per K tokens instead of K. Typical
 * 1.8-3x speedup at 8B scale with a same-family 0.8B draft.
 *
 * Both models MUST share the same tokenizer/vocab (draft tokens must be valid
 * target tokens). Qwen3 and Qwen3.5 share the Qwen tokenizer family, so this
 * holds. Asserted at create time.
 *
 * Pure C11, opaque struct, minimal includes, no god headers.
 */
#ifndef WUBUMM_SPECULATE_H
#define WUBUMM_SPECULATE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Model API abstraction — both target and draft satisfy this.
 * step(model, tok, pos, logits_out): append `tok` at position `pos` (advancing
 *   that model's KV cache), return next-token LOGITS [vocab] into logits_out.
 *   `pos` is the position of `tok` (0-based). Caller guarantees sequential
 *   positions; stale slots beyond the committed frontier are never attended,
 *   so positional overwrite is a safe truncate (see wubumm_speculate.c). */
typedef struct wubumm_lm_api {
    void *model;
    int   vocab;
    void (*step)(void *model, int tok, int pos, float *logits_out);
} wubumm_lm_api_t;

typedef struct wubumm_speculate wubumm_speculate_t;

/* Create a speculative decoder.
 * max_K:   max draft tokens per round (typical 4-8).
 * seed:    RNG seed for the acceptance/rejection sampling. */
wubumm_speculate_t *wubumm_speculate_create(const wubumm_lm_api_t *target,
                                            const wubumm_lm_api_t *draft,
                                            int max_K, uint64_t seed);

/* Generate up to max_out tokens after `prompt` (length prompt_len).
 * temperature: 0 = greedy (argmax), >0 = softmax sampling.
 * Returns the number of tokens written to `out`. */
int wubumm_speculate_run(wubumm_speculate_t *sd,
                         const int *prompt, int prompt_len,
                         int *out, int max_out, float temperature);

/* Adaptive draft length query (for telemetry). */
int  wubumm_speculate_cur_K(const wubumm_speculate_t *sd);
void wubumm_speculate_destroy(wubumm_speculate_t *sd);

#ifdef __cplusplus
}
#endif

#endif /* WUBUMM_SPECULATE_H */
