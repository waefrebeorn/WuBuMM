/*
 * wubumm_cosine.h — WuBuMM engine: cosine-similarity acceptance gate.
 *
 * The governance primitive for the "swap superior tech like Legos" mandate.
 * Every engine component (LLM, flow, VAE, cond-enc, RVQ decoder) is gated by a
 * mathematical cosine-similarity check against a reference anchor: a candidate
 * component is ACCEPTED only if its outputs match the anchor within tolerance.
 * This prevents silent upgrade-regressions — swaps are accepted by MATH, not vibes.
 *
 * Pure C11, opaque struct, minimal includes, no god headers, no deps.
 */
#ifndef WUBUMM_COSINE_H
#define WUBUMM_COSINE_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Cosine similarity of two equal-length float vectors in [-1, 1].
 * Returns 0.0 on zero-norm input (safe). */
float wubumm_cosine(const float *a, const float *b, size_t n);

/* A gated acceptance decision for one component swap. */
typedef struct wubumm_cosine_gate wubumm_cosine_gate_t;

/* Create a gate for a named component with a cosine tolerance.
 * tol: minimum cosine to ACCEPT (e.g. 0.99 tensor-level, 0.95 feature-level).
 * name: component label (e.g. "flow_transformer", "vocoder"). */
wubumm_cosine_gate_t *wubumm_cosine_gate_create(const char *name, float tol);
void wubumm_cosine_gate_destroy(wubumm_cosine_gate_t *g);

/* Record one probe: cosine between candidate output and anchor output.
 * Returns 1 if this single probe passes (cosine >= tol), else 0. */
int wubumm_cosine_gate_probe(wubumm_cosine_gate_t *g, const float *cand,
                             const float *anchor, size_t n);

/* Final verdict after probing a set: ACCEPT if ALL probes passed (strict)
 * or if mean cosine >= tol (lenient). Returns 1=accept, 0=reject. */
int  wubumm_cosine_gate_verdict(const wubumm_cosine_gate_t *g, int strict);
float wubumm_cosine_gate_min(const wubumm_cosine_gate_t *g);
float wubumm_cosine_gate_mean(const wubumm_cosine_gate_t *g);
int   wubumm_cosine_gate_n_probes(const wubumm_cosine_gate_t *g);

#ifdef __cplusplus
}
#endif

#endif /* WUBUMM_COSINE_H */
