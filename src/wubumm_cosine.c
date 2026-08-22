/*
 * wubumm_cosine.c — WuBuMM engine: cosine-similarity acceptance gate.
 *
 * Implements the mathematical acceptance function for Lego component swaps:
 *   cosine(a,b) = <a,b> / (||a|| * ||b||)
 * A candidate component is accepted only when its outputs stay within a
 * cosine tolerance of the reference anchor. Numerically stable (guards
 * zero-norm, uses double accumulation).
 *
 * Pure C11, opaque struct, minimal includes.
 */
#include "wubumm_cosine.h"

#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdio.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

float wubumm_cosine(const float *a, const float *b, size_t n) {
    if (!a || !b || n == 0) return 0.0f;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; i++) {
        double av = a[i], bv = b[i];
        dot += av * bv;
        na  += av * av;
        nb  += bv * bv;
    }
    double denom = sqrt(na) * sqrt(nb);
    if (denom <= 1e-12) return 0.0f;   /* one side is zero -> undefined -> reject */
    double c = dot / denom;
    /* clamp to [-1,1] against FP drift */
    if (c >  1.0) c =  1.0;
    if (c < -1.0) c = -1.0;
    return (float)c;
}

struct wubumm_cosine_gate {
    char   name[64];
    float  tol;
    int    n_probes;
    float  min_cos;
    double sum_cos;
};

wubumm_cosine_gate_t *wubumm_cosine_gate_create(const char *name, float tol) {
    wubumm_cosine_gate_t *g = (wubumm_cosine_gate_t *)calloc(1, sizeof(*g));
    if (!g) return NULL;
    if (name) {
        strncpy(g->name, name, sizeof(g->name) - 1);
        g->name[sizeof(g->name) - 1] = '\0';
    }
    g->tol = tol;
    g->n_probes = 0;
    g->min_cos = 1.0f;
    g->sum_cos = 0.0;
    return g;
}

void wubumm_cosine_gate_destroy(wubumm_cosine_gate_t *g) { free(g); }

int wubumm_cosine_gate_probe(wubumm_cosine_gate_t *g, const float *cand,
                             const float *anchor, size_t n) {
    if (!g) return 0;
    float c = wubumm_cosine(cand, anchor, n);
    g->n_probes++;
    g->sum_cos += c;
    if (c < g->min_cos) g->min_cos = c;
    return (c >= g->tol) ? 1 : 0;
}

int wubumm_cosine_gate_verdict(const wubumm_cosine_gate_t *g, int strict) {
    if (!g || g->n_probes == 0) return 0;
    if (strict) return (g->min_cos >= g->tol) ? 1 : 0;
    return (g->sum_cos / g->n_probes >= g->tol) ? 1 : 0;
}

float wubumm_cosine_gate_min(const wubumm_cosine_gate_t *g)   { return g ? g->min_cos : 0.0f; }
float wubumm_cosine_gate_mean(const wubumm_cosine_gate_t *g)  { return g && g->n_probes ? (float)(g->sum_cos / g->n_probes) : 0.0f; }
int   wubumm_cosine_gate_n_probes(const wubumm_cosine_gate_t *g) { return g ? g->n_probes : 0; }
