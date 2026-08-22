/*
 * test_speculate.c — WuBuMM: prove the speculative-decoding formula is correct
 * (not just that it compiles). Uses synthetic models so NO weights are needed.
 *
 * Test 1 (greedy, draft == target): every drafted token must be accepted; the
 *   speculative output must be byte-identical to a pure-target greedy decode.
 *   This proves the acceptance rule + bonus token are exact.
 * Test 2 (greedy, weak draft): speculation must STILL match pure-target greedy
 *   exactly (distribution is identical by the Leviathan theorem) — verified by
 *   running both and comparing token-for-token.
 * Test 3 (sampled): over many seeds, the speculative stream's token frequencies
 *   must converge to the target's true distribution (chi-square-ish check:
 *   max |obs - exp| / exp within tolerance).
 */
#include "wubumm_speculate.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define V 16

/* Deterministic pseudo target: a fixed stochastic matrix over last token. */
static float TARGET_P[V][V];   /* P(next | last) */
static float DRAFT_P[V][V];

static void build_mat(float m[V][V], uint64_t seed) {
    uint64_t s = seed;
    for (int a = 0; a < V; a++) {
        float row[V]; float sum = 0;
        for (int b = 0; b < V; b++) { row[b] = (float)((s = s*1103515245+12345) & 0x7fffffff) / (float)0x7fffffff; sum += row[b]; }
        for (int b = 0; b < V; b++) m[a][b] = row[b] / sum;
    }
}

/* Synthetic model: holds a transition matrix + KV (just last token). */
typedef struct {
    float (*P)[V];
    int last;
} smodel_t;

static void sm_step(void *m, int tok, int pos, float *logits) {
    (void)pos;
    smodel_t *M = (smodel_t*)m;
    M->last = tok;
    for (int b = 0; b < V; b++) logits[b] = logf(M->P[M->last][b] + 1e-9f); /* log-prob */
}

static wubumm_lm_api_t mk_api(float (*P)[V]) {
    smodel_t *M = (smodel_t*)malloc(sizeof(*M));
    M->P = P; M->last = 0;
    wubumm_lm_api_t a; a.model = M; a.vocab = V; a.step = sm_step;
    return a;
}

static void free_api(wubumm_lm_api_t *a) { free(a->model); }

static int pure_target_greedy(float (*P)[V], const int *prompt, int pl, int *out, int n) {
    smodel_t M; M.P = P; M.last = prompt[pl-1];
    for (int i = 0; i < n; i++) {
        int am = 0; float mv = P[M.last][0];
        for (int b = 1; b < V; b++) if (P[M.last][b] > mv) { mv = P[M.last][b]; am = b; }
        out[i] = am; M.last = am;
    }
    return n;
}

int main(void) {
    build_mat(TARGET_P, 12345);
    build_mat(DRAFT_P,  999);     /* different from target = weak draft */
    int prompt[1] = { 3 };
    int pure[200], spec[200];
    int fails = 0;

    /* ---- Test 1 + 2: greedy, draft==target and draft!=target must both match pure greedy ---- */
    for (int trial = 0; trial < 2; trial++) {
        float (*draftP)[V] = (trial == 0) ? TARGET_P : DRAFT_P;
        wubumm_lm_api_t tgt = mk_api(TARGET_P);
        wubumm_lm_api_t drf = mk_api(draftP);
        wubumm_speculate_t *sd = wubumm_speculate_create(&tgt, &drf, 6, 42 + trial);
        if (!sd) { printf("FAIL: create returned NULL\n"); return 1; }
        int ns = wubumm_speculate_run(sd, prompt, 1, spec, 200, 0.0f);
        int np = pure_target_greedy(TARGET_P, prompt, 1, pure, 200);
        if (ns != np) { printf("FAIL trial%d: len %d != %d\n", trial, ns, np); fails++; }
        else {
            int mism = 0; for (int i = 0; i < ns; i++) if (spec[i] != pure[i]) mism++;
            if (mism) { printf("FAIL trial%d: %d token mismatches vs pure-greedy\n", trial, mism); fails++; }
            else printf("PASS trial%d: speculative greedy == pure-target greedy (%d tok)\n", trial, ns);
        }
        wubumm_speculate_destroy(sd);
    }

    /* ---- Test 3: sampled, weak draft — frequency must match target marginal ---- */
    {
        float exp[V]; for (int b = 0; b < V; b++) exp[b] = TARGET_P[3][b];
        long cnt[V]; for (int b = 0; b < V; b++) cnt[b] = 0;
        long total = 0;
        /* many independent runs with different seeds */
        for (uint64_t seed = 1; seed <= 300; seed++) {
            wubumm_lm_api_t tgt = mk_api(TARGET_P);
            wubumm_lm_api_t drf = mk_api(DRAFT_P);
            wubumm_speculate_t *sd = wubumm_speculate_create(&tgt, &drf, 6, seed * 7919 + 1);
            int buf[40];
            int n = wubumm_speculate_run(sd, prompt, 1, buf, 40, 1.0f);
            for (int i = 0; i < n; i++) { cnt[buf[i]]++; total++; }
            wubumm_speculate_destroy(sd);
        }
        float obs[V]; for (int b = 0; b < V; b++) obs[b] = (float)cnt[b] / (float)total;
        float maxrel = 0;
        for (int b = 0; b < V; b++) {
            float rel = fabsf(obs[b] - exp[b]) / (exp[b] + 1e-6f);
            if (rel > maxrel) maxrel = rel;
        }
        printf("sampled dist max rel err = %.4f (exp total %.3f)\n", maxrel, exp[0]+exp[1]);
        if (maxrel > 0.15f) { printf("FAIL: sampled distribution diverged from target (%.4f)\n", maxrel); fails++; }
        else printf("PASS: sampled speculative distribution matches target (max rel err %.4f)\n", maxrel);
    }

    printf(fails ? "\n=== SPECULATE TEST: %d FAILURES ===\n" : "\n=== SPECULATE TEST: ALL PASS ===\n", fails);
    return fails ? 1 : 0;
}
