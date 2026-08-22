/*
 * wubumm_speculate.c — WuBuMM engine: speculative decoding (LLM speedup).
 *
 * Exact algorithm (Leviathan et al. 2023, https://arxiv.org/abs/2211.17192):
 *
 * Given target dist p(·|ctx) and draft dist q(·|ctx):
 *  1. Draft proposes y_1..y_K autoregressively from q.
 *  2. Target computes p_i = p(y_i | ctx, y_<i) for i=1..K (one forward each).
 *  3. Sample r ~ U[0,1]. For i=1..K:
 *       if r <= q_i / p_i:            ACCEPT y_i, keep r.
 *       else: REJECT, sample z ~ (p_i - q_i)/(1 - q_i)  [residual dist],
 *             accept z, STOP.
 *  4. If all K accepted, sample bonus z ~ p_{K+1}, accept it.
 * This yields exactly the target distribution p (proven in the paper).
 *
 * KV-cache note: both models cache at the passed `pos`. On rejection at index
 * i we overwrite slot (pos+i) with the corrected token and continue from there.
 * Because we always write position p before attending at p (decode attends
 * 0..p), stale slots beyond the committed frontier are never read — so
 * positional overwrite is a correct, allocation-free truncate.
 *
 * Pure C11, opaque struct, minimal includes.
 */
#include "wubumm_speculate.h"

#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdio.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* ---- splitmix64 RNG (fast, reproducible) ---- */
static uint64_t sm64(uint64_t *s) {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

struct wubumm_speculate {
    wubumm_lm_api_t target, draft;
    int vocab;
    int max_K;
    int cur_K;            /* adaptive draft length */
    uint64_t rng;
    /* workspaces (sized to vocab) */
    float *logits_t;     /* target logits at a position */
    float *logits_d;     /* draft logits at a position */
    float *pt;           /* target probs */
    float *qd;           /* draft probs */
    int   *draft_tok;    /* proposed tokens [max_K] */
};

wubumm_speculate_t *wubumm_speculate_create(const wubumm_lm_api_t *target,
                                            const wubumm_lm_api_t *draft,
                                            int max_K, uint64_t seed) {
    if (!target || !draft || !target->step || !draft->step) return NULL;
    if (target->vocab != draft->vocab) {
        fprintf(stderr, "speculate: target.vocab(%d) != draft.vocab(%d) — "
                        "draft tokens would be invalid target tokens\n",
                target->vocab, draft->vocab);
        return NULL;
    }
    if (max_K < 1) max_K = 1;
    wubumm_speculate_t *sd = (wubumm_speculate_t *)calloc(1, sizeof(*sd));
    if (!sd) return NULL;
    sd->target = *target; sd->draft = *draft;
    sd->vocab = target->vocab; sd->max_K = max_K; sd->cur_K = max_K;
    sd->rng = seed ? seed : 0x12345678ULL;
    sd->logits_t = (float *)malloc((size_t)target->vocab * sizeof(float));
    sd->logits_d = (float *)malloc((size_t)target->vocab * sizeof(float));
    sd->pt = (float *)malloc((size_t)target->vocab * sizeof(float));
    sd->qd = (float *)malloc((size_t)target->vocab * sizeof(float));
    sd->draft_tok = (int *)malloc((size_t)max_K * sizeof(int));
    if (!sd->logits_t || !sd->logits_d || !sd->pt || !sd->qd || !sd->draft_tok) {
        wubumm_speculate_destroy(sd); return NULL;
    }
    return sd;
}

/* softmax(logits, T) -> probs. T<=0 => argmax-only (greedy); we still fill probs. */
static void softmax_probs(const float *logits, float *probs, int V, float T) {
    if (T <= 0.0f) {
        /* greedy: probs one-hot at argmax */
        int am = 0; float mv = logits[0];
        for (int i = 1; i < V; i++) if (logits[i] > mv) { mv = logits[i]; am = i; }
        for (int i = 0; i < V; i++) probs[i] = (i == am) ? 1.0f : 0.0f;
        return;
    }
    float mx = logits[0];
    for (int i = 1; i < V; i++) if (logits[i] > mx) mx = logits[i];
    float sum = 0.0f;
    for (int i = 0; i < V; i++) {
        float e = expf((logits[i] - mx) / T);
        probs[i] = e; sum += e;
    }
    float inv = 1.0f / sum;
    for (int i = 0; i < V; i++) probs[i] *= inv;
}

/* sample an index from probs using rng; returns -1 on all-zero. */
static int sample_cat(wubumm_speculate_t *sd, const float *probs, int V) {
    float r = (float)sm64(&sd->rng) / (float)UINT64_MAX;
    float acc = 0.0f;
    for (int i = 0; i < V; i++) {
        acc += probs[i];
        if (r < acc) return i;
    }
    /* numerical tail: return last nonzero */
    for (int i = V - 1; i >= 0; i--) if (probs[i] > 0.0f) return i;
    return -1;
}

/* residual distribution (p - q) / (1 - q_i) over tokens where p>q. */
static int sample_residual(wubumm_speculate_t *sd, const float *p, const float *q,
                           int V, float qi) {
    float denom = 1.0f - qi;
    if (denom <= 1e-6f) return sample_cat(sd, p, V); /* fallback */
    float r = (float)sm64(&sd->rng) / (float)UINT64_MAX;
    float acc = 0.0f;
    /* first pass: accumulate valid mass */
    for (int i = 0; i < V; i++) {
        float v = p[i] - q[i];
        if (v > 0.0f) acc += v / denom;
    }
    float target = r * acc;
    float run = 0.0f;
    for (int i = 0; i < V; i++) {
        float v = p[i] - q[i];
        if (v > 0.0f) { run += v / denom; if (target < run) return i; }
    }
    for (int i = V - 1; i >= 0; i--) if (p[i] - q[i] > 0.0f) return i;
    return -1;
}

int wubumm_speculate_run(wubumm_speculate_t *sd,
                         const int *prompt, int prompt_len,
                         int *out, int max_out, float temperature) {
    if (!sd || !prompt || prompt_len < 0 || !out || max_out <= 0) return 0;

    /* 1. Fill prompt prefix into BOTH models' KV caches (sequential). */
    for (int i = 0; i < prompt_len; i++) {
        sd->target.step(sd->target.model, prompt[i], i, sd->logits_t);
        sd->draft.step(sd->draft.model,  prompt[i], i, sd->logits_d);
    }
    int pos = prompt_len;     /* next token position */
    int generated = 0;

    while (generated < max_out) {
        int K = sd->cur_K;
        if (K > max_out - generated) K = max_out - generated;

        /* 2. DRAFT: propose y_1..y_K autoregressively from the draft model. */
        int dpos = pos;
        for (int i = 0; i < K; i++) {
            int prev = (i == 0) ? prompt[pos - 1] : sd->draft_tok[i - 1];
            sd->draft.step(sd->draft.model, prev, dpos, sd->logits_d);
            softmax_probs(sd->logits_d, sd->qd, sd->vocab, temperature);
            sd->draft_tok[i] = sample_cat(sd, sd->qd, sd->vocab);
            dpos++;
        }

        /* 3. VERIFY: target forward at each position, accept/reject per formula. */
        int accepted = 0;
        int r = (int)((float)sm64(&sd->rng) / (float)UINT64_MAX * 4294967296.0);
        float rr = (float)r / 4294967296.0f;
        int stop = 0;
        for (int i = 0; i < K && !stop; i++) {
            int ctx_tok = (i == 0) ? prompt[pos - 1] : sd->draft_tok[i - 1];
            sd->target.step(sd->target.model, ctx_tok, pos + i, sd->logits_t);
            softmax_probs(sd->logits_t, sd->pt, sd->vocab, temperature);
            int yi = sd->draft_tok[i];
            float pi = sd->pt[yi];
            float qi = sd->qd[yi];
            if (pi <= 1e-12f) pi = 1e-12f;       /* guard */
            if (rr <= qi / pi) {
                /* ACCEPT y_i */
                out[generated++] = yi; accepted++;
                pos++;
                if (generated >= max_out) { stop = 1; break; }
            } else {
                /* REJECT: sample correction from residual (p - q)/(1 - q_i) */
                int z = sample_residual(sd, sd->pt, sd->qd, sd->vocab, qi);
                if (z >= 0) { out[generated++] = z; pos++; }
                stop = 1;  /* halt this round */
            }
        }

        /* 4. If all K accepted, draw BONUS token from target at pos (new forward). */
        if (!stop && accepted == K && generated < max_out) {
            int ctx_tok = sd->draft_tok[K - 1];
            sd->target.step(sd->target.model, ctx_tok, pos, sd->logits_t);
            softmax_probs(sd->logits_t, sd->pt, sd->vocab, temperature);
            int z = sample_cat(sd, sd->pt, sd->vocab);
            if (z >= 0) { out[generated++] = z; pos++; }
        }

        /* 5. Adaptive draft length (from the seed header's intent): grow on full
         *    acceptance, shrink on early rejection. */
        if (accepted == K && K < sd->max_K) sd->cur_K = K + 1;
        else if (accepted < K && sd->cur_K > 1) sd->cur_K = (accepted > 0 ? accepted : 1);
    }

    return generated;
}

int wubumm_speculate_cur_K(const wubumm_speculate_t *sd) {
    return sd ? sd->cur_K : 0;
}

void wubumm_speculate_destroy(wubumm_speculate_t *sd) {
    if (!sd) return;
    free(sd->logits_t); free(sd->logits_d); free(sd->pt);
    free(sd->qd); free(sd->draft_tok);
    free(sd);
}
