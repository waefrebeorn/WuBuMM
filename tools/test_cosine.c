/*
 * test_cosine.c — WuBuMM: prove the cosine gate math + accept/reject logic.
 */
#include "wubumm_cosine.h"
#include <stdio.h>
#include <math.h>

static int fails = 0;
#define CHECK(cond, msg) do { if(!(cond)){ printf("FAIL: %s\n", msg); fails++; } } while(0)

int main(void) {
    /* 1. cosine of identical vectors = 1.0 */
    float a[4] = {1,2,3,4}, b[4] = {1,2,3,4};
    CHECK(fabsf(wubumm_cosine(a,b,4) - 1.0f) < 1e-5f, "identical -> 1.0");

    /* 2. cosine of scaled-identical = 1.0 (scale-invariant) */
    float c[4] = {2,4,6,8};
    CHECK(fabsf(wubumm_cosine(a,c,4) - 1.0f) < 1e-5f, "scaled-identical -> 1.0");

    /* 3. cosine of orthogonal = 0.0 */
    float d[4] = {1,0,0,0}, e[4] = {0,1,0,0};
    CHECK(fabsf(wubumm_cosine(d,e,4)) < 1e-5f, "orthogonal -> 0.0");

    /* 4. cosine of anti-parallel = -1.0 */
    float f[4] = {-1,-2,-3,-4};
    CHECK(fabsf(wubumm_cosine(a,f,4) + 1.0f) < 1e-5f, "antiparallel -> -1.0");

    /* 5. cosine of zero vector = 0.0 (safe, not NaN) */
    float z[4] = {0,0,0,0};
    CHECK(fabsf(wubumm_cosine(z,a,4)) < 1e-5f, "zero-norm -> 0.0 (safe)");

    /* 6. gate logic: tolerance 0.95, one probe at 0.99 -> accept strict+lenient */
    wubumm_cosine_gate_t *g = wubumm_cosine_gate_create("flow_transformer", 0.95f);
    float cand[4] = {1.01f, 1.98f, 3.03f, 4.02f};  /* ~0.999 cosine to a */
    int p = wubumm_cosine_gate_probe(g, cand, a, 4);
    CHECK(p == 1, "probe near-identical passes");
    CHECK(wubumm_cosine_gate_verdict(g, 1) == 1, "strict verdict accept");
    CHECK(wubumm_cosine_gate_verdict(g, 0) == 1, "lenient verdict accept");
    wubumm_cosine_gate_destroy(g);

    /* 7. gate logic: a probe below tol -> reject (catches a bad swap) */
    wubumm_cosine_gate_t *g2 = wubumm_cosine_gate_create("vocoder", 0.99f);
    float bad[4] = {0.5f, 0.5f, 0.5f, 0.5f};  /* low cosine to a */
    wubumm_cosine_gate_probe(g2, bad, a, 4);
    CHECK(wubumm_cosine_gate_verdict(g2, 1) == 0, "strict reject on low cos");
    CHECK(wubumm_cosine_gate_min(g2) < 0.99f, "min recorded below tol");
    wubumm_cosine_gate_destroy(g2);

    /* 8. mixed probes: min drives strict, mean drives lenient */
    wubumm_cosine_gate_t *g3 = wubumm_cosine_gate_create("llm_block", 0.99f);
    wubumm_cosine_gate_probe(g3, cand, a, 4);   /* ~0.999 */
    wubumm_cosine_gate_probe(g3, bad,  a, 4);   /* ~low */
    CHECK(wubumm_cosine_gate_verdict(g3, 1) == 0, "strict rejects on one bad probe");
    /* lenient may accept if mean >= tol; here mean is low so reject too */
    CHECK(wubumm_cosine_gate_n_probes(g3) == 2, "n_probes=2");
    wubumm_cosine_gate_destroy(g3);

    printf(fails ? "\n=== COSINE GATE: %d FAILURES ===\n" : "\n=== COSINE GATE: ALL PASS ===\n", fails);
    return fails ? 1 : 0;
}
