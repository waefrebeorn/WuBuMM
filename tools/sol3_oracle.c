/* sol3_oracle.c - parity + quality gate for the C11 Sol3 port.
 *
 * Reads build/sol3_fixture/{q,k,v,out_ref,dense_ref}.bin (written by
 * tools/sol3_ref.py --dump-c) and reports:
 *   1. C11 vs numpy reference (must be >= 0.999 cosine: it is the same math)
 *   2. C11 vs dense fp32 attention (the quality Sol3 trades away)
 *   3. routing sparsity, and wall time for both paths
 */
#include "../src/wubumm_sol3.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_s(void)
{
    return (double)clock() / (double)CLOCKS_PER_SEC;
}

static float *load_f32(const char *path, size_t n)
{
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); return NULL; }
    float *a = (float *)malloc(n * sizeof(float));
    if (!a) { fclose(f); return NULL; }
    if (fread(a, sizeof(float), n, f) != n) { fprintf(stderr, "short read %s\n", path); free(a); fclose(f); return NULL; }
    fclose(f);
    return a;
}

static double cos_sim(const float *a, const float *b, size_t n)
{
    long double dot = 0.0L, na = 0.0L, nb = 0.0L;
    for (size_t i = 0; i < n; i++) {
        dot += (long double)a[i] * b[i];
        na += (long double)a[i] * a[i];
        nb += (long double)b[i] * b[i];
    }
    if (na == 0.0L || nb == 0.0L) return 0.0;
    return (double)(dot / sqrtl(na * nb));
}

int main(int argc, char **argv)
{
    int T = 944, H = 56, D = 128;
    float tau = 1.0f;
    const char *dir = "build/sol3_fixture";
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--dir") && i + 1 < argc) dir = argv[++i];
        else if (!strcmp(argv[i], "--tau") && i + 1 < argc) tau = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--t") && i + 1 < argc) T = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--h") && i + 1 < argc) H = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--d") && i + 1 < argc) D = atoi(argv[++i]);
    }
    size_t n = (size_t)T * H * D;
    char p[1024];
    snprintf(p, sizeof p, "%s/q.bin", dir);      float *q = load_f32(p, n);
    snprintf(p, sizeof p, "%s/k.bin", dir);      float *k = load_f32(p, n);
    snprintf(p, sizeof p, "%s/v.bin", dir);      float *v = load_f32(p, n);
    snprintf(p, sizeof p, "%s/out_ref.bin", dir); float *ref = load_f32(p, n);
    snprintf(p, sizeof p, "%s/dense_ref.bin", dir); float *dref = load_f32(p, n);
    if (!q || !k || !v || !ref || !dref) return 1;

    float *o = (float *)malloc(n * sizeof(float));
    float *od = (float *)malloc(n * sizeof(float));
    if (!o || !od) return 1;

    double t0 = now_s();
    if (wubumm_attn_dense_ref(q, k, v, od, T, H, D)) { fprintf(stderr, "dense failed\n"); return 1; }
    double t_dense = now_s() - t0;

    wubumm_sol3_cfg cfg = wubumm_sol3_default_cfg(tau);
    cfg.sink_tokens = 76;
    cfg.sink_start = 0;
    wubumm_sol3 *s = wubumm_sol3_create(T, H, D, &cfg);
    if (!s) { fprintf(stderr, "sol3 create failed\n"); return 1; }

    t0 = now_s();
    if (wubumm_sol3_prepare(s, k, v)) { fprintf(stderr, "prepare failed\n"); return 1; }
    double t_prep = now_s() - t0;
    t0 = now_s();
    if (wubumm_sol3_route(s, q, k)) { fprintf(stderr, "route failed\n"); return 1; }
    double t_route = now_s() - t0;
    t0 = now_s();
    if (wubumm_sol3_forward(s, q, k, v, o)) { fprintf(stderr, "forward failed\n"); return 1; }
    double t_fwd = now_s() - t0;

    wubumm_sol3_stats st;
    wubumm_sol3_get_stats(s, &st);

    double c_ref = cos_sim(o, ref, n), c_dense = cos_sim(o, dref, n);
    double c_dense_c = cos_sim(od, dref, n);
    double maxabs = 0.0, meanabs = 0.0;
    for (size_t i = 0; i < n; i++) {
        double d = fabs((double)o[i] - ref[i]);
        if (d > maxabs) maxabs = d;
        meanabs += d;
    }
    meanabs /= (double)n;

    printf("T=%d H=%d D=%d tau=%.2f beta1=%.2f sink=%d\n", T, H, D, tau, cfg.beta1, cfg.sink_tokens);
    printf("PARITY  C11 vs numpy ref : cos %.7f  maxabs %.6f  meanabs %.6f\n", c_ref, maxabs, meanabs);
    printf("QUALITY C11 vs dense fp32: cos %.6f\n", c_dense);
    printf("        denseC vs densePy: cos %.7f\n", c_dense_c);
    printf("ROUTE   exact %.1f%%  pure %.1f%%  mixed %.1f%%  selected %.1f%% of mixed tokens\n",
           100.0 * st.exact, 100.0 * st.pure, 100.0 * st.mixed, 100.0 * st.selected_frac);
    printf("TIME    prepare %.3fs  route %.3fs  forward %.3fs  total %.3fs | dense %.3fs\n",
           t_prep, t_route, t_fwd, t_prep + t_route + t_fwd, t_dense);
    printf("VERDICT parity %s (need cos>=0.9990000)\n", c_ref >= 0.999 ? "PASS" : "FAIL");

    free(q); free(k); free(v); free(ref); free(dref); free(o); free(od);
    wubumm_sol3_free(s);
    return c_ref >= 0.999 ? 0 : 2;
}
