/* h3vk2_sched_parity.c — gate the C11 flow-Euler sampler against the reference schedule.
 *
 * usage: h3vk2_sched_parity <case_dir> <nsteps> <shift> <max_raw_t> <min_raw_t> <fss> <n>
 *
 * Compares the full sigma ladder (nsteps+1 values) and the integrated trajectory after nsteps
 * u-velocity Euler steps on <n> elements.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "h3vk2_sched.h"

static float *load(const char *dir, const char *name, size_t n) {
    char path[1024];
    snprintf(path, sizeof path, "%s/%s", dir, name);
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    float *p = (float *)malloc(sizeof(float) * n);
    if (p && fread(p, sizeof(float), n, f) != n) {
        free(p);
        p = NULL;
    }
    fclose(f);
    return p;
}

static int compare(const char *label, const float *got, const float *ref, size_t n) {
    double num = 0, den = 0, dot = 0, na = 0, nb = 0, maxabs = 0;
    for (size_t i = 0; i < n; i++) {
        const double a = got[i], b = ref[i];
        const double d = a - b;
        num += d * d;
        den += b * b;
        dot += a * b;
        na += a * a;
        nb += b * b;
        if (d < 0 ? -d > maxabs : d > maxabs) maxabs = d < 0 ? -d : d;
    }
    const double rel = den > 0 ? __builtin_sqrt(num / den) : __builtin_sqrt(num);
    const double cos = (na > 0 && nb > 0) ? dot / (__builtin_sqrt(na) * __builtin_sqrt(nb)) : 0;
    printf("  %-8s rel_L2 %.3e  cos %.9f  max_abs %.3e  (n=%zu)\n", label, rel, cos, maxabs, n);
    return rel <= 1e-6 && cos >= 0.999999 ? 0 : 1;
}

int main(int argc, char **argv) {
    if (argc != 8) {
        fprintf(stderr, "usage: %s <case_dir> <nsteps> <shift> <max_raw_t> <min_raw_t> <fss> <n>\n",
                argv[0]);
        return 2;
    }
    const char *dir = argv[1];
    const int nsteps = atoi(argv[2]);
    const float shift = (float)atof(argv[3]);
    const float max_raw_t = (float)atof(argv[4]);
    const float min_raw_t = (float)atof(argv[5]);
    const float fss = (float)atof(argv[6]);
    const size_t n = (size_t)atol(argv[7]);

    h3vk2_sched *s = h3vk2_sched_create(nsteps, shift, max_raw_t, min_raw_t, fss);
    if (!s) {
        fprintf(stderr, "sched create failed\n");
        return 2;
    }
    int nsig = 0;
    const float *sig = h3vk2_sched_sigmas(s, &nsig);
    float *ref_sig = load(dir, "sigmas.f32", (size_t)nsig);
    float *x0 = load(dir, "x0.f32", n);
    float *u = load(dir, "u.f32", n * (size_t)nsteps);
    float *ref_x = load(dir, "expect.f32", n);
    if (!ref_sig || !x0 || !u || !ref_x) {
        fprintf(stderr, "missing case tensors in %s\n", dir);
        h3vk2_sched_destroy(s);
        return 2;
    }

    int fail = compare("sigmas", sig, ref_sig, (size_t)nsig);
    if (sig[nsig - 1] != 0.f) {
        printf("  terminal sigma is not exactly 0 (%g)\n", (double)sig[nsig - 1]);
        fail = 1;
    }
    float *x = (float *)malloc(sizeof(float) * n);
    memcpy(x, x0, sizeof(float) * n);
    for (int i = 0; i < nsteps; i++)
        if (h3vk2_sched_step_u(s, x, u + (size_t)i * n, n, i) != 0) {
            printf("  step %d rejected\n", i);
            fail = 1;
        }
    fail |= compare("traj", x, ref_x, n);

    free(x);
    free(ref_sig);
    free(x0);
    free(u);
    free(ref_x);
    h3vk2_sched_destroy(s);
    printf("%s\n", fail ? "SCHED PARITY FAIL" : "SCHED PARITY PASS");
    return fail;
}
