/*
 * wubumm_revolver.c — WuBuMM Revolver diagnostic library (see header).
 * Self-contained C11, stdio+math only.
 */
#include "wubumm_revolver.h"
#include <stdio.h>
#include <math.h>
#include <stdarg.h>

static const char *g_suite = "(none)";
static long g_checks = 0;
static long g_passed = 0;
static long g_failed = 0;

void wrev_begin(const char *suite) {
    g_suite = suite ? suite : "(none)";
    g_checks = 0; g_passed = 0; g_failed = 0;
    printf("\n=== WuBuMM Revolver :: %s ===\n", g_suite);
}

void wrev_check(int cond, const char *name) {
    g_checks++;
    if (cond) { g_passed++; printf("  [PASS] %s\n", name); }
    else      { g_failed++; printf("  [FAIL] %s\n", name); }
}

void wrev_info(const char *fmt, ...) {
    va_list ap; va_start(ap, fmt);
    printf("  · ");
    vprintf(fmt, ap);
    printf("\n");
    va_end(ap);
}

static int is_finite_f(float v) {
    /* finite = not NaN and not +/-inf. Avoids math.h isfinite portability nits. */
    return !(v != v) && !(v > 1e30f) && !(v < -1e30f);
}

int wrev_is_finite(const float *a, long n) {
    for (long i = 0; i < n; i++) if (!is_finite_f(a[i])) return 0;
    return 1;
}

int wrev_all_zero(const float *a, long n) {
    for (long i = 0; i < n; i++) if (a[i] != 0.0f) return 0;
    return 1;
}

int wrev_collapsed(const float *a, long n, float rel_var_thresh) {
    if (n <= 1) return 0;
    double mean = 0; for (long i = 0; i < n; i++) mean += (double)a[i];
    mean /= (double)n;
    double var = 0; for (long i = 0; i < n; i++) {
        double d = (double)a[i] - mean; var += d * d;
    }
    var /= (double)n;
    double mag = (fabs(mean) + sqrt(var));
    if (mag < 1e-12) return 0;            /* truly zero handled by all_zero */
    return (sqrt(var) / mag) < (double)rel_var_thresh;
}

float wrev_maxabs(const float *a, const float *b, long n) {
    float md = 0;
    for (long i = 0; i < n; i++) {
        float d = fabsf(a[i] - b[i]);
        if (d > md) md = d;
    }
    return md;
}

float wrev_rms(const float *a, const float *b, long n) {
    double s = 0;
    for (long i = 0; i < n; i++) { double d = (double)a[i] - (double)b[i]; s += d * d; }
    return (float)sqrt(s / (double)(n > 0 ? n : 1));
}

float wrev_mean_abs(const float *a, long n) {
    double s = 0;
    for (long i = 0; i < n; i++) s += fabsf(a[i]);
    return (float)(s / (double)(n > 0 ? n : 1));
}

float wrev_self_maxabs(const float *a, long n) {
    float mx = 0;
    for (long i = 0; i < n; i++) { float v = fabsf(a[i]); if (v > mx) mx = v; }
    return mx;
}

int wrev_autodetect(const char *label, const float *a, long n,
                    float diff_tol, const float *ref) {
    int bad = 0;
    int finite = wrev_is_finite(a, n);
    int zero   = wrev_all_zero(a, n);
    int collapsed = wrev_collapsed(a, n, 1e-4f);
    float md = ref ? wrev_maxabs(a, ref, n) : 0.0f;

    printf("  [%s] n=%ld finite=%d all_zero=%d collapsed=%d",
           label, n, finite, zero, collapsed);
    if (ref) printf(" maxdiff=%.6g (tol %.2g)", md, diff_tol);
    printf("\n");
    if (!finite)   { wrev_info("  !! NON-FINITE values (NaN/Inf) -> FMA/div bug"); bad = 1; }
    if (zero)      { wrev_info("  !! ALL-ZERO output (dead kernel / BF16 zero-read false-PASS)"); bad = 1; }
    if (collapsed) { wrev_info("  !! COLLAPSED variance (silent dead output)"); bad = 1; }
    if (ref && md > diff_tol) { wrev_info("  !! DIFFERENTIAL mismatch vs scalar ref (stride/loop/sign)"); bad = 1; }
    return bad;
}

void wrev_print_array(const float *a, long n, int max) {
    int lim = (int)(n < (long)max ? n : (long)max);
    printf("    [");
    for (int i = 0; i < lim; i++) printf("%.5g ", a[i]);
    if (lim < n) printf("... ");
    printf("]\n");
}

int wrev_finish(void) {
    printf("--- %s: %ld checks, %ld passed, %ld FAILED ---\n",
           g_suite, g_checks, g_passed, g_failed);
    return g_failed > 0 ? 1 : 0;
}
