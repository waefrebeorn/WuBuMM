/* f32_io.h -- minimal raw little-endian fp32 reader shared by the SANA parity gates.
 *
 * Header-only on purpose: the gates must stay self-contained single translation units.
 * Refuses anything that is not a whole number of 4-byte elements, so a truncated export
 * fails loudly instead of silently shortening a tensor.
 */
#ifndef WUBU_SANA_F32_IO_H
#define WUBU_SANA_F32_IO_H

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Header-only helpers land in every TU that includes this file, so gate variants that a given gate
 * does not use would trip -Wunused-function. */
#if defined(__GNUC__)
#define F32_IO_UNUSED __attribute__((unused))
#else
#define F32_IO_UNUSED
#endif


typedef struct {
    float  *data;
    size_t  count;
} f32_buf;

F32_IO_UNUSED static int f32_read(const char *dir, const char *name, f32_buf *out)
{
    char path[1024];
    snprintf(path, sizeof(path), "%s/%s", dir, name);

    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "cannot open %s\n", path);
        return -1;
    }
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return -1; }
    long bytes = ftell(f);
    if (bytes <= 0 || (bytes % 4) != 0) {
        fprintf(stderr, "%s: bad size %ld (not a whole number of fp32)\n", path, bytes);
        fclose(f);
        return -1;
    }
    rewind(f);

    out->count = (size_t)bytes / 4u;
    out->data  = (float *)malloc((size_t)bytes);
    if (!out->data) { fclose(f); return -1; }

    size_t got = fread(out->data, 4u, out->count, f);
    fclose(f);
    if (got != out->count) {
        fprintf(stderr, "%s: short read %zu/%zu\n", path, got, out->count);
        free(out->data);
        out->data = NULL;
        return -1;
    }
    return 0;
}

F32_IO_UNUSED static void f32_free(f32_buf *b)
{
    free(b->data);
    b->data = NULL;
    b->count = 0;
}

typedef struct {
    double *data;
    size_t  count;
} f64_buf;

F32_IO_UNUSED static int f64_read(const char *dir, const char *name, f64_buf *out)
{
    char path[1024];
    snprintf(path, sizeof(path), "%s/%s", dir, name);

    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "cannot open %s\n", path);
        return -1;
    }
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return -1; }
    long bytes = ftell(f);
    if (bytes <= 0 || (bytes % 8) != 0) {
        fprintf(stderr, "%s: bad size %ld (not a whole number of fp64)\n", path, bytes);
        fclose(f);
        return -1;
    }
    rewind(f);

    out->count = (size_t)bytes / 8u;
    out->data  = (double *)malloc((size_t)bytes);
    if (!out->data) { fclose(f); return -1; }

    size_t got = fread(out->data, 8u, out->count, f);
    fclose(f);
    if (got != out->count) {
        fprintf(stderr, "%s: short read %zu/%zu\n", path, got, out->count);
        free(out->data);
        out->data = NULL;
        return -1;
    }
    return 0;
}

F32_IO_UNUSED static void f64_free(f64_buf *b)
{
    free(b->data);
    b->data = NULL;
    b->count = 0;
}

/* Cosine similarity + max abs error against a reference buffer. */
F32_IO_UNUSED static void f32_compare(const float *a, const float *e, size_t n,
                        double *cos_out, double *max_abs_out, double *mean_abs_out)
{
    double dot = 0.0, na = 0.0, ne = 0.0, max_abs = 0.0, sum_abs = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double x = a[i], y = e[i];
        double d = x - y;
        if (d < 0.0) d = -d;
        if (d > max_abs) max_abs = d;
        sum_abs += d;
        dot += x * y;
        na += x * x;
        ne += y * y;
    }
    *cos_out = (na > 0.0 && ne > 0.0) ? dot / (sqrt(na) * sqrt(ne)) : 0.0;
    *max_abs_out = max_abs;
    *mean_abs_out = (n > 0) ? sum_abs / (double)n : 0.0;
}

/* Scale-aware parity gate: absolute thresholds are meaningless across tensors whose magnitudes differ
 * by orders, so judge on cosine plus dimensionless relative L2. Prints one line and returns 1 on pass.
 * When this trips, adjudicate against a float64 recomputation -- never loosen the tolerance. */
F32_IO_UNUSED static int f32_gate(const char *label, const float *got, const float *ref, size_t n)
{
    double cos, max_abs, mean_abs;
    f32_compare(got, ref, n, &cos, &max_abs, &mean_abs);

    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double d = (double)got[i] - (double)ref[i];
        num += d * d;
        den += (double)ref[i] * (double)ref[i];
    }
    double rel_l2 = (den > 0.0) ? sqrt(num / den) : 0.0;
    int ok = (cos >= 0.999999 && rel_l2 <= 1e-6);

    printf("  %-12s cos=%.9f rel_L2=%.3e max_abs=%.3e  %s\n",
           label, cos, rel_l2, max_abs, ok ? "ok" : "FAIL");
    return ok;
}

/* Informational comparison: same metrics, no verdict. Used to show the fp32 reference's own distance
 * from float64 truth without letting that distance decide whether the port passes. */
F32_IO_UNUSED static void f32_info(const char *label, const float *got, const float *ref, size_t n)
{
    double cos, max_abs, mean_abs;
    f32_compare(got, ref, n, &cos, &max_abs, &mean_abs);
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double d = (double)got[i] - (double)ref[i];
        num += d * d;
        den += (double)ref[i] * (double)ref[i];
    }
    double rel_l2 = (den > 0.0) ? sqrt(num / den) : 0.0;
    printf("  %-12s cos=%.9f rel_L2=%.3e max_abs=%.3e  info\n", label, cos, rel_l2, max_abs);
}

/* Same gate, but the reference is float64 truth exported at capture time.
 *
 * A double-precision port compared against an fp32 reference measures the REFERENCE's rounding error.
 * Measured on Sana softmax attention: the fp32 reference sits 1.07e-06 rel_L2 from float64 truth while
 * the C11 port sits 2.00e-07 -- the 1e-6 line was unpassable by construction, and loosening it would
 * have hidden that fact instead of proving the port correct. Gate against an oracle at least as
 * accurate as the port. */
F32_IO_UNUSED static int f64_gate(const char *label, const float *got, const double *truth, size_t n)
{
    double dot = 0.0, ng = 0.0, nt = 0.0, max_abs = 0.0, num = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double x = (double)got[i], y = truth[i], d = x - y;
        if (d < 0.0) d = -d;
        if (d > max_abs) max_abs = d;
        dot += x * y;
        ng += x * x;
        nt += y * y;
        num += d * d;
    }
    double cos = (ng > 0.0 && nt > 0.0) ? dot / (sqrt(ng) * sqrt(nt)) : 0.0;
    double rel_l2 = (nt > 0.0) ? sqrt(num / nt) : 0.0;
    int ok = (cos >= 0.999999 && rel_l2 <= 1e-6);

    printf("  %-12s cos=%.9f rel_L2=%.3e max_abs=%.3e  %s (float64 oracle)\n",
           label, cos, rel_l2, max_abs, ok ? "ok" : "FAIL");
    return ok;
}

#endif /* WUBU_SANA_F32_IO_H */
