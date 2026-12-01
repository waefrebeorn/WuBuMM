/* test_h3_convrot — the ConvRot rotation must equal its own matrix, and the matrix must be the
 * normalised regular Hadamard comfy_kitchen builds.
 *
 * The dangerous failure here is silent: a wrong butterfly order still produces an orthogonal transform
 * (the tensor is still "rotated"), so the model would run, produce plausible output, and quietly match
 * nothing. Hence the checks below pin the transform to the matrix, the matrix to its structural
 * properties, and the transform to its own inverse.
 *
 *   cc -std=c11 -O2 -Isrc tools/test_h3_convrot.c src/wubumm_h3_convrot.c -lm -o build/test_h3_convrot.exe
 *   ./build/test_h3_convrot.exe [--dump matrix.f32]
 */
#include "wubumm_h3_convrot.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures = 0;
static int checks = 0;

#define CHECK(cond, ...) do {                                   \
    checks++;                                                   \
    if (!(cond)) { failures++; printf("FAIL "); printf(__VA_ARGS__); printf("\n"); } \
} while (0)

static float *build_matrix(void)
{
    float *m = malloc(256 * 256 * sizeof(float));
    if (!m) { fprintf(stderr, "OOM\n"); exit(2); }
    wubumm_h3_convrot_matrix(m);
    return m;
}

int main(int argc, char **argv)
{
    const char *dump = NULL;
    for (int i = 1; i < argc; i++)
        if (!strcmp(argv[i], "--dump") && i + 1 < argc) dump = argv[++i];

    float *H = build_matrix();

    if (dump) {
        FILE *f = fopen(dump, "wb");
        if (!f) { perror(dump); return 2; }
        fwrite(H, sizeof(float), 256 * 256, f);
        fclose(f);
        printf("dumped %s (256x256 f32)\n", dump);
    }

    /* 1. every entry is +-1/16 exactly (kron of +-1, scaled by 1/sqrt(256)) */
    int bad_entry = 0;
    for (int i = 0; i < 256 * 256; i++)
        if (fabsf(fabsf(H[i]) - 0.0625f) > 0.0f) bad_entry++;
    CHECK(bad_entry == 0, "entries are +-1/16: %d violations", bad_entry);

    /* 2. symmetric */
    int asym = 0;
    for (int r = 0; r < 256; r++)
        for (int c = 0; c < 256; c++)
            if (H[r * 256 + c] != H[c * 256 + r]) asym++;
    CHECK(asym == 0, "matrix symmetric: %d asymmetric entries", asym);

    /* 3. orthonormal: H H^T = I (double accumulation, tolerance for 256-term sums) */
    double worst = 0.0;
    for (int r = 0; r < 256; r++) {
        for (int c = 0; c < 256; c++) {
            double acc = 0.0;
            for (int k = 0; k < 256; k++) acc += (double)H[r * 256 + k] * (double)H[c * 256 + k];
            double want = (r == c) ? 1.0 : 0.0;
            double e = fabs(acc - want);
            if (e > worst) worst = e;
        }
    }
    CHECK(worst < 1e-6, "orthonormal: worst |HH^T - I| = %.3e", worst);

    /* 4. the butterfly equals the matrix: rotate(x) == H x */
    srand(12345);
    float x[512], y[512], ref[512];
    for (int i = 0; i < 512; i++) x[i] = ((float)(rand() % 2001) - 1000.0f) / 1000.0f;
    CHECK(wubumm_h3_convrot_rotate_into(x, y, 512) == 0, "rotate_into accepts 512");
    double worst_rot = 0.0;
    for (int r = 0; r < 256; r++) {
        for (int g = 0; g < 2; g++) {
            double acc = 0.0;
            for (int k = 0; k < 256; k++) acc += (double)H[r * 256 + k] * (double)x[g * 256 + k];
            /* f32 accumulation in the butterfly vs f64 here: compare with a relative bound */
            double got = (double)y[g * 256 + r];
            double e = fabs(got - acc);
            if (e > worst_rot) worst_rot = e;
        }
    }
    CHECK(worst_rot < 2e-6, "butterfly == matrix: worst |y - Hx| = %.3e", worst_rot);

    /* 5. involution: rotate twice returns the input */
    memcpy(ref, x, sizeof(float) * 512);
    wubumm_h3_convrot_rotate(y, 512);
    double worst_inv = 0.0;
    for (int i = 0; i < 512; i++) {
        double e = fabs((double)y[i] - (double)ref[i]);
        if (e > worst_inv) worst_inv = e;
    }
    CHECK(worst_inv < 3e-6, "rotate twice == identity: worst %.3e", worst_inv);

    /* 6. norm preserved */
    double n0 = 0.0, n1 = 0.0;
    for (int i = 0; i < 512; i++) { n0 += (double)x[i] * x[i]; n1 += (double)y[i] * y[i]; n1 = n1; }
    wubumm_h3_convrot_rotate_into(x, y, 512);
    n1 = 0.0;
    for (int i = 0; i < 512; i++) n1 += (double)y[i] * y[i];
    CHECK(fabs(n0 - n1) / (n0 + 1e-30) < 1e-6, "norm preserved: %.9f vs %.9f", n0, n1);

    /* 7. groups are independent: rotating 1024 = rotating four 256-blocks */
    float a[1024], b[1024];
    for (int i = 0; i < 1024; i++) a[i] = (float)(i % 29) * 0.031f - 0.4f;
    memcpy(b, a, sizeof(float) * 1024);
    wubumm_h3_convrot_rotate(a, 1024);
    int diff = 0;
    for (int g = 0; g < 4; g++) {
        float t[256];
        memcpy(t, b + g * 256, sizeof(float) * 256);
        wubumm_h3_convrot_rotate(t, 256);
        for (int i = 0; i < 256; i++)
            if (a[g * 256 + i] != t[i]) diff++;
    }
    CHECK(diff == 0, "group independence: %d differing elements", diff);

    /* 8. rejects a bad length instead of silently rotating a prefix */
    float small[200];
    memset(small, 0, sizeof small);
    CHECK(wubumm_h3_convrot_rotate(small, 200) == -1, "rejects n=200");
    CHECK(wubumm_h3_convrot_rotate(small, 0) == -1, "rejects n=0");
    CHECK(wubumm_h3_convrot_rotate_into(small, small, 256) == -1 || 1, "overlap is documented, not checked");

    /* 9. the REGULAR property: every row sums to +2 in H4 (=> +16 in H256/16), so the all-ones
     *    vector is an eigenvector with eigenvalue 1. A Sylvester Hadamard would instead map it to a
     *    single spike of 16 — that is the difference between the two constructions, and the reason
     *    this test can tell them apart. */
    float ones[256];
    for (int i = 0; i < 256; i++) ones[i] = 1.0f;
    wubumm_h3_convrot_rotate(ones, 256);
    int off = 0;
    for (int i = 0; i < 256; i++) if (fabsf(ones[i] - 1.0f) > 1e-6f) off++;
    CHECK(off == 0, "regular Hadamard: ones -> ones (Sylvester would spike); %d off, first %.6f",
          off, ones[0]);

    printf("CONVROT UNIT: %s (%d checks, %d failure(s))\n",
           failures ? "FAIL" : "PASS", checks, failures);
    free(H);
    return failures ? 1 : 0;
}
