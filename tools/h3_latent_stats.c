/* h3_latent_stats — sanity report for a latent file written by wubumm_h3_engine.
 *
 *   ./build/h3_latent_stats.exe <latent.f32> [--dump-prefix P]
 *
 * Format: [int32 ch][int32 t][int32 h][int32 w][f32 ch*t*h*w].
 * Prints shape, min/max/mean/rms, the count of non-finite values, and a coarse histogram. A latent
 * that is NaN or has an rms of 1e6 is a broken run no matter how clean the log looked, so this is the
 * check that has to pass before any quality claim.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv)
{
    if (argc < 2) {
        fprintf(stderr, "usage: %s <latent.f32>\n", argv[0]);
        return 2;
    }
    FILE *f = fopen(argv[1], "rb");
    if (!f) { perror(argv[1]); return 1; }
    int hdr[4] = {0};
    if (fread(hdr, sizeof(int), 4, f) != 4) { fprintf(stderr, "short header\n"); return 1; }
    const long ch = hdr[0], t = hdr[1], h = hdr[2], w = hdr[3];
    if (ch <= 0 || t <= 0 || h <= 0 || w <= 0) { fprintf(stderr, "bad header %ld %ld %ld %ld\n", ch, t, h, w); return 1; }
    const size_t n = (size_t)ch * (size_t)t * (size_t)h * (size_t)w;
    float *buf = malloc(n * sizeof(float));
    if (!buf || fread(buf, sizeof(float), n, f) != n) { fprintf(stderr, "short body\n"); return 1; }
    fclose(f);

    double sum = 0.0, ss = 0.0;
    float mn = INFINITY, mx = -INFINITY;
    size_t nonfinite = 0, zeros = 0;
    for (size_t i = 0; i < n; i++) {
        const float v = buf[i];
        if (!isfinite(v)) { nonfinite++; continue; }
        if (v == 0.0f) zeros++;
        if (v < mn) mn = v;
        if (v > mx) mx = v;
        sum += v;
        ss += (double)v * v;
    }
    const double mean = sum / (double)n;
    const double rms = sqrt(ss / (double)n);
    printf("shape    %ld x %ld x %ld x %ld  (%zu values, %.1f KiB)\n", ch, t, h, w, n,
           (double)n * 4.0 / 1024.0);
    printf("min      %.6g\nmax      %.6g\nmean     %.6g\nrms      %.6g\n", mn, mx, mean, rms);
    printf("zeros    %zu (%.2f%%)\nnonfin   %zu\n", zeros, 100.0 * (double)zeros / (double)n,
           nonfinite);

    /* Coarse histogram of |v| decades, to catch a latent that is all one spike. */
    int dec[12] = {0};
    for (size_t i = 0; i < n; i++) {
        const float a = fabsf(buf[i]);
        if (!isfinite(a)) continue;
        int d = (a <= 0.0f) ? 0 : (int)floor(log10f(a)) + 1;
        if (d < 0) d = 0;
        if (d > 11) d = 11;
        dec[d]++;
    }
    printf("hist |v| ");
    for (int d = 0; d < 12; d++) printf("%d:%d ", d - 1, dec[d]);
    printf("\n");

    int bad = (nonfinite > 0) || (rms > 1e4) || (rms < 1e-6);
    printf("LATENT: %s\n", bad ? "FAIL" : "PASS");
    free(buf);
    return bad ? 1 : 0;
}
