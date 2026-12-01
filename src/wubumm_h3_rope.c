/* wubumm_h3_rope.c — see wubumm_h3_rope.h for the reference and the two defects it fixes. */
#include "wubumm_h3_rope.h"

#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int wubumm_h3_rope_freqs(const double *positions, int seq, const float *inv_freq, int n_freq,
                         float *cos_out, float *sin_out)
{
    if (!positions || !inv_freq || !cos_out || !sin_out) return -1;
    if (seq <= 0 || n_freq <= 0) return -1;

    const int width = 3 * n_freq;
    for (int s = 0; s < seq; s++) {
        const double *p = positions + (size_t)s * 3;
        for (int axis = 0; axis < 3; axis++) {
            /* reference order: fp32 position, fp32 multiply, fp32 cos/sin */
            const float pos = (float)p[axis];
            for (int i = 0; i < n_freq; i++) {
                const size_t d = (size_t)s * width + (size_t)axis * n_freq + i;
                /* fp32 position x fp32 inv_freq, exactly as the reference multiplies; cosf is
                 * correctly rounded on glibc (measured identical to double-cos + round). */
                const float angle = pos * inv_freq[i];
                cos_out[d] = cosf(angle);
                sin_out[d] = sinf(angle);
            }
        }
    }
    return 0;
}

int wubumm_h3_rope_duplicate(const float *in, int seq, int width, float *out)
{
    if (!in || !out || seq <= 0 || width <= 0) return -1;
    const size_t full = (size_t)width * 2;
    for (int s = 0; s < seq; s++) {
        const float *src = in + (size_t)s * width;
        float *dst = out + (size_t)s * full;
        for (int d = 0; d < width; d++) {
            dst[d] = src[d];
            dst[width + d] = src[d];
        }
    }
    return 0;
}

int wubumm_h3_rope_load_positions(const char *path, double **out, int *seq)
{
    if (!path || !out || !seq) return -1;
    FILE *f = fopen(path, "r");
    if (!f) return -1;
    double *rows = NULL;
    int n = 0, cap = 0;
    char line[4096];
    while (fgets(line, sizeof(line), f)) {
        char *p = line;
        while (*p == ' ' || *p == '	') p++;
        if (*p == '#' || *p == '\n' || *p == '\r' || !*p) continue;
        double t = 0, h = 0, w = 0;
        if (sscanf(p, "%lf %lf %lf", &t, &h, &w) != 3) {
            fclose(f);
            free(rows);
            return -1;
        }
        if (n == cap) {
            int ncap = cap ? cap * 2 : 256;
            double *np = (double *)realloc(rows, (size_t)ncap * 3 * sizeof(double));
            if (!np) {
                fclose(f);
                free(rows);
                return -1;
            }
            rows = np;
            cap = ncap;
        }
        rows[n * 3 + 0] = t;
        rows[n * 3 + 1] = h;
        rows[n * 3 + 2] = w;
        n++;
    }
    fclose(f);
    if (n <= 0) {
        free(rows);
        return -1;
    }
    *out = rows;
    *seq = n;
    return 0;
}

int wubumm_h3_rope_load_inv_freq(const char *path, float *out, int cap)
{
    if (!path || !out || cap <= 0) return -1;
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return -1;
    }
    long size = ftell(f);
    if (size <= 0 || size % 4 != 0) {
        fclose(f);
        return -1;
    }
    int n = (int)(size / 4);
    if (n > cap) n = cap;
    rewind(f);
    size_t got = fread(out, sizeof(float), (size_t)n, f);
    fclose(f);
    return got == (size_t)n ? n : -1;
}

void wubumm_h3_rope_default_inv_freq(float *out, int n_freq)
{
    if (!out || n_freq <= 0) return;
    for (int i = 0; i < n_freq; i++) out[i] = 1.0f / powf(10000.0f, (float)i / (float)n_freq);
}
