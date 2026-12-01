/* h3_rope_dump — build rotary tables from a position list, print them as text.
 *
 * spec (order-free, '#' comments):
 *   n_freq <n>                      number of frequencies per axis
 *   inv <f0> <f1> ...               n_freq fp32 values, exactly as the model's rope.inv_freq
 *   pos <t> <h> <w>                 one line per token, in packed-sequence order (float64)
 *   expand 1                        also emit the model's duplicated half-width table
 *
 * usage: h3_rope_dump SPEC.txt
 * prints: META <seq> <width> [<width*2>]
 *         COS <s> <v...>            width values
 *         SIN <s> <v...>
 *         COSX <s> <v...>           only with expand 1, width*2 values
 *         SINX <s> <v...>
 */
#include "../src/wubumm_h3_rope.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv)
{
    if (argc < 2) {
        fprintf(stderr, "usage: %s SPEC.txt\n", argv[0]);
        return 2;
    }
    FILE *f = fopen(argv[1], "r");
    if (!f) {
        perror("spec");
        return 2;
    }

    int n_freq = 0, expand = 0;
    float inv_freq[256];
    double *pos = NULL;
    int seq = 0, cap = 0;

    char line[4096];
    while (fgets(line, sizeof(line), f)) {
        char *p = line;
        while (*p == ' ' || *p == '\t') p++;
        if (*p == '#' || *p == '\n' || *p == '\r' || !*p) continue;
        if (!strncmp(p, "n_freq ", 7)) {
            n_freq = atoi(p + 7);
        } else if (!strncmp(p, "expand ", 7)) {
            expand = atoi(p + 7);
        } else if (!strncmp(p, "inv ", 4)) {
            char *q = p + 4;
            int n = 0;
            while (n < 256) {
                char *end = NULL;
                double v = strtod(q, &end);
                if (end == q) break;
                inv_freq[n++] = (float)v;
                q = end;
            }
        } else if (!strncmp(p, "pos ", 4)) {
            double t = 0, h = 0, w = 0;
            if (sscanf(p + 4, "%lf %lf %lf", &t, &h, &w) != 3) {
                fprintf(stderr, "bad pos line: %s", p);
                continue;
            }
            if (seq == cap) {
                cap = cap ? cap * 2 : 64;
                double *np = (double *)realloc(pos, (size_t)cap * 3 * sizeof(double));
                if (!np) {
                    fprintf(stderr, "oom\n");
                    return 3;
                }
                pos = np;
            }
            pos[seq * 3 + 0] = t;
            pos[seq * 3 + 1] = h;
            pos[seq * 3 + 2] = w;
            seq++;
        }
    }
    fclose(f);

    if (n_freq <= 0 || seq <= 0 || !pos) {
        fprintf(stderr, "spec needs n_freq > 0 and at least one pos row (n_freq=%d seq=%d)\n", n_freq, seq);
        free(pos);
        return 2;
    }

    const int width = 3 * n_freq;
    float *cos_half = (float *)malloc((size_t)seq * width * sizeof(float));
    float *sin_half = (float *)malloc((size_t)seq * width * sizeof(float));
    if (!cos_half || !sin_half) {
        fprintf(stderr, "oom\n");
        free(pos);
        free(cos_half);
        free(sin_half);
        return 3;
    }
    if (wubumm_h3_rope_freqs(pos, seq, inv_freq, n_freq, cos_half, sin_half) != 0) {
        fprintf(stderr, "rope_freqs failed\n");
        free(pos);
        free(cos_half);
        free(sin_half);
        return 1;
    }

    printf("META %d %d", seq, width);
    float *cos_full = NULL, *sin_full = NULL;
    if (expand) {
        cos_full = (float *)malloc((size_t)seq * width * 2 * sizeof(float));
        sin_full = (float *)malloc((size_t)seq * width * 2 * sizeof(float));
        if (!cos_full || !sin_full ||
            wubumm_h3_rope_duplicate(cos_half, seq, width, cos_full) != 0 ||
            wubumm_h3_rope_duplicate(sin_half, seq, width, sin_full) != 0) {
            fprintf(stderr, "expand failed\n");
            free(pos);
            free(cos_half);
            free(sin_half);
            free(cos_full);
            free(sin_full);
            return 1;
        }
        printf(" %d", width * 2);
    }
    printf("\n");

    for (int s = 0; s < seq; s++) {
        printf("COS %d", s);
        for (int d = 0; d < width; d++) printf(" %.9g", cos_half[(size_t)s * width + d]);
        printf("\n");
        printf("SIN %d", s);
        for (int d = 0; d < width; d++) printf(" %.9g", sin_half[(size_t)s * width + d]);
        printf("\n");
        if (expand) {
            printf("COSX %d", s);
            for (int d = 0; d < width * 2; d++) printf(" %.9g", cos_full[(size_t)s * width * 2 + d]);
            printf("\n");
            printf("SINX %d", s);
            for (int d = 0; d < width * 2; d++) printf(" %.9g", sin_full[(size_t)s * width * 2 + d]);
            printf("\n");
        }
    }

    free(pos);
    free(cos_half);
    free(sin_half);
    free(cos_full);
    free(sin_full);
    return 0;
}
