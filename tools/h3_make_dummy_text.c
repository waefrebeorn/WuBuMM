/* h3_make_dummy_text — write a synthetic text-embedding file for engine smoke tests.
 *
 *   ./build/h3_make_dummy_text.exe <out.f32> [seq] [dim] [seed]
 *
 * Format matches what wubumm_h3_engine expects: [int32 seq][int32 dim][f32 seq*dim].
 * The values are deterministic pseudo-noise, NOT an encoding of any prompt: this exists so the
 * sampler can be exercised end to end before a real text encoder is wired up. Every result produced
 * from such a file is a pipeline check, never a quality claim.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv)
{
    if (argc < 2) {
        fprintf(stderr, "usage: %s <out.f32> [seq] [dim] [seed]\n", argv[0]);
        return 2;
    }
    const char *out = argv[1];
    const int seq = (argc > 2) ? atoi(argv[2]) : 24;
    const int dim = (argc > 3) ? atoi(argv[3]) : 5376;
    const unsigned seed = (argc > 4) ? (unsigned)strtoul(argv[4], NULL, 10) : 7u;
    if (seq <= 0 || dim <= 0) return 2;

    FILE *f = fopen(out, "wb");
    if (!f) { perror(out); return 1; }
    fwrite(&seq, 4, 1, f);
    fwrite(&dim, 4, 1, f);

    uint32_t x = seed * 1664525u + 1013904223u;
    float *row = malloc((size_t)dim * sizeof(float));
    if (!row) { fclose(f); return 1; }
    for (int i = 0; i < seq; i++) {
        double ss = 0.0;
        for (int j = 0; j < dim; j++) {
            x = x * 1664525u + 1013904223u;
            const float u = (float)((x >> 8) & 0xFFFFFF) / 16777216.0f;   /* [0,1) */
            row[j] = (u - 0.5f) * 2.0f;
            ss += (double)row[j] * row[j];
        }
        /* unit-norm rows: text embeddings are normalised, and a stray scale would show up as a
         * mysterious logit shift rather than as the pipeline bug it is. */
        const float inv = (float)(1.0 / sqrt(ss / (double)dim + 1e-12));
        for (int j = 0; j < dim; j++) row[j] *= inv;
        fwrite(row, sizeof(float), (size_t)dim, f);
    }
    fclose(f);
    free(row);
    printf("wrote %s: %d x %d\n", out, seq, dim);
    return 0;
}
