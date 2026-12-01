/* xemb_parity.c -- first C11 parity gate for the SANA-Video 2.0 B-side.
 *
 * Computes the patch-embedding projection
 *     out[t][h] = sum_c x[t][c] * W[h][c] + b[h]
 * in C11 and compares against the PyTorch reference activations captured by
 * capture_ref_activations.py (which proved bit-exact for this projection: max_abs 0.0).
 *
 * Contract: this is a CORRECTNESS gate first. Accumulation is double -> cast to float, which is at
 * least as accurate as the reference's fp32 BLAS, so any mismatch means a real bug (layout, stride,
 * sign), not rounding. Never loosen the tolerance to make it pass.
 *
 * Usage: xemb_parity <bin_dir>
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

typedef struct {
    float  *data;
    size_t  count;
} f32_buf;

static int read_f32(const char *dir, const char *name, f32_buf *out)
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
        fprintf(stderr, "%s: bad size %ld\n", path, bytes);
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

int main(int argc, char **argv)
{
    if (argc < 2) {
        fprintf(stderr, "usage: %s <bin_dir>\n", argv[0]);
        return 2;
    }
    const char *dir = argv[1];

    f32_buf x, w, b, ref;
    memset(&x, 0, sizeof x); memset(&w, 0, sizeof w);
    memset(&b, 0, sizeof b); memset(&ref, 0, sizeof ref);

    if (read_f32(dir, "x_tokens.f32", &x) || read_f32(dir, "w_xemb.f32", &w) ||
        read_f32(dir, "b_xemb.f32", &b) || read_f32(dir, "ref_x_embedder.f32", &ref)) {
        return 1;
    }

    /* Shape cross-check: derive the grid from the file sizes instead of hardcoding it.
     * ref holds tokens*hidden, b holds hidden, x holds tokens*channels. */
    if (b.count == 0 || ref.count % b.count != 0) {
        fprintf(stderr, "bad shape: ref=%zu b=%zu\n", ref.count, b.count);
        return 1;
    }
    const size_t hidden   = b.count;
    const size_t tokens   = ref.count / hidden;
    if (tokens == 0 || x.count % tokens != 0) {
        fprintf(stderr, "bad shape: x=%zu tokens=%zu\n", x.count, tokens);
        return 1;
    }
    const size_t channels = x.count / tokens;
    if (w.count != hidden * channels) {
        fprintf(stderr, "weight %zu != hidden*channels %zu\n", w.count, hidden * channels);
        return 1;
    }
    printf("tokens=%zu channels=%zu hidden=%zu\n", tokens, channels, hidden);

    float *out = (float *)calloc(tokens * hidden, sizeof(float));
    if (!out) return 1;

    for (size_t t = 0; t < tokens; ++t) {
        const float *xt = x.data + t * channels;
        for (size_t h = 0; h < hidden; ++h) {
            const float *wh = w.data + h * channels;
            double acc = 0.0;
            for (size_t c = 0; c < channels; ++c) {
                acc += (double)xt[c] * (double)wh[c];
            }
            out[t * hidden + h] = (float)(acc + (double)b.data[h]);
        }
    }

    double dot = 0.0, n1 = 0.0, n2 = 0.0;
    double max_abs = 0.0, sum_abs = 0.0;
    size_t n = tokens * hidden;
    for (size_t i = 0; i < n; ++i) {
        double a = out[i], e = ref.data[i];
        double d = a - e;
        if (d < 0) d = -d;
        if (d > max_abs) max_abs = d;
        sum_abs += d;
        dot += a * e; n1 += a * a; n2 += e * e;
    }
    double cos = (n1 > 0.0 && n2 > 0.0) ? dot / (sqrt(n1) * sqrt(n2)) : 0.0;

    printf("cos=%.9f max_abs=%.3e mean_abs=%.3e\n", cos, max_abs, sum_abs / (double)n);
    printf("%s\n", (cos >= 0.999999 && max_abs <= 1e-5) ? "PARITY OK" : "PARITY FAIL");

    int rc = (cos >= 0.999999 && max_abs <= 1e-5) ? 0 : 3;
    free(out); free(x.data); free(w.data); free(b.data); free(ref.data);
    return rc;
}
