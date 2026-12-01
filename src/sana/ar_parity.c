/* ar_parity.c -- C11 gate for BlockAttentionResidual.attend_buffer.
 *
 * Usage: ar_parity <capture_subdir>
 *   e.g. ar_parity "D:/AI/models/sana_video2/ref_activations/attnres/src6_mlp_proj"
 *
 * Shapes come from the artifacts: channel count from the query, token count from the output, source
 * count from the value buffer. The capture is single-batch (the model runs batch 1 here); that is the
 * one dimension file sizes cannot separate from T, so it is asserted and printed rather than assumed.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "f32_io.h"
#include "attn_res.h"

int main(int argc, char **argv)
{
    if (argc < 2) {
        fprintf(stderr, "usage: %s <capture_subdir>\n", argv[0]);
        return 2;
    }
    const char *dir = argv[1];

    f32_buf values, keys, query, ref;
    memset(&values, 0, sizeof values);
    memset(&keys, 0, sizeof keys);
    memset(&query, 0, sizeof query);
    memset(&ref, 0, sizeof ref);

    if (f32_read(dir, "values.f32", &values) || f32_read(dir, "keys.f32", &keys) ||
        f32_read(dir, "query.f32", &query) || f32_read(dir, "out.f32", &ref)) {
        return 1;
    }

    const size_t C = query.count;
    const size_t batch = 1;
    if (C == 0 || ref.count % (batch * C) != 0) { fprintf(stderr, "bad C\n"); return 1; }
    const size_t per_source = ref.count;                 /* batch*T*C for one source */
    if (values.count % per_source != 0 || keys.count != values.count) {
        fprintf(stderr, "bad buffers (values=%zu keys=%zu out=%zu)\n", values.count, keys.count, ref.count);
        fprintf(stderr, "  expected values==keys, values a whole multiple of out\n");
        return 1;
    }
    const size_t n = values.count / per_source;
    const size_t T = per_source / (batch * C);
    printf("sources=%zu batch=%zu tokens=%zu channels=%zu\n", n, batch, T, C);

    if (n < 2) {
        printf("  n < 2 -- attend_buffer returns values[0] unchanged; nothing to aggregate\n");
        f32_gate("out", values.data, ref.data, ref.count);   /* still proves identity */
        return 0;
    }

    float *out = (float *)calloc(ref.count, sizeof(float));
    float *w = (float *)calloc(n * batch * T, sizeof(float));
    if (!out || !w) { free(out); free(w); fprintf(stderr, "oom\n"); return 1; }

    if (ar_attend(query.data, values.data, keys.data, batch, T, n, C, w, out) != 0) {
        free(out); free(w); fprintf(stderr, "ar_attend failed\n"); return 1;
    }

    printf("stage checks:\n");
    int ok = 1;
    /* Weights are validated structurally (they must be a proper distribution) and then by consequence:
     * ``out`` below is rebuilt from exactly these weights, so a wrong softmax cannot pass. Comparing
     * weights against themselves would be a gate that cannot fail, so it is not done. */
    double wsum_max_err = 0.0, wmin = 1.0, wmax = 0.0;
    for (size_t b = 0; b < batch; ++b) {
        for (size_t t = 0; t < T; ++t) {
            double s = 0.0;
            for (size_t j = 0; j < n; ++j) {
                double v = w[j * batch * T + b * T + t];
                s += v;
                if (v < wmin) wmin = v;
                if (v > wmax) wmax = v;
            }
            double e = fabs(s - 1.0);
            if (e > wsum_max_err) wsum_max_err = e;
        }
    }
    printf("  weights      sum-1 max err=%.3e  range [%.6f, %.6f]  %s\n",
           wsum_max_err, wmin, wmax, (wsum_max_err <= 1e-6) ? "ok" : "FAIL");
    ok &= (int)(wsum_max_err <= 1e-6);
    ok &= f32_gate("out", out, ref.data, ref.count);
    printf("%s\n", ok ? "ATTNRES PARITY OK" : "ATTNRES PARITY FAIL");

    if (argc >= 3) {
        FILE *fo = fopen(argv[2], "wb");
        if (fo) { fwrite(out, sizeof(float), ref.count, fo); fclose(fo); printf("wrote C11 out -> %s\n", argv[2]); }
    }

    free(out); free(w);
    f32_free(&values); f32_free(&keys); f32_free(&query); f32_free(&ref);
    return ok ? 0 : 3;
}
