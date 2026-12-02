/* h3vk2_w35_parity.c — gate the C11 W3A8/W5A8 codec against comfy-kitchen's own output.
 *
 * Vectors come from tools/gen_w35_parity.py (comfy-kitchen 0.2.42, the library ComfyUI v0.47.0
 * ships). Two gates per bit width:
 *   1. the INT8 grid must match EXACTLY (bit planes + codebook + s_rel + rounding + clamp),
 *   2. the dequantised weights must match to float noise (cos, rel L2, max abs).
 */
#include "h3vk2_w35.h"
#include "wubumm_convrot.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t rd_u32(FILE *f) {
    uint8_t b[4];
    if (fread(b, 1, 4, f) != 4) return 0;
    return (uint32_t)b[0] | ((uint32_t)b[1] << 8) | ((uint32_t)b[2] << 16) | ((uint32_t)b[3] << 24);
}

static int run_file(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "W35 GATE: missing %s (run tools/gen_w35_parity.py)\n", path);
        return 2;
    }
    char magic[4];
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "W35P", 4) != 0) {
        fprintf(stderr, "W35 GATE: %s bad magic\n", path);
        fclose(f);
        return 2;
    }
    const int64_t n = (int64_t)rd_u32(f);
    const int64_t k = (int64_t)rd_u32(f);
    const int fb = (int)rd_u32(f); /* the width is what the vector says it is */
    const int64_t group = (int64_t)rd_u32(f);
    const int convrot = (int)rd_u32(f);
    const int cb_levels = (int)rd_u32(f);
    if (fb != 3 && fb != 4 && fb != 5 && fb != 6) {
        fprintf(stderr, "W35 GATE: %s declares unsupported width %d\n", path, fb);
        fclose(f);
        return 2;
    }
    const int bits = fb;
    const int64_t groups = k / group;
    const int64_t stride = h3w35_row_bytes(k, bits);

    uint8_t *qdata = malloc((size_t)(n * stride));
    uint8_t *s_rel = malloc((size_t)(n * groups));
    float *s_ch = malloc((size_t)n * sizeof(float));
    int8_t *ref_q8 = malloc((size_t)(n * k));
    float *cb = cb_levels ? malloc((size_t)cb_levels * sizeof(float)) : NULL;
    float *ref = malloc((size_t)(n * k) * sizeof(float));
    int8_t *got_q8 = malloc((size_t)(n * k));
    float *got = malloc((size_t)(n * k) * sizeof(float));
    if (!qdata || !s_rel || !s_ch || !ref_q8 || !ref || !got_q8 || !got || (cb_levels && !cb)) {
        fprintf(stderr, "W35 GATE: out of memory\n");
        return 2;
    }
    int bad = 0;
    bad |= fread(qdata, 1, (size_t)(n * stride), f) != (size_t)(n * stride);
    bad |= fread(s_rel, 1, (size_t)(n * groups), f) != (size_t)(n * groups);
    bad |= fread(s_ch, sizeof(float), (size_t)n, f) != (size_t)n;
    bad |= fread(ref_q8, 1, (size_t)(n * k), f) != (size_t)(n * k);
    if (cb_levels && fread(cb, sizeof(float), (size_t)cb_levels, f) != (size_t)cb_levels) bad = 1;
    bad |= fread(ref, sizeof(float), (size_t)(n * k), f) != (size_t)(n * k);
    fclose(f);
    if (bad) {
        fprintf(stderr, "W35 GATE: %s truncated\n", path);
        return 2;
    }

    h3w35_int8_grid(qdata, n, k, bits, group, s_rel, cb, cb_levels, got_q8);
    h3w35_dequant(qdata, n, k, bits, group, s_rel, s_ch, cb, cb_levels, convrot, got);

    int64_t q8_mismatch = 0, q8_nonzero = 0;
    int q8_worst = 0;
    for (int64_t i = 0; i < n * k; i++) {
        if (got_q8[i] != ref_q8[i]) {
            if (q8_mismatch == 0) q8_worst = (int)got_q8[i] - (int)ref_q8[i];
            ++q8_mismatch;
        }
        if (ref_q8[i] != 0) ++q8_nonzero;
    }

    double dot = 0.0, ng = 0.0, nr = 0.0, maxabs = 0.0, se = 0.0;
    for (int64_t i = 0; i < n * k; i++) {
        const double g = got[i], r = ref[i];
        dot += g * r;
        ng += g * g;
        nr += r * r;
        const double d = fabs(g - r);
        if (d > maxabs) maxabs = d;
        se += d * d;
    }
    const double cos = (ng > 0 && nr > 0) ? dot / (sqrt(ng) * sqrt(nr)) : 0.0;
    const double rel_l2 = sqrt(se) / (sqrt(nr) + 1e-30);

    const int ok_q8 = (q8_mismatch == 0);
    const int ok_f = (cos >= 0.999999) && (rel_l2 <= 1e-6);
    printf("W35 GATE bits=%d  q8 %s (%lld/%lld mismatch%s%d)  cos %.9f  relL2 %.3e  maxabs %.3e  -> %s\n",
           bits, ok_q8 ? "EXACT" : "MISMATCH", (long long)q8_mismatch, (long long)(n * k),
           q8_mismatch ? " first delta " : "", q8_mismatch ? q8_worst : 0, cos, rel_l2, maxabs,
           (ok_q8 && ok_f) ? "PASS" : "FAIL");

    free(qdata); free(s_rel); free(s_ch); free(ref_q8); free(cb); free(ref); free(got_q8); free(got);
    return (ok_q8 && ok_f) ? 0 : 1;
}

int main(int argc, char **argv) {
    if (h3w35_selftest() != 0) return 1;
    if (wubumm_convrot_selftest() != 0) {
        fprintf(stderr, "W35 GATE: convrot selftest failed\n");
        return 1;
    }
    int rc = 0;
    if (argc > 1) {
        /* explicit vectors: build/w35_real_b3.bin ... (width read from each file's header) */
        for (int i = 1; i < argc; i++) {
            if (run_file(argv[i]) != 0) rc = 1;
        }
    } else {
        const int widths[4] = {3, 5, 4, 6};
        for (int i = 0; i < 4; i++) {
            char path[256];
            snprintf(path, sizeof(path), "build/w35_ref_b%d.bin", widths[i]);
            if (run_file(path) != 0) rc = 1;
        }
    }
    printf("W35 GATE: %s\n", rc ? "FAIL" : "ALL PASS");
    return rc;
}
