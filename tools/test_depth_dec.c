/* Depth decoder parity harness: C11 wubumm_depth_dec vs Python reference.
 *
 * Reads (E:/WuBuMM/build/reference_outputs/):
 *   rvq_depth_ref_inputs.bin  [16 x 4096] F32
 *   rvq_depth_ref_hidden.bin  [16 x 4096] F32
 *   rvq_depth_ref_logits0.bin [16 x 1024] F32
 * Weights: reference_outputs/rvq_depth_decoder/*.bin
 *
 * Gates: hidden cosine >= 0.99, logits cosine >= 0.99.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "wubumm_depth_dec.h"

#define SEQ 16
#define HIDDEN 4096
#define VOCAB 1024

static float *load_bin(const char *path, long expect_floats) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "FAIL open %s\n", path); return NULL; }
    fseek(f, 0, SEEK_END);
    long bytes = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (bytes != (long)(expect_floats * sizeof(float))) {
        fprintf(stderr, "FAIL size %s: %ld vs expected %ld\n", path, bytes,
                (long)(expect_floats * sizeof(float)));
        fclose(f);
        return NULL;
    }
    float *buf = (float*)malloc(bytes);
    if (fread(buf, 1, bytes, f) != (size_t)bytes) { fclose(f); free(buf); return NULL; }
    fclose(f);
    return buf;
}

static double cosine(const float *a, const float *b, int n) {
    double dot = 0, na = 0, nb = 0;
    for (int i = 0; i < n; i++) {
        dot += (double)a[i] * b[i];
        na += (double)a[i] * a[i];
        nb += (double)b[i] * b[i];
    }
    if (na <= 1e-30 || nb <= 1e-30) return 0.0;
    return dot / (sqrt(na) * sqrt(nb));
}

int main(void) {
    const char *ref_dir = "E:/WuBuMM/build/reference_outputs";
    char path[1024];

    float *inputs = load_bin((snprintf(path, sizeof(path), "%s/rvq_depth_ref_inputs.bin", ref_dir), path), SEQ * HIDDEN);
    if (!inputs) return 1;
    float *ref_hidden = load_bin((snprintf(path, sizeof(path), "%s/rvq_depth_ref_hidden.bin", ref_dir), path), SEQ * HIDDEN);
    if (!ref_hidden) return 1;
    float *ref_logits = load_bin((snprintf(path, sizeof(path), "%s/rvq_depth_ref_logits0.bin", ref_dir), path), SEQ * VOCAB);
    if (!ref_logits) return 1;

    snprintf(path, sizeof(path), "%s/rvq_depth_decoder", ref_dir);
    wubumm_depth_dec_t *dec = wubumm_depth_dec_create(path);
    if (!dec) { fprintf(stderr, "FAIL create depth dec\n"); return 1; }

    float *out = (float*)malloc(SEQ * HIDDEN * sizeof(float));
    wubumm_depth_dec_forward(dec, inputs, out, SEQ);

    double cos_hidden = cosine(out, ref_hidden, SEQ * HIDDEN);

    /* logits via audio head 0 */
    float *logits = (float*)malloc(VOCAB * sizeof(float));
    float *logits_all = (float*)malloc(SEQ * VOCAB * sizeof(float));
    double cos_min = 1.0;
    for (int t = 0; t < SEQ; t++) {
        wubumm_depth_dec_logits(dec, out + t * HIDDEN, logits, 0);
        memcpy(logits_all + t * VOCAB, logits, VOCAB * sizeof(float));
    }
    double cos_logits = cosine(logits_all, ref_logits, SEQ * VOCAB);

    printf("depth_dec parity: cos(hidden)=%.6f cos(logits_cb0)=%.6f\n",
           cos_hidden, cos_logits);

    int pass = (cos_hidden >= 0.99) && (cos_logits >= 0.99);
    printf(pass ? "PASS: depth decoder matches Python reference\n"
                : "FAIL: depth decoder below cosine gate 0.99\n");

    free(inputs); free(ref_hidden); free(ref_logits);
    free(out); free(logits); free(logits_all);
    wubumm_depth_dec_destroy(dec);
    return pass ? 0 : 1;
}
