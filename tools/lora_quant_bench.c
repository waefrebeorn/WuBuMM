/* lora_quant_bench.c - measure THREE storage schemes for LoRA A/B matrices.
 *
 * Context: the int8 base uses 255/256 levels (i8_levels, 200/200 tensors), so 4-bit storage of
 * the BASE destroys information. A LoRA is a low-rank correction applied once, so quantising the
 * DELTA is a bounded choice worth measuring. This tool reports the cosine of the actual delta
 * D = B*A (what the model multiplies against activations), not merely of the stored tensors.
 *
 *   fp4   : one E2M1 nibble per value, one fp32 scale per 32-value block   (4 bits/value)
 *   fp4hl : TWO E2M1 nibbles -- hi plane plus residual lo plane scaled 1/16 (8 bits/value)
 *           "hi/lo registers": twice the resolution of fp4, half the size of bf16
 *   i8    : symmetric int8 per 32-value block                              (8 bits/value)
 *
 * usage: lora_quant_bench.exe <lora.safetensors>
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "wubumm_safetensors.h"

#define BLK 32

static const float E2M1[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};

static int e2m1_quant(float x) {
    int sign = x < 0.0f;
    float a = fabsf(x), bd = fabsf(a - E2M1[0]);
    int best = 0;
    for (int i = 1; i < 8; i++) {
        float d = fabsf(a - E2M1[i]);
        if (d < bd) { bd = d; best = i; }
    }
    return best | (sign ? 8 : 0);
}

static float e2m1_dequant(int c) {
    float v = E2M1[c & 7];
    return (c & 8) ? -v : v;
}

typedef struct { double dot, n1, n2, mx; int64_t n; } stat_t;

static void acc(stat_t *s, const float *a, const float *b, int64_t n) {
    double dot = 0, n1 = 0, n2 = 0, mx = 0;
    for (int64_t i = 0; i < n; i++) {
        dot += (double)a[i] * b[i];
        n1 += (double)a[i] * a[i];
        n2 += (double)b[i] * b[i];
        double d = fabs((double)a[i] - b[i]);
        if (d > mx) mx = d;
    }
    s->dot += dot; s->n1 += n1; s->n2 += n2; s->n += n;
    if (mx > s->mx) s->mx = mx;
}

static double cos_of(const stat_t *s) {
    double d = s->n1 * s->n2;
    return (d > 0) ? s->dot / sqrt(d) : 1.0;
}

enum { MODE_FP4, MODE_HL, MODE_I8 };

static void recon_tensor(const float *w, int64_t n, float *rec, int mode) {
    for (int64_t b = 0; b * BLK < n; b++) {
        int64_t o = b * BLK, cnt = (n - o < BLK) ? (n - o) : BLK;
        float m = 0.0f;
        for (int64_t i = 0; i < cnt; i++) { float a = fabsf(w[o + i]); if (a > m) m = a; }
        if (m == 0.0f) { for (int64_t i = 0; i < cnt; i++) rec[o + i] = 0.0f; continue; }

        if (mode == MODE_I8) {
            float s = m / 127.0f;
            for (int64_t i = 0; i < cnt; i++) {
                float q = roundf(w[o + i] / s);
                if (q > 127.0f) q = 127.0f;
                if (q < -127.0f) q = -127.0f;
                rec[o + i] = q * s;
            }
        } else if (mode == MODE_FP4) {
            float s = m / 6.0f;
            for (int64_t i = 0; i < cnt; i++)
                rec[o + i] = e2m1_dequant(e2m1_quant(w[o + i] / s)) * s;
        } else {
            float s = m / 6.0f;
            for (int64_t i = 0; i < cnt; i++) {
                float x = w[o + i] / s;
                int hi = e2m1_quant(x);
                float r = x - e2m1_dequant(hi);
                int lo = e2m1_quant(r * 16.0f);
                rec[o + i] = (e2m1_dequant(hi) + e2m1_dequant(lo) / 16.0f) * s;
            }
        }
    }
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <lora.safetensors>\n", argv[0]); return 2; }
    wubumm_st_t *st = wubumm_st_open(argv[1]);
    if (!st) { fprintf(stderr, "cannot open %s\n", argv[1]); return 1; }

    static const char *MN[3] = {"fp4", "fp4hl", "i8"};
    stat_t tA[3], tB[3], tP[3];
    memset(tA, 0, sizeof(tA)); memset(tB, 0, sizeof(tB)); memset(tP, 0, sizeof(tP));
    double worst[3] = {1.0, 1.0, 1.0};
    char worstn[3][256];
    memset(worstn, 0, sizeof(worstn));
    int nA = 0, nB = 0;

    for (int mode = 0; mode < 3; mode++) {
        for (int t = 0; t < st->num_tensors; t++) {
            st_tensor_info_t *ti = &st->tensors[t];
            int isA = strstr(ti->name, "lora_A") != NULL;
            int isB = strstr(ti->name, "lora_B") != NULL;
            if (!isA && !isB) continue;

            int64_t n = 0;
            float *w = wubumm_st_get_f32(st, ti->name, &n);
            if (!w || n <= 0) continue;
            float *rec = (float *)malloc((size_t)n * sizeof(float));
            if (!rec) { free(w); continue; }
            recon_tensor(w, n, rec, mode);
            acc(isA ? &tA[mode] : &tB[mode], w, rec, n);
            double c = cos_of(isA ? &tA[mode] : &tB[mode]);
            if (c < worst[mode]) { worst[mode] = c; snprintf(worstn[mode], 256, "%s", ti->name); }
            if (mode == 0) { if (isA) nA++; else nB++; }

            if (isA) {
                char bn[300];
                snprintf(bn, sizeof(bn), "%s", ti->name);
                char *hit = strstr(bn, "lora_A");
                if (hit) memcpy(hit, "lora_B", 6);
                int64_t nb2 = 0;
                float *bw = wubumm_st_get_f32(st, bn, &nb2);
                int64_t r = ti->shape[0], in = (ti->ndim > 1) ? ti->shape[1] : 1;
                if (bw && r > 0 && (nb2 % r) == 0) {
                    int64_t out = nb2 / r;
                    float *recB = (float *)malloc((size_t)nb2 * sizeof(float));
                    if (recB) {
                        recon_tensor(bw, nb2, recB, mode);
                        for (int p = 0; p < 256; p++) {
                            int64_t i = (int64_t)((p * 7919 + 13) % out);
                            int64_t j = (int64_t)((p * 104729 + 7) % in);
                            double de = 0, dq = 0;
                            for (int64_t k = 0; k < r; k++) {
                                de += (double)bw[i * r + k] * w[(size_t)k * in + j];
                                dq += (double)recB[i * r + k] * rec[(size_t)k * in + j];
                            }
                            tP[mode].dot += de * dq;
                            tP[mode].n1 += de * de;
                            tP[mode].n2 += dq * dq;
                            tP[mode].n += 1;
                        }
                        free(recB);
                    }
                }
                free(bw);
            }
            free(rec);
            free(w);
        }
    }

    printf("LoRA: %s\n", argv[1]);
    printf("tensors: A=%d B=%d\n\n", nA, nB);
    printf("%-6s %9s %9s %13s %9s %s\n", "mode", "cosA", "cosB", "cos(delta)", "worst", "gate>=0.999");
    for (int m = 0; m < 3; m++) {
        double cd = cos_of(&tP[m]);
        printf("%-6s %9.6f %9.6f %13.6f %9.6f %s\n", MN[m], cos_of(&tA[m]), cos_of(&tB[m]),
               cd, worst[m], (cd >= 0.999) ? "PASS" : "FAIL");
    }
    printf("\nbits/value: fp4=4  fp4hl=8  i8=8   (bf16 source = 16)\n");
    for (int m = 0; m < 3; m++) printf("  worst %s tensor: %s\n", MN[m], worstn[m]);
    wubumm_st_close(st);
    return 0;
}
