/* lora_fp4_pack.c - store a LoRA's A/B matrices as FP4 (E2M1) with per-block scales.
 *
 * Why here and not on the base weights:
 *   The int8 base was measured to use 255 of 256 levels (i8_levels, 200/200 tensors), so
 *   re-encoding it to 4 bits destroys information. A LoRA is different: it is a low-rank
 *   correction (rank 3..13 here) applied once, so quantising the *delta* is a bounded,
 *   measurable choice -- the base stays byte-exact.
 *
 * Scheme: blocks of 32 consecutive floats, one fp32 scale per block (scale = max|v|/6,
 *   6.0 being the largest E2M1 magnitude). Values snap to {0,.5,1,1.5,2,3,4,6} x sign.
 *
 * This tool prints the reconstruction fidelity AND a sampled fidelity of the actual delta
 *   D = B*A (which is what the model sees), so the loss is measured, not assumed.
 *
 * usage: lora_fp4_pack.exe <lora.safetensors> <out.bin>
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "wubumm_safetensors.h"

#define BLK 32

static const float E2M1[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};

/* nearest E2M1 code for already-scaled value; returns code index 0..7 (bit3=sign) */
static int e2m1_quant(float x) {
    int sign = x < 0.0f;
    float a = fabsf(x);
    int best = 0;
    float bd = fabsf(a - E2M1[0]);
    for (int i = 1; i < 8; i++) {
        float d = fabsf(a - E2M1[i]);
        if (d < bd) { bd = d; best = i; }
    }
    return best | (sign ? 8 : 0);
}

static float e2m1_dequant(int code) {
    float v = E2M1[code & 7];
    return (code & 8) ? -v : v;
}

typedef struct { double dot, n1, n2, maxerr; int64_t n; } stat_t;

/* quantise a whole tensor in place into packed nibbles, returning reconstructed copy */
static uint8_t *fp4_pack(const float *w, int64_t n, float *rec, float *scales, int64_t *nblocks) {
    int64_t nb = (n + BLK - 1) / BLK;
    uint8_t *packed = (uint8_t *)calloc((size_t)nb * (BLK / 2), 1);
    if (!packed) return NULL;
    for (int64_t b = 0; b < nb; b++) {
        int64_t o = b * BLK, cnt = (n - o < BLK) ? (n - o) : BLK;
        float m = 0.0f;
        for (int64_t i = 0; i < cnt; i++) { float a = fabsf(w[o + i]); if (a > m) m = a; }
        float s = (m > 0.0f) ? (m / 6.0f) : 1.0f;
        scales[b] = s;
        float inv = 1.0f / s;
        uint8_t *dst = packed + b * (BLK / 2);
        memset(dst, 0, BLK / 2);
        for (int64_t i = 0; i < cnt; i++) {
            int code = e2m1_quant(w[o + i] * inv);
            rec[o + i] = e2m1_dequant(code) * s;
            if (i & 1) dst[i >> 1] |= (uint8_t)((code & 0xF) << 4);
            else       dst[i >> 1] |= (uint8_t)(code & 0xF);
        }
    }
    *nblocks = nb;
    return packed;
}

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
    if (mx > s->maxerr) s->maxerr = mx;
}

static double cos_of(const stat_t *s) {
    double d = s->n1 * s->n2;
    return (d > 0) ? s->dot / sqrt(d) : 1.0;
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s <lora.safetensors> <out_fp4.bin>\n", argv[0]); return 2; }
    wubumm_st_t *st = wubumm_st_open(argv[1]);
    if (!st) { fprintf(stderr, "cannot open %s\n", argv[1]); return 1; }
    fprintf(stderr, "[lora] %d tensors\n", st->num_tensors);

    FILE *fo = fopen(argv[2], "wb");
    if (!fo) { fprintf(stderr, "cannot write %s\n", argv[2]); return 1; }
    uint32_t magic = 0x344C5046u; /* "FPL4" */
    uint32_t ver = 1, cnt = 0;
    fwrite(&magic, 4, 1, fo); fwrite(&ver, 4, 1, fo); fwrite(&cnt, 4, 1, fo);

    stat_t sA = {0}, sB = {0}, sProd = {0};
    int nA = 0, nB = 0, nbad = 0;
    double worst_cos = 1.0;
    char worst_name[256] = {0};
    uint16_t alphas[512]; int n_alphas = 0;

    for (int t = 0; t < st->num_tensors; t++) {
        st_tensor_info_t *ti = &st->tensors[t];
        if (!strstr(ti->name, "lora_A") && !strstr(ti->name, "lora_B") &&
            !strstr(ti->name, ".alpha")) continue;

        int64_t n = 0;
        float *w = wubumm_st_get_f32(st, ti->name, &n);
        if (!w || n <= 0) continue;

        if (strstr(ti->name, ".alpha")) {
            if (n_alphas < 512) alphas[n_alphas++] = (uint16_t)(int)(w[0]);
            free(w);
            continue;
        }

        float *rec = (float *)malloc((size_t)n * sizeof(float));
        float *scales = (float *)malloc((size_t)((n + BLK - 1) / BLK) * sizeof(float));
        int64_t nb = 0;
        uint8_t *packed = fp4_pack(w, n, rec, scales, &nb);
        if (!packed) { free(w); free(rec); free(scales); continue; }

        int64_t rows = ti->shape[0], cols = (ti->ndim > 1) ? ti->shape[1] : 1;
        /* header for this tensor */
        char nm[256]; memset(nm, 0, sizeof(nm)); snprintf(nm, sizeof(nm), "%s", ti->name);
        fwrite(nm, 1, 256, fo);
        fwrite(&rows, 8, 1, fo); fwrite(&cols, 8, 1, fo);
        uint32_t nbu = (uint32_t)nb; fwrite(&nbu, 4, 1, fo);
        for (int64_t b = 0; b < nb; b++) {
            fwrite(&scales[b], 4, 1, fo);
            fwrite(packed + b * (BLK / 2), 1, BLK / 2, fo);
        }
        cnt++;

        stat_t *dst = strstr(ti->name, "lora_A") ? &sA : &sB;
        acc(dst, w, rec, n);
        if (strstr(ti->name, "lora_A")) nA++; else nB++;

        double c = cos_of(dst);
        if (c < worst_cos) { worst_cos = c; snprintf(worst_name, sizeof(worst_name), "%s", ti->name); }

        /* sampled fidelity of the real delta D = B*A. A is [r,in], B is [out,r]. */
        if (strstr(ti->name, "lora_A")) {
            char bn[300];
            snprintf(bn, sizeof(bn), "%s", ti->name);
            char *hit = strstr(bn, "lora_A");
            if (hit) { memcpy(hit, "lora_B", 6); }
            int64_t nb2 = 0;
            float *bw = wubumm_st_get_f32(st, bn, &nb2);
            /* B is [out, r]; A is [r, in] -> ntensors total = out*r, so it must divide by r */
            if (bw && rows > 0 && (nb2 % rows) == 0) {
                int64_t r = rows, in = cols, out = nb2 / r;
                /* reconstruct B too */
                float *recB = (float *)malloc((size_t)nb2 * sizeof(float));
                float *scB = (float *)malloc((size_t)((nb2 + BLK - 1) / BLK) * sizeof(float));
                int64_t nbB = 0;
                uint8_t *pkB = fp4_pack(bw, nb2, recB, scB, &nbB);
                if (pkB && recB) {
                    int NP = 512;
                    for (int p = 0; p < NP; p++) {
                        int64_t i = (int64_t)((p * 7919 + 13) % out);
                        int64_t j = (int64_t)((p * 104729 + 7) % in);
                        double de = 0, dq = 0;
                        for (int64_t k = 0; k < r; k++) {
                            de += (double)bw[i * r + k] * w[(size_t)k * in + j];
                            dq += (double)recB[i * r + k] * rec[(size_t)k * in + j];
                        }
                        sProd.dot += de * dq; sProd.n1 += de * de; sProd.n2 += dq * dq; sProd.n++;
                    }
                }
                free(pkB); free(recB); free(scB); free(bw);
            }
        }

        free(packed); free(rec); free(scales); free(w);
    }
    fseek(fo, 8, SEEK_SET);
    fwrite(&cnt, 4, 1, fo);
    fclose(fo);

    printf("SUMMARY tensors=%u  A=%d  B=%d  alpha=%d\n", cnt, nA, nB, n_alphas);
    printf("  A cos=%.6f  maxerr=%.6g\n", cos_of(&sA), sA.maxerr);
    printf("  B cos=%.6f  maxerr=%.6g\n", cos_of(&sB), sB.maxerr);
    printf("  DELTA D=B*A sampled cos=%.6f over %lld products\n", cos_of(&sProd), (long long)sProd.n);
    printf("  worst single tensor: cos=%.6f  (%s)\n", worst_cos, worst_name);
    printf("  GATE: %s (needs cos>=0.999 on the delta)\n",
           cos_of(&sProd) >= 0.999 ? "PASS" : "FAIL");
    wubumm_st_close(st);
    return 0;
}
