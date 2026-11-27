/*
 * h3_conditioning_bridge_v2.c — Apply Semantic Bridge adapter + condition_proj
 * Pipeline:
 *   1. Load text embeddings [L, 5120] from qwen3vl encoder
 *   2. Semantic Bridge adapter: delta = MLP(text_emb) → text_emb + alpha * delta
 *   3. condition_proj: [L, 5120] @ [5376, 5120]^T + bias → [L, 5376]
 *   4. Save refined embeddings [L, 5376]
 *
 * Build: cl /O2 /std:c11 /openmp /Fe:build\h3_conditioning_bridge_v2.exe src\h3_conditioning_bridge_v2.c
 * Usage: build\h3_conditioning_bridge_v2.exe <weights_dir> <text_embeds_file> <output_file> [alpha]
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

#define HIDDEN   5376
#define TEXT_DIM 5120
#define BRIDGE_HIDDEN 512

/* ---- Math ---- */
static void linear_f16_to_f32(float *out, const uint16_t *xw, const uint16_t *xb, const float *x, int M, int N, int K) {
    int m;
    #pragma omp parallel for schedule(dynamic, 4)
    for (m = 0; m < M; m++) {
        const float *xm = x + (size_t)m * K;
        float *om = out + (size_t)m * N;
        for (int n = 0; n < N; n++) {
            const uint16_t *wn = xw + (size_t)n * K;
            float sum = 0;
            for (int k = 0; k < K; k++) {
                /* Decode F16 */
                uint16_t bits = wn[k];
                uint32_t sign = bits >> 15;
                uint32_t exp = (bits >> 10) & 0x1F;
                uint32_t mant = bits & 0x3FF;
                float w;
                if (exp == 0) w = (float)mant / 1024.0f * 6.1e-5f;
                else if (exp == 31) w = mant ? NAN : (sign ? -1e30f : 1e30f);
                else w = (float)(mant + 1024) / 1024.0f * powf(2.0f, (float)(exp - 15));
                if (sign) w = -w;
                sum += xm[k] * w;
            }
            om[n] = sum + (xb ? (float)xb[n] : 0); /* bias is F16 too - need to decode */
        }
    }
}

/* F16 decode helper */
/* fp16 -> fp32 by BIT LAYOUT, not arithmetic. The previous body multiplied by 6.1e-5f
 * instead of the exact 2^-14 (0.06% error on every subnormal), and mapped inf to +-1e30 -
 * then negated it a second time, so -inf came back as +1e30. Exhaustive audit vs IEEE over
 * all 65536 patterns: 63488/65536 correct, with all 2046 subnormals and both infinities
 * wrong. tests/test_f16_exhaustive.c reproduces it. */
static inline float f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h & 0x7C00u) >> 10;
    uint32_t mant = h & 0x03FFu;
    uint32_t f32;
    if (exp == 0) {
        if (mant == 0) f32 = sign;                       /* +-0 */
        else {                                           /* subnormal: renormalise */
            exp = 1;
            while (!(mant & 0x0400u)) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            f32 = sign | ((exp + 127u - 15u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f32 = sign | 0x7F800000u | (mant << 13);         /* inf or NaN, preserved */
    } else {
        f32 = sign | ((exp + 127u - 15u) << 23) | (mant << 13);
    }
    float r; memcpy(&r, &f32, 4); return r;
}

static void linear_f16_v2(float *out, const uint16_t *xw, const float *xb, const float *x, int M, int N, int K) {
    int m, n, k;
    #pragma omp parallel for schedule(dynamic, 4)
    for (m = 0; m < M; m++) {
        const float *xm = x + (size_t)m * K;
        float *om = out + (size_t)m * N;
        for (n = 0; n < N; n++) {
            const uint16_t *wn = xw + (size_t)n * K;
            float sum = 0;
            for (k = 0; k < K; k++) {
                sum += xm[k] * f16_to_f32(wn[k]);
            }
            om[n] = sum + (xb ? xb[n] : 0);
        }
    }
}

static void silu(float *x, int n) {
    for (int i = 0; i < n; i++)
        x[i] = x[i] / (1.0f + expf(-x[i]));
}

/* ---- Weight loading ---- */
static uint16_t *load_f16_weight(const char *dir, const char *name, int expected_size) {
    char path[1024];
    snprintf(path, 1024, "%s/%s", dir, name);
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "FAIL: %s\n", path); return NULL; }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz != expected_size * 2) {
        fprintf(stderr, "  %s: expected %d F16 values, got %ld bytes\n", name, expected_size, sz);
        fclose(f);
        return NULL;
    }
    uint16_t *buf = malloc(sz);
    fread(buf, 1, sz, f);
    fclose(f);
    return buf;
}

static float *load_f32_weight(const char *dir, const char *name, int expected_size) {
    char path[1024];
    snprintf(path, 1024, "%s/%s", dir, name);
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "FAIL: %s\n", path); return NULL; }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz != expected_size * 4) {
        fprintf(stderr, "  %s: expected %d floats, got %ld bytes\n", name, expected_size, sz);
        fclose(f);
        return NULL;
    }
    float *buf = malloc(sz);
    fread(buf, 1, sz, f);
    fclose(f);
    return buf;
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: %s <weights_dir> <text_embeds_file> <output_file> [alpha] [bridge_dir]\n", argv[0]);
        return 1;
    }
    const char *weights_dir = argv[1];
    const char *embeds_file = argv[2];
    const char *output_file = argv[3];
    float alpha = 0.10f;
    if (argc > 4) alpha = atof(argv[4]);
    const char *bridge_dir = (argc > 5) ? argv[5] : NULL;

    /* Load text embeddings */
    FILE *f = fopen(embeds_file, "rb");
    if (!f) { fprintf(stderr, "Cannot open %s\n", embeds_file); return 1; }
    int hdr[2];
    fread(hdr, sizeof(int), 2, f);
    int seq = hdr[0], text_dim = hdr[1];
    fprintf(stderr, "Text embeddings: [%d, %d]\n", seq, text_dim);
    float *text_emb = malloc((size_t)seq * text_dim * sizeof(float));
    fread(text_emb, sizeof(float), seq * text_dim, f);
    fclose(f);

    /* Apply Semantic Bridge adapter if available */
    if (bridge_dir && alpha > 0.0f) {
        fprintf(stderr, "Loading Semantic Bridge adapter from %s (alpha=%.2f)...\n", bridge_dir, alpha);

        uint16_t *fc1_w = load_f16_weight(bridge_dir, "fc1.weight", BRIDGE_HIDDEN * TEXT_DIM);
        uint16_t *fc1_b = load_f16_weight(bridge_dir, "fc1.bias", BRIDGE_HIDDEN);
        uint16_t *fc2_w = load_f16_weight(bridge_dir, "fc2.weight", BRIDGE_HIDDEN * BRIDGE_HIDDEN);
        uint16_t *fc2_b = load_f16_weight(bridge_dir, "fc2.bias", BRIDGE_HIDDEN);
        uint16_t *fc3_w = load_f16_weight(bridge_dir, "fc3.weight", TEXT_DIM * BRIDGE_HIDDEN);
        uint16_t *fc3_b = load_f16_weight(bridge_dir, "fc3.bias", TEXT_DIM);

        if (fc1_w && fc1_b && fc2_w && fc2_b && fc3_w && fc3_b) {
            float *tmp1 = malloc((size_t)seq * BRIDGE_HIDDEN * sizeof(float));
            float *tmp2 = malloc((size_t)seq * BRIDGE_HIDDEN * sizeof(float));
            float *delta = malloc((size_t)seq * TEXT_DIM * sizeof(float));

            /* Decode biases to float */
            float *fc1_bf = malloc(BRIDGE_HIDDEN * sizeof(float));
            float *fc2_bf = malloc(BRIDGE_HIDDEN * sizeof(float));
            float *fc3_bf = malloc(TEXT_DIM * sizeof(float));
            for (int i = 0; i < BRIDGE_HIDDEN; i++) { fc1_bf[i] = f16_to_f32(fc1_b[i]); fc2_bf[i] = f16_to_f32(fc2_b[i]); }
            for (int i = 0; i < TEXT_DIM; i++) fc3_bf[i] = f16_to_f32(fc3_b[i]);

            /* fc1: [seq, 5120] × [512, 5120]^T → [seq, 512] */
            fprintf(stderr, "  Bridge fc1...\n");
            linear_f16_v2(tmp1, fc1_w, fc1_bf, text_emb, seq, BRIDGE_HIDDEN, TEXT_DIM);
            silu(tmp1, seq * BRIDGE_HIDDEN);

            /* fc2: [seq, 512] × [512, 512]^T → [seq, 512] */
            fprintf(stderr, "  Bridge fc2...\n");
            linear_f16_v2(tmp2, fc2_w, fc2_bf, tmp1, seq, BRIDGE_HIDDEN, BRIDGE_HIDDEN);
            silu(tmp2, seq * BRIDGE_HIDDEN);

            /* fc3: [seq, 512] × [5120, 512]^T → [seq, 5120] */
            fprintf(stderr, "  Bridge fc3...\n");
            linear_f16_v2(delta, fc3_w, fc3_bf, tmp2, seq, TEXT_DIM, BRIDGE_HIDDEN);

            /* Blend: text_emb = text_emb + alpha * delta */
            for (size_t i = 0; i < (size_t)seq * TEXT_DIM; i++)
                text_emb[i] += alpha * delta[i];

            fprintf(stderr, "  Semantic Bridge applied (alpha=%.2f)\n", alpha);

            free(tmp1); free(tmp2); free(delta);
            free(fc1_bf); free(fc2_bf); free(fc3_bf);
            free(fc1_w); free(fc1_b); free(fc2_w); free(fc2_b); free(fc3_w); free(fc3_b);
        } else {
            fprintf(stderr, "  WARNING: Missing bridge weights, skipping\n");
        }
    }

    /* Load condition_proj weights */
    float *cond_w = load_f32_weight(weights_dir, "condition_proj.weight.f32", HIDDEN * TEXT_DIM);
    float *cond_b = load_f32_weight(weights_dir, "condition_proj.bias.f32", HIDDEN);
    if (!cond_w || !cond_b) return 1;

    /* Apply condition_proj: [seq, 5120] → [seq, 5376] */
    fprintf(stderr, "Applying condition_proj...\n");
    float *hidden = calloc((size_t)seq * HIDDEN, sizeof(float));

    int m;
    #pragma omp parallel for schedule(dynamic, 4)
    for (m = 0; m < seq; m++) {
        const float *xm = text_emb + (size_t)m * TEXT_DIM;
        float *om = hidden + (size_t)m * HIDDEN;
        int n;
        for (n = 0; n < HIDDEN; n++) {
            const float *wn = cond_w + (size_t)n * TEXT_DIM;
            float sum = 0;
            for (int k = 0; k < TEXT_DIM; k++) sum += xm[k] * wn[k];
            om[n] = sum + cond_b[n];
        }
    }

    free(text_emb); free(cond_w); free(cond_b);

    /* Save refined embeddings */
    f = fopen(output_file, "wb");
    if (!f) { fprintf(stderr, "Cannot open %s\n", output_file); return 1; }
    int out_hdr[2] = {seq, HIDDEN};
    fwrite(out_hdr, sizeof(int), 2, f);
    fwrite(hidden, sizeof(float), seq * HIDDEN, f);
    fclose(f);
    fprintf(stderr, "Saved refined embeddings: %s [%d, %d]\n", output_file, seq, HIDDEN);

    free(hidden);
    return 0;
}
