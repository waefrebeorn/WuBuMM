/* wubumm_fastmath.c -- see wubumm_fastmath.h for the contract. */
#include "wubumm_fastmath.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define F16_N   65536
#define BF16_N  65536
#define SIN_N   4096
#define EXP_N   1024
#define CACHE_MAGIC "WFM1"
#define CACHE_VER   1u

struct wfm_ctx {
    float *f16;      /* [F16_N] */
    float *bf16;     /* [BF16_N] */
    float *sint;     /* [SIN_N+1] guard entry makes interpolation branch-free */
    float *expt;     /* [EXP_N+1] */
    int    from_disk;
};

/* ── exact conversions (independent copies so this module stands alone) ── */

static float f16_val(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    uint32_t exp  = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x3FF;
    uint32_t f32;

    if (exp != 0 && exp != 31) {
        f32 = sign | ((exp + 112u) << 23) | (mant << 13);
    } else if (exp == 31) {
        f32 = sign | 0x7F800000u | (mant << 13);
    } else if (mant == 0) {
        f32 = sign;
    } else {
        int e = 0;
        while (!(mant & 0x400)) { mant <<= 1; e++; }
        mant &= 0x3FF;
        f32 = sign | ((uint32_t)(113 - e) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &f32, 4);
    return f;
}

static float bf16_val(uint16_t h) {
    uint32_t v = (uint32_t)h << 16;
    float f;
    memcpy(&f, &v, 4);
    return f;
}

/* ── table building ── */

static int build_tables(wfm_ctx *c) {
    c->f16  = (float *)malloc(sizeof(float) * F16_N);
    c->bf16 = (float *)malloc(sizeof(float) * BF16_N);
    c->sint = (float *)malloc(sizeof(float) * (SIN_N + 1));
    c->expt = (float *)malloc(sizeof(float) * (EXP_N + 1));
    if (!c->f16 || !c->bf16 || !c->sint || !c->expt) return -1;

    for (int i = 0; i < F16_N; i++)  c->f16[i]  = f16_val((uint16_t)i);
    for (int i = 0; i < BF16_N; i++) c->bf16[i] = bf16_val((uint16_t)i);
    for (int i = 0; i <= SIN_N; i++)
        c->sint[i] = sinf((float)i * (6.28318530717958647692f / (float)SIN_N));
    for (int i = 0; i <= EXP_N; i++)
        c->expt[i] = exp2f((float)i / (float)EXP_N);
    c->from_disk = 0;
    return 0;
}

/* ── disk cache: header + FNV-1a over the payload ── */

typedef struct {
    char     magic[4];
    uint32_t version;
    uint32_t nf16, nbf16, nsin, nexp;
    uint64_t fnv;
} cache_hdr;

static uint64_t fnv1a(const void *p, size_t n, uint64_t h) {
    const unsigned char *b = (const unsigned char *)p;
    for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 1099511628211ULL; }
    return h;
}

int wfm_cache_save(const wfm_ctx *c, const char *path) {
    if (!c || !path) return -1;
    cache_hdr h;
    memcpy(h.magic, CACHE_MAGIC, 4);
    h.version = CACHE_VER;
    h.nf16 = F16_N; h.nbf16 = BF16_N; h.nsin = SIN_N + 1; h.nexp = EXP_N + 1;
    h.fnv = 1469598103934665603ULL;
    h.fnv = fnv1a(c->f16,  sizeof(float) * F16_N,        h.fnv);
    h.fnv = fnv1a(c->bf16, sizeof(float) * BF16_N,       h.fnv);
    h.fnv = fnv1a(c->sint, sizeof(float) * (SIN_N + 1),  h.fnv);
    h.fnv = fnv1a(c->expt, sizeof(float) * (EXP_N + 1),  h.fnv);

    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    int ok = fwrite(&h, sizeof h, 1, f) == 1
          && fwrite(c->f16,  sizeof(float) * F16_N,       1, f) == 1
          && fwrite(c->bf16, sizeof(float) * BF16_N,      1, f) == 1
          && fwrite(c->sint, sizeof(float) * (SIN_N + 1), 1, f) == 1
          && fwrite(c->expt, sizeof(float) * (EXP_N + 1), 1, f) == 1;
    fclose(f);
    return ok ? 0 : -1;
}

int wfm_cache_load(wfm_ctx *c, const char *path) {
    if (!c || !path) return -1;
    FILE *f = fopen(path, "rb");
    if (!f) return -1;

    cache_hdr h;
    if (fread(&h, sizeof h, 1, f) != 1) { fclose(f); return -1; }
    if (memcmp(h.magic, CACHE_MAGIC, 4) != 0 || h.version != CACHE_VER ||
        h.nf16 != F16_N || h.nbf16 != BF16_N ||
        h.nsin != SIN_N + 1 || h.nexp != EXP_N + 1) { fclose(f); return -1; }

    float *f16  = (float *)malloc(sizeof(float) * F16_N);
    float *bf16 = (float *)malloc(sizeof(float) * BF16_N);
    float *sint = (float *)malloc(sizeof(float) * (SIN_N + 1));
    float *expt = (float *)malloc(sizeof(float) * (EXP_N + 1));
    int ok = f16 && bf16 && sint && expt
          && fread(f16,  sizeof(float) * F16_N, 1, f) == 1
          && fread(bf16, sizeof(float) * BF16_N, 1, f) == 1
          && fread(sint, sizeof(float) * (SIN_N + 1), 1, f) == 1
          && fread(expt, sizeof(float) * (EXP_N + 1), 1, f) == 1;
    fclose(f);
    if (!ok) { free(f16); free(bf16); free(sint); free(expt); return -1; }

    uint64_t v = 1469598103934665603ULL;
    v = fnv1a(f16,  sizeof(float) * F16_N,       v);
    v = fnv1a(bf16, sizeof(float) * BF16_N,      v);
    v = fnv1a(sint, sizeof(float) * (SIN_N + 1), v);
    v = fnv1a(expt, sizeof(float) * (EXP_N + 1), v);
    if (v != h.fnv) { free(f16); free(bf16); free(sint); free(expt); return -1; }

    free(c->f16); free(c->bf16); free(c->sint); free(c->expt);
    c->f16 = f16; c->bf16 = bf16; c->sint = sint; c->expt = expt;
    c->from_disk = 1;
    return 0;
}

/* ── public ── */

wfm_ctx *wfm_create(const char *cache_path) {
    wfm_ctx *c = (wfm_ctx *)calloc(1, sizeof *c);
    if (!c) return NULL;
    if (build_tables(c) != 0) { wfm_destroy(c); return NULL; }
    if (cache_path && wfm_cache_load(c, cache_path) != 0)
        (void)wfm_cache_save(c, cache_path);   /* first run: write it once */
    return c;
}

void wfm_destroy(wfm_ctx *c) {
    if (!c) return;
    free(c->f16); free(c->bf16); free(c->sint); free(c->expt);
    free(c);
}

const float *wfm_f16_table(const wfm_ctx *c)  { return c ? c->f16  : NULL; }
const float *wfm_bf16_table(const wfm_ctx *c) { return c ? c->bf16 : NULL; }
int wfm_tables_from_disk(const wfm_ctx *c)    { return c ? c->from_disk : 0; }

#define TWO_PI 6.28318530717958647692f
#define SIN_SCALE (4096.0f / TWO_PI)

float wfm_sinf(wfm_ctx *c, float x) {
    float u = x * SIN_SCALE;
    u -= 4096.0f * floorf(u * (1.0f / 4096.0f));
    int i = (int)u;
    if (i >= SIN_N) i -= SIN_N;
    float fr = u - (float)i;
    return c->sint[i] + fr * (c->sint[i + 1] - c->sint[i]);
}

float wfm_cosf(wfm_ctx *c, float x) {
    return wfm_sinf(c, x + 1.57079632679489661923f);
}

float wfm_expf(wfm_ctx *c, float x) {
    if (x < -87.33655f) return 0.0f;
    if (x >  88.72284f) return INFINITY;
    float t = x * 1.44269504088896340736f;      /* log2(e) */
    float fl = floorf(t);
    float fr = t - fl;
    float u = fr * (float)EXP_N;
    int i = (int)u;
    if (i >= EXP_N) i = EXP_N - 1;
    float f01 = u - (float)i;
    float e2 = c->expt[i] + f01 * (c->expt[i + 1] - c->expt[i]);
    /* ldexpf() costs more than the whole table lookup (it was 12x SLOWER than
     * libm expf). Build the 2^n factor with bit tricks instead. */
    int n = (int)fl;
    uint32_t bits = (uint32_t)(n + 127) << 23;
    float scale;
    memcpy(&scale, &bits, 4);
    return e2 * scale;
}
