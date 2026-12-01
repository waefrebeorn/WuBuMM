/* test_dwd_parity.c -- gate for the C11 DWD head against the torch reference composition.
 *
 * Loads the synthetic weights, features and expected pixels written by gen_dwd_ref.py, runs
 * dwd_forward and dwd_color_decode, and reports rel_L2/cos. Pass: cos >= 0.999999 && rel_L2 <= 1e-6,
 * the same metric the engine's other parities use. Nothing is compared against a second C run.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "h3vk2_dwd.h"

#define MAXT 32

typedef struct {
    char   dir[512];
    char   name[MAXT][128];
    float *p[MAXT];
    int64_t n[MAXT];
    int    used;
} wstore;

static const float *wget(void *ctx, const char *name, int64_t *count) {
    wstore *s = (wstore *)ctx;
    for (int i = 0; i < s->used; i++)
        if (strcmp(s->name[i], name) == 0) { *count = s->n[i]; return s->p[i]; }
    char path[768];
    snprintf(path, sizeof path, "%s/%s.f32", s->dir, name);
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    float *buf = (float *)malloc((size_t)sz);
    if (!buf || fread(buf, 1, (size_t)sz, f) != (size_t)sz) { fclose(f); free(buf); return NULL; }
    fclose(f);
    if (s->used >= MAXT) { free(buf); return NULL; }
    snprintf(s->name[s->used], sizeof s->name[0], "%s", name);
    s->p[s->used] = buf;
    s->n[s->used] = sz / 4;
    *count = s->n[s->used];
    s->used++;
    return buf;
}

static float *read_f32(const char *path, int64_t *n) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); return NULL; }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    float *b = (float *)malloc((size_t)sz);
    if (!b) { fclose(f); return NULL; }
    if (fread(b, 1, (size_t)sz, f) != (size_t)sz) { fclose(f); free(b); return NULL; }
    fclose(f);
    *n = sz / 4;
    return b;
}

static int meta_int_opt(const char *json, const char *key, int dflt);

/* read "key": <int> from the manifest without a JSON dependency */
static int meta_int(const char *json, const char *key) {
    char pat[64];
    snprintf(pat, sizeof pat, "\"%s\":", key);
    const char *p = strstr(json, pat);
    if (!p) { fprintf(stderr, "manifest missing %s\n", key); exit(2); }
    return (int)strtol(p + strlen(pat), NULL, 10);
}

static int meta_int_opt(const char *json, const char *key, int dflt) {
    char pat[64];
    snprintf(pat, sizeof pat, "\"%s\":", key);
    const char *p = strstr(json, pat);
    return p ? (int)strtol(p + strlen(pat), NULL, 10) : dflt;
}

int main(int argc, char **argv) {
    const char *dir = argc > 1 ? argv[1]
                               : "C:/Users/eman5/AppData/Local/hermes/profiles/wubudesk/cache/scratch/dwd_ref";
    char mpath[768];
    snprintf(mpath, sizeof mpath, "%s/manifest.json", dir);
    FILE *mf = fopen(mpath, "rb");
    if (!mf) { fprintf(stderr, "cannot open manifest\n"); return 1; }
    static char json[65536];
    size_t jn = fread(json, 1, sizeof json - 1, mf);
    json[jn] = 0;
    fclose(mf);

    dwd_cfg cfg;
    dwd_cfg_defaults(&cfg);
    cfg.inner_dim = meta_int(json, "inner_dim");
    cfg.pixel_channels = meta_int(json, "pixel_channels");
    cfg.linear_head = 1;
    cfg.has_refiner = 1;
    cfg.proj_channels = meta_int(json, "proj_channels");
    cfg.channels = meta_int(json, "channels");
    cfg.num_res_blocks = meta_int(json, "num_res_blocks");
    cfg.refiner_patch = meta_int(json, "refiner_patch");
    cfg.patch[0] = meta_int(json, "t_patch");
    cfg.patch[1] = meta_int(json, "h_patch");
    cfg.patch[2] = meta_int(json, "w_patch");
    cfg.first_patch[0] = meta_int_opt(json, "first_t", 0);
    cfg.first_patch[1] = meta_int_opt(json, "first_h", 0);
    cfg.first_patch[2] = meta_int_opt(json, "first_w", 0);
    cfg.first_period = meta_int_opt(json, "first_period", 0);
    const int T = meta_int(json, "t"), H = meta_int(json, "h"), W = meta_int(json, "w");
    const int frames = meta_int(json, "frames");
    const int OH = meta_int(json, "height"), OW = meta_int(json, "width");

    wstore st;
    memset(&st, 0, sizeof st);
    snprintf(st.dir, sizeof st.dir, "%s", dir);

    h3vk2_dwd *d = NULL;
    if (dwd_init(&d, &cfg, wget, &st) != 0) { fprintf(stderr, "dwd_init failed\n"); return 1; }

    char p[768];
    int64_t fn = 0;
    snprintf(p, sizeof p, "%s/features.f32", dir);
    float *feat = read_f32(p, &fn);
    snprintf(p, sizeof p, "%s/expect_pixels.f32", dir);
    int64_t en = 0;
    float *expect = read_f32(p, &en);
    snprintf(p, sizeof p, "%s/expect_rgb.f32", dir);
    int64_t rn = 0;
    float *expect_rgb = read_f32(p, &rn);
    if (!feat || !expect || !expect_rgb) return 1;
    if (fn != (int64_t)T * H * W * cfg.inner_dim) { fprintf(stderr, "features size %lld\n", (long long)fn); return 1; }
    if (en != (int64_t)cfg.pixel_channels * frames * OH * OW) {
        fprintf(stderr, "expect size %lld, predicted %lld\n", (long long)en,
                (long long)cfg.pixel_channels * frames * OH * OW);
        return 1;
    }

    float *got = (float *)calloc((size_t)en, sizeof(float));
    if (!got || dwd_forward(d, feat, T, H, W, got) != 0) { fprintf(stderr, "dwd_forward failed\n"); return 1; }

    double num = 0, den = 0, dot = 0, na = 0, nb = 0, mx = 0;
    for (int64_t i = 0; i < en; i++) {
        const double a = got[i], b = expect[i];
        num += (a - b) * (a - b);
        den += b * b;
        dot += a * b;
        na += a * a;
        nb += b * b;
        if (fabs(a - b) > mx) mx = fabs(a - b);
    }
    const double rel = sqrt(num / den), cos = dot / sqrt(na * nb);
    printf("  pixels : rel_L2 %.3e  cos %.9f  max_abs %.3e  (|ref| %.3f)\n", rel, cos, mx, sqrt(nb));

    float *rgb = (float *)calloc((size_t)en, sizeof(float));
    dwd_color_decode(d, got, rgb, (size_t)en);
    num = den = dot = na = nb = mx = 0;
    for (int64_t i = 0; i < en; i++) {
        const double a = rgb[i], b = expect_rgb[i];
        num += (a - b) * (a - b);
        den += b * b;
        dot += a * b;
        na += a * a;
        nb += b * b;
        if (fabs(a - b) > mx) mx = fabs(a - b);
    }
    const double rel_c = sqrt(num / den), cos_c = dot / sqrt(na * nb);
    printf("  colour : rel_L2 %.3e  cos %.9f  max_abs %.3e\n", rel_c, cos_c, mx);

    const int ok = (rel <= 1e-6 && cos >= 0.999999 && rel_c <= 1e-6);
    printf("  DWD HEAD PARITY %s\n", ok ? "PASS" : "FAIL");

    free(rgb); free(got); free(feat); free(expect); free(expect_rgb);
    for (int i = 0; i < st.used; i++) free(st.p[i]);
    dwd_free(d);
    return ok ? 0 : 1;
}
