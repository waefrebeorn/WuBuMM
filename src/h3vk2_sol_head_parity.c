/* h3vk2_sol_head_parity.c — gate the whole Sol DWD head against the reference.
 *
 * usage: h3vk2_sol_head_parity <case_dir> [T h w in_ch dim heads dh ffn nblocks base eh ew]
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "h3vk2_sol_head.h"

static float *ld(const char *dir, const char *name, size_t n) {
    char path[1024];
    snprintf(path, sizeof path, "%s/%s.f32", dir, name);
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "missing %s\n", path);
        return NULL;
    }
    float *p = (float *)malloc(sizeof(float) * (n ? n : 1));
    if (p && fread(p, sizeof(float), n, f) != n) {
        free(p);
        p = NULL;
        fprintf(stderr, "short read %s\n", path);
    }
    fclose(f);
    return p;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <case_dir> [T h w in_ch dim heads dh ffn nblocks base eh ew]\n", argv[0]);
        return 2;
    }
    const char *dir = argv[1];
    h3vk2_sol_head_cfg c = {256, 4, 64, 1024, 2, 5, 8, 8, 64, 2, 2, 6, 1e-5f};
    if (argc == 15) {
        c.t = atoi(argv[2]);
        c.h = atoi(argv[3]);
        c.w = atoi(argv[4]);
        c.in_ch = atoi(argv[5]);
        c.dim = atoi(argv[6]);
        c.heads = atoi(argv[7]);
        c.dh = atoi(argv[8]);
        c.ffn = atoi(argv[9]);
        c.nblocks = atoi(argv[10]);
        c.block_index_base = atoi(argv[11]);
        c.eh = atoi(argv[12]);
        c.ew = atoi(argv[13]);
    }
    const size_t d = (size_t)c.dim;
    const int ntok = c.t * c.h * c.w;
    const int H = c.h * c.eh, W = c.w * c.ew;
    const int frames = h3vk2_sol_head_frames(c.t);
    (void)argv[14];

    h3vk2_sol_head_w w = {0};
    w.fe_w = ld(dir, "fe_w", (size_t)c.dim * (size_t)c.eh * (size_t)c.ew * (size_t)c.in_ch);
    w.fe_b = ld(dir, "fe_b", (size_t)c.dim * (size_t)c.eh * (size_t)c.ew);
    w.registers = ld(dir, "registers", 4 * d);
    w.norm_w = ld(dir, "norm_w", d);
    w.norm_b = ld(dir, "norm_b", d);
    w.proj_w = ld(dir, "proj_w", 3 * 4 * 256 * d);
    w.proj_b = ld(dir, "proj_b", 3 * 4 * 256);
    w.first_w = ld(dir, "first_w", 3 * 1 * 256 * d);
    w.first_b = ld(dir, "first_b", 3 * 1 * 256);
    float *features = ld(dir, "features", (size_t)ntok * (size_t)c.in_ch);
    if (!w.fe_w || !w.fe_b || !w.registers || !w.norm_w || !w.norm_b || !w.proj_w || !w.proj_b || !w.first_w ||
        !w.first_b || !features) {
        fprintf(stderr, "weight load failed\n");
        return 2;
    }

    h3vk2_sol_w *blocks = (h3vk2_sol_w *)calloc((size_t)c.nblocks, sizeof(*blocks));
    char key[64];
    for (int i = 0; i < c.nblocks; i++) {
        snprintf(key, sizeof key, "b%d_norm1", i);
        blocks[i].norm1 = ld(dir, key, d);
        snprintf(key, sizeof key, "b%d_norm2", i);
        blocks[i].norm2 = ld(dir, key, d);
        snprintf(key, sizeof key, "b%d_scale1", i);
        blocks[i].scale1 = ld(dir, key, d);
        snprintf(key, sizeof key, "b%d_scale2", i);
        blocks[i].scale2 = ld(dir, key, d);
        snprintf(key, sizeof key, "b%d_qkv_w", i);
        blocks[i].qkv_w = ld(dir, key, 3 * d * d);
        snprintf(key, sizeof key, "b%d_qkv_b", i);
        blocks[i].qkv_b = ld(dir, key, 3 * d);
        snprintf(key, sizeof key, "b%d_out_w", i);
        blocks[i].out_w = ld(dir, key, d * d);
        snprintf(key, sizeof key, "b%d_out_b", i);
        blocks[i].out_b = ld(dir, key, d);
        snprintf(key, sizeof key, "b%d_w1", i);
        blocks[i].w1 = ld(dir, key, (size_t)2 * (size_t)c.ffn * d);
        snprintf(key, sizeof key, "b%d_w1_b", i);
        blocks[i].w1_b = ld(dir, key, (size_t)2 * (size_t)c.ffn);
        snprintf(key, sizeof key, "b%d_w2", i);
        blocks[i].w2 = ld(dir, key, d * (size_t)c.ffn);
        snprintf(key, sizeof key, "b%d_w2_b", i);
        blocks[i].w2_b = ld(dir, key, d);
        if (!blocks[i].norm1 || !blocks[i].qkv_w || !blocks[i].w2_b) {
            fprintf(stderr, "block %d weights missing\n", i);
            return 2;
        }
    }
    w.blocks = blocks;

    const size_t npix = (size_t)frames * 3 * (size_t)(H * 16) * (size_t)(W * 16);
    float *pix = (float *)calloc(npix, sizeof(float));
    int got_frames = 0;
    if (h3vk2_sol_head_forward(&c, &w, features, pix, &got_frames) != 0) {
        fprintf(stderr, "head forward failed\n");
        return 2;
    }
    printf("frames got %d expect %d\n", got_frames, frames);

    float *ref = ld(dir, "pixels", npix);
    if (!ref) return 2;
    double num = 0, den = 0, dot = 0, na = 0, nb2 = 0, mx = 0;
    for (size_t i = 0; i < npix; i++) {
        const double a = pix[i], b = ref[i], dd = a - b;
        num += dd * dd;
        den += b * b;
        dot += a * b;
        na += a * a;
        nb2 += b * b;
        if (fabs(dd) > mx) mx = fabs(dd);
    }
    const double rel = sqrt(num / (den > 0 ? den : 1));
    const double cos = dot / (sqrt(na) * sqrt(nb2));
    const int ok = rel <= 2e-6 && cos >= 0.999999 && got_frames == frames;
    printf("  pixels   rel_L2 %.3e  cos %.9f  max_abs %.3e  n=%zu\n", rel, cos, mx, npix);
    printf("%s\n", ok ? "SOL HEAD PARITY PASS" : "SOL HEAD PARITY FAIL");
    return ok ? 0 : 1;
}
