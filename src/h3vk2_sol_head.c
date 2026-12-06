/* h3vk2_sol_head.c — see h3vk2_sol_head.h. */
#include "h3vk2_sol_head.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sana/nn_ops.h"

#define SOL_PATCH 16
#define SOL_PATCH_T 4
#define SOL_TRIM 3
#define SOL_OUT_CH 3

int h3vk2_sol_head_frames(int t) {
    if (t <= 0) return 0;
    const int chunks = t / H3_SOL_BLOCK, tail = t % H3_SOL_BLOCK;
    int f = chunks * (1 + (H3_SOL_BLOCK - 1) * SOL_PATCH_T);
    if (tail) f += 1 + (tail - 1) * SOL_PATCH_T;
    return f;
}

/* LayerNorm with affine, as nn.LayerNorm does it (biased variance). */
static void layernorm_row(const float *x, const float *w, const float *b, int n, float eps, float *out) {
    double mean = 0.0;
    for (int i = 0; i < n; i++) mean += (double)x[i];
    mean /= (double)n;
    double var = 0.0;
    for (int i = 0; i < n; i++) {
        const double d = (double)x[i] - mean;
        var += d * d;
    }
    var /= (double)n;
    const double inv = 1.0 / sqrt(var + (double)eps);
    for (int i = 0; i < n; i++) out[i] = (float)(((double)x[i] - mean) * inv * (double)w[i] + (double)b[i]);
}

int h3vk2_sol_head_forward(const h3vk2_sol_head_cfg *c, const h3vk2_sol_head_w *w, const float *features,
                           float *out_pixels, int *out_frames) {
    if (!c || !w || !features || !out_pixels || !out_frames) return -1;
    if (c->dh != H3_SOL_HEAD_DIM || c->dim != c->heads * c->dh || c->nblocks <= 0) return -1;
    const int T = c->t, h = c->h, ww = c->w;
    const int H = h * c->eh, W = ww * c->ew;
    const int dim = c->dim;
    const int nb = (T + H3_SOL_BLOCK - 1) / H3_SOL_BLOCK;
    const int S = 5; /* NUM_REGISTER_TOKENS 4 + one zero class token */
    const int N = T * H * W;
    const int Ng = nb * S;
    const int exdim = dim * c->eh * c->ew;
    const int egrid = h * ww; /* source patches per latent frame */
    const int F = h3vk2_sol_head_frames(T);
    int rc = -1;

    float *exp_buf = (float *)malloc(sizeof(float) * (size_t)T * (size_t)egrid * (size_t)exdim);
    float *x = (float *)calloc((size_t)N * (size_t)dim, sizeof(float));
    float *g = (float *)calloc((size_t)Ng * (size_t)dim, sizeof(float));
    float *xk = (float *)calloc((size_t)N * (size_t)dim, sizeof(float));
    float *gk = (float *)calloc((size_t)Ng * (size_t)dim, sizeof(float));
    h3vk2_sol_rope *rope_even = NULL, *rope_odd = NULL;
    h3vk2_sol_rows *rows_even = NULL, *rows_odd = NULL;
    float *lin = NULL;
    if (!exp_buf || !x || !g || !xk || !gk) goto done;

    /* feature_expand then the (t,h,w,eh,ew,dim) -> (t, h*eh, w*ew, dim) reorder of forward() */
    linear(features, (size_t)T * (size_t)egrid, (size_t)c->in_ch, w->fe_w, w->fe_b, (size_t)exdim, exp_buf);
    for (int ti = 0; ti < T; ti++) {
        for (int hh = 0; hh < h; hh++) {
            for (int wx = 0; wx < ww; wx++) {
                const size_t src = (((size_t)ti * (size_t)h + (size_t)hh) * (size_t)ww + (size_t)wx) * (size_t)exdim;
                for (int a = 0; a < c->eh; a++) {
                    for (int b = 0; b < c->ew; b++) {
                        const size_t chan = (size_t)(a * c->ew + b) * (size_t)dim;
                        const int yy = hh * c->eh + a, xx = wx * c->ew + b;
                        const size_t dst = (((size_t)ti * (size_t)H + (size_t)yy) * (size_t)W + (size_t)xx) * (size_t)dim;
                        memcpy(x + dst, exp_buf + src + chan, sizeof(float) * (size_t)dim);
                    }
                }
            }
        }
    }

    if (getenv("DWD_FEAT_DEBUG")) {
        /* Energy metrics, not sums: the perturbation is a zero-mean pattern, so `sum` is cancellation-
         * dominated and can only show rounding noise. L2 and L1 both respond to a direction change. */
        const size_t nin = (size_t)T * (size_t)egrid * (size_t)c->in_ch;
        const size_t nx = (size_t)N * (size_t)dim;
        double l2in = 0, l1in = 0, l2x = 0, l1x = 0, l2e = 0;
        for (size_t i = 0; i < nin; i++) { double v = features[i]; l2in += v * v; l1in += (v < 0 ? -v : v); }
        for (size_t i = 0; i < nx; i++) { double v = x[i]; l2x += v * v; l1x += (v < 0 ? -v : v); }
        for (size_t i = 0; i < nin; i++) { double v = exp_buf[i]; l2e += v * v; }
        printf("[FEAT] in: sum2=%.3f l1=%.3f | exp: sum2=%.3f | x: sum2=%.3f l1=%.3f\n", l2in, l1in, l2e, l2x, l1x);
    }

    /* global tokens: the pretrained registers plus a zero class token, one set per native block */
    for (int blk = 0; blk < nb; blk++)
        for (int i = 0; i < S; i++) {
            float *dst = g + ((size_t)blk * (size_t)S + (size_t)i) * (size_t)dim;
            if (i < S - 1) memcpy(dst, w->registers + (size_t)i * (size_t)dim, sizeof(float) * (size_t)dim);
            /* i == S - 1 stays zero */
        }

    rope_even = h3vk2_sol_rope_create(T, H, W, 0, 0);
    rope_odd = h3vk2_sol_rope_create(T, H, W, H3_SOL_WINDOW / 2, 2);
    rows_even = h3vk2_sol_rows_create(1, T, H, W, S, 0, 0);
    rows_odd = h3vk2_sol_rows_create(1, T, H, W, S, H3_SOL_WINDOW / 2, 2);
    if (!rope_even || !rope_odd || !rows_even || !rows_odd) goto done;

    /* DWD_GEOM_DEBUG=1: how many keys does a window actually admit, and how many windows exist?
     * A window that admits only its own slot is the signature of per-token isolation (32 px mosaic). */
    if (getenv("DWD_GEOM_DEBUG")) {
        for (int wsel = 0; wsel < 2; wsel++) {
            const h3vk2_sol_rows *rr = wsel ? rows_odd : rows_even;
            const int klen = rr->L + 2 * rr->S;            long vtot = 0;
            for (int wv = 0; wv < rr->nwin; wv++)
                for (int i = 0; i < klen; i++) vtot += rr->key_valid[(size_t)wv * (size_t)klen + (size_t)i] ? 1 : 0;
            printf("[GEOM] %s: grid %dx%dx%d  nwin=%d  L=%d  S=%d  mean valid keys/window=%.1f  q_rows[0..3]=%d,%d,%d,%d\n",
                   wsel ? "shifted" : "even", rr->T, rr->H, rr->W, rr->nwin, rr->L, rr->S,
                   (double)vtot / (double)(rr->nwin ? rr->nwin : 1),
                   rr->q_rows[0], rr->q_rows[1], rr->q_rows[2], rr->q_rows[3]);
            if (getenv("DWD_GEOM_DUMP")) {
                /* A slot is a real token iff key_valid says so (q_rows stores the row index, and row 0 is a
                 * legitimate token, so 0 cannot be used as the masked marker). */
                const size_t kw = (size_t)(rr->L + 2 * rr->S);
                printf("[GEOM] %s tokens per window:", wsel ? "shifted" : "even");
                int tot = 0;
                for (int wv = 0; wv < rr->nwin; wv++) {
                    int c = 0;
                    for (int i = 0; i < rr->L; i++) if (rr->key_valid[(size_t)wv * kw + (size_t)i]) c++;
                    if (wv < 32) printf(" %d", c);
                    tot += c;
                }
                printf("   total=%d (should equal N=%d)\n", tot, rr->N);
                /* Coverage: every queued slot must be claimed by exactly one token, or some token reads a
                 * stale slot (garbage pixels) and another is overwritten. */
                {
                    int dup = 0, unused = 0;
                    unsigned char *seen = (unsigned char *)calloc((size_t)rr->nwin * (size_t)rr->L, 1);
                    if (seen) {
                        for (int r = 0; r < rr->N; r++) {
                            const int s = rr->output_rows[r];
                            if (s < 0 || s >= rr->nwin * rr->L) { dup++; continue; }
                            if (seen[s]) dup++;
                            seen[s] = 1;
                        }
                        for (int s = 0; s < rr->nwin * rr->L; s++) if (!seen[s]) unused++;
                        printf("[GEOM] %s output_rows: duplicates=%d unused_slots=%d (N=%d, nwin*L=%d)\n",
                               wsel ? "shifted" : "even", dup, unused, rr->N, rr->nwin * rr->L);
                        free(seen);
                    }
                }
            }
        }
    }

    for (int i = 0; i < c->nblocks; i++) {
        const int shifted = ((c->block_index_base + i) & 1) ? 1 : 0;
        if (h3vk2_sol_block_forward(&(h3vk2_sol_cfg){dim, c->heads, c->dh, c->ffn, c->eps}, &w->blocks[i], x, g,
                                    shifted ? rope_odd : rope_even, shifted ? rows_odd : rows_even, xk, gk,
                                    NULL) != 0)
            goto done;
        float *t1 = x;
        x = xk;
        xk = t1;
        t1 = g;
        g = gk;
        gk = t1;
    }

    /* final LayerNorm, then the pixel projections */
    for (int r = 0; r < N; r++)
        layernorm_row(x + (size_t)r * dim, w->norm_w, w->norm_b, dim, c->eps, x + (size_t)r * dim);

    /* DWD_SOL_DUMP=<path>: the refiner's post-LayerNorm token features, [T*H*W][dim].
     * The pixel projection below is a per-token linear, so any spatial coherence in the output has to
     * come from these features. If they are smooth and the picture is still a mosaic, the assembly is
     * at fault; if they are white, the eight Sol blocks are not mixing tokens. */
    {
        const char *dd = getenv("DWD_SOL_DUMP");
        if (dd) {
            FILE *fd = fopen(dd, "wb");
            if (fd) {
                fwrite(x, sizeof(float), (size_t)N * (size_t)dim, fd);
                fclose(fd);
                printf("[DWD] sol token features -> %s (%d x %d)\n", dd, N, dim);
            }
        }
    }

    const int out_f = SOL_OUT_CH * (SOL_PATCH_T - SOL_TRIM) * SOL_PATCH * SOL_PATCH; /* first: 768 */
    const int out_r = SOL_OUT_CH * SOL_PATCH_T * SOL_PATCH * SOL_PATCH;             /* rest:  3072 */
    /* The reference layout is view(..., OUT_CH, PATCH_T, PATCH, PATCH) -- two 16s of identical shape, so
     * which one is the image ROW is not decidable from the shapes. Our default assumes the 5th dim is py.
     * H3_DWD_PT_SWAP=1 reads each 16x16 patch transposed, which settles it empirically: the refiner's
     * token features are smoother along W (0.476) than along H (0.579), so the correct mapping must give
     * the image a SMALLER |d/dx| than |d/dy|. */
    static int s_pt_swap = -1;
    if (s_pt_swap < 0) s_pt_swap = getenv("H3_DWD_PT_SWAP") ? atoi(getenv("H3_DWD_PT_SWAP")) : 0;
    lin = (float *)malloc(sizeof(float) * (size_t)out_r * (size_t)H * (size_t)W);
    if (!lin) goto done;

    {
        const int chunks = T / H3_SOL_BLOCK, tail = T % H3_SOL_BLOCK;
        for (int ci = 0; ci <= chunks; ci++) {
            const int t_c = (ci < chunks) ? H3_SOL_BLOCK : tail;
            if (t_c <= 0) continue;
            const int f0 = ci * H3_SOL_BLOCK;
            /* every chunk starts a fresh frame run: 1 first-frame projection, then 4 per further latent */
            const int fstart = ci * (1 + (H3_SOL_BLOCK - 1) * SOL_PATCH_T);
            for (int lf = 0; lf < t_c; lf++) {
                const int ti = f0 + lf;
                const size_t row0 = (size_t)ti * (size_t)H * (size_t)W;
                if (lf == 0) {
                    linear(x + row0 * (size_t)dim, (size_t)(H * W), (size_t)dim, w->first_w, w->first_b,
                           (size_t)out_f, lin);
                    for (int yy = 0; yy < H; yy++)
                        for (int xx = 0; xx < W; xx++) {
                            const float *tok = lin + ((size_t)yy * (size_t)W + (size_t)xx) * (size_t)out_f;
                            for (int ch = 0; ch < SOL_OUT_CH; ch++)
                                for (int py = 0; py < SOL_PATCH; py++)
                                    for (int px = 0; px < SOL_PATCH; px++) {
                                        const int v = ((ch * 1) * SOL_PATCH + py) * SOL_PATCH + px;
                                        const size_t o = ((((size_t)fstart * SOL_OUT_CH + (size_t)ch) *
                                                               (size_t)(H * SOL_PATCH) +
                                                           (size_t)(yy * SOL_PATCH + py)) *
                                                              (size_t)(W * SOL_PATCH) +
                                                          (size_t)(xx * SOL_PATCH + px));
                                        out_pixels[o] = tok[v];
                                    }
                        }
                } else {
                    linear(x + row0 * (size_t)dim, (size_t)(H * W), (size_t)dim, w->proj_w, w->proj_b,
                           (size_t)out_r, lin);
                    for (int yy = 0; yy < H; yy++)
                        for (int xx = 0; xx < W; xx++) {
                            const float *tok = lin + ((size_t)yy * (size_t)W + (size_t)xx) * (size_t)out_r;
                            for (int k = 0; k < SOL_PATCH_T; k++) {
                                const int fo = fstart + 1 + (lf - 1) * SOL_PATCH_T + k;
                                for (int ch = 0; ch < SOL_OUT_CH; ch++)
                                    for (int py = 0; py < SOL_PATCH; py++)
                                        for (int px = 0; px < SOL_PATCH; px++) {
                                            const int v = s_pt_swap
                                                ? ((ch * SOL_PATCH_T + k) * SOL_PATCH + px) * SOL_PATCH + py
                                                : ((ch * SOL_PATCH_T + k) * SOL_PATCH + py) * SOL_PATCH + px;
                                            const size_t o = ((((size_t)fo * SOL_OUT_CH + (size_t)ch) *
                                                                   (size_t)(H * SOL_PATCH) +
                                                               (size_t)(yy * SOL_PATCH + py)) *
                                                                  (size_t)(W * SOL_PATCH) +
                                                              (size_t)(xx * SOL_PATCH + px));
                                            out_pixels[o] = tok[v];
                                        }
                            }
                        }
                }
            }
        }
    }

    *out_frames = F;
    rc = 0;
done:
    free(exp_buf);
    free(x);
    free(g);
    free(xk);
    free(gk);
    free(lin);
    h3vk2_sol_rope_destroy(rope_even);
    h3vk2_sol_rope_destroy(rope_odd);
    h3vk2_sol_rows_destroy(rows_even);
    h3vk2_sol_rows_destroy(rows_odd);
    return rc;
}
