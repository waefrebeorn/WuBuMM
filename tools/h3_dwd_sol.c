/* h3_dwd_sol.c — SolH3DWDHead pixel decoding (LakonLab pi-H3) on Vulkan:
 * feature_expand (5376->8192) + expand 2x2 -> last 8 Sol blocks (abs 16..23)
 * -> split proj_out / first_frame_proj_out -> RGB affine decode. Reuses the
 * verified h3_sol_dec.c block machinery with the adapter's head weights.
 *
 * Input: DiT final-features file (raw f32 [T*h*w][5376], post-dwd_norm_out),
 *   T H W args = DiT token grid (Sol grid is 2H x 2W).
 * Output: [F][3][16*2H][16*2W] f32 in [0,1] (affine-decoded, unclamped), F = 17n+5 lattice.
 *
 * Usage: h3_dwd_sol <pi_h3_dwd_adapter.safetensors> <features.bin> <out.f32> T H W
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif
#include "wubumm_vk2.h"
#include "wubumm_safetensors.h"
#include "h3vk2_f16.h"

/* Geometry DERIVED from the checkpoint at load (hardcode-elimination skill):
 * DIM/FFH/LAYERS from tensor shapes; DH=64 + rope ratio 3/4 are architecture spec
 * from the released VAE config (printed every run). Names keep the old macro
 * spelling so call sites read checkpoint geometry unchanged. */
static int G_DIM, G_FFH, G_LAYERS;
static const char *G_PFX = "dwd_pixel_refiner.";   /* adapter head tensor prefix */
#define HD 64
#define ROT (HD * 3 / 4)
#define HEADS (G_DIM / HD)
#define DIM (G_DIM)
#define FFH (G_FFH)
#define LAYERS (G_LAYERS)
#define EPSF 1e-5f
static const float LAT_MEAN[24] = {0.858090341091156,-0.9606591463088989,1.0661640167236328,-0.5090325474739075,-0.2727581858634949,-1.3675414323806763,-0.2553254961967468,-0.26907554268836975,-0.5376840829849243,-0.0464097298681736,0.6657370328903198,0.19690127670764923,-0.5460608005523682,-0.4035342037677765,-0.23683024942874908,0.25928452610969543,-0.30133944749832153,0.211341992020607,-1.1206848621368408,0.3581933379173279,-0.04225143790245056,0.2604829967021942,0.22864092886447906,0.7056031823158264};
static const float LAT_STD[24] = {1.2223774194717407,1.2767263650894165,1.6831774711608887,1.7549455165863037,1.5636216402053833,2.194143533706665,0.9653137922286987,1.0569885969161987,0.841948926448822,0.7729952931404114,1.8955937623977661,0.946841835975647,0.7996809482574463,0.44988900423049927,0.7197399735450745,0.6936293244361877,2.961095094680786,2.7694199085235596,3.0496184825897217,2.1088054180145264,3.276226282119751,3.1627357006073,2.2816812992095947,2.6127843856811523};

static wubumm_vk_ctx_t *VK;
static wubumm_st_t *ST;
static int SH_RMS, SH_QKVPOST, SH_CAST, SH_ADDBIAS, SH_SWIGLU, SH_RESID, SH_SOFTMAX, SH_TRK16, SH_GEMMT16, SH_GATHER, SH_POSTQ, SH_LNORM, SH_EMBED24;

static void die(const char *m) { fprintf(stderr, "FATAL: %s\n", m); exit(1); }
static wubumm_vk_buf_t *mkbuf(size_t bytes) {
    wubumm_vk_buf_t *b = wubumm_vk_buf_create(VK, bytes, 0);
    if (!b) die("buf_create");
    return b;
}
static float *load_f32(const char *name, int64_t *out_n) {
    int64_t n = 0;
    float *p = wubumm_st_get_f32(ST, name, &n);
    if (!p) { fprintf(stderr, "FATAL: tensor %s not found\n", name); exit(1); }
    if (out_n) *out_n = n;
    return p;
}
static wubumm_vk_buf_t *up_f32(const char *name) {
    int64_t n = 0;
    float *p = load_f32(name, &n);
    wubumm_vk_buf_t *b = mkbuf((size_t)n * 4);
    wubumm_vk_buf_upload(VK, b, p, (size_t)n * 4);
    free(p);
    return b;
}
/* upload a [rows][cols] f32 weight as f16 (coopmat operand) */
static wubumm_vk_buf_t *up_f16(const char *name, int64_t elems) {
    int64_t n = 0;
    float *p = load_f32(name, &n);
    if (n != elems) { fprintf(stderr, "FATAL: %s elems %lld want %lld\n", name, (long long)n, (long long)elems); exit(1); }
    uint16_t *h = malloc((size_t)n * 2);
    for (int64_t i = 0; i < n; i++) h[i] = f2h(p[i]);
    free(p);
    wubumm_vk_buf_t *b = mkbuf((size_t)n * 2);
    wubumm_vk_buf_upload(VK, b, h, (size_t)n * 2);
    free(h);
    return b;
}
static void cast_f32_f16(wubumm_vk_buf_t *dst, wubumm_vk_buf_t *src, int64_t count) {
    uint32_t p[1] = {(uint32_t)count};
    wubumm_vk_buf_t *b[] = {src, dst};
    wubumm_vk_dispatch(VK, SH_CAST, b, 2, p, 1, (uint32_t)((count + 255) / 256), 1, 1);
}
static void gemm_cmat(wubumm_vk_buf_t *c, wubumm_vk_buf_t *a_h, wubumm_vk_buf_t *w_h, uint32_t M, uint32_t N, uint32_t K, const char *what) {
    int rc = wubumm_vk_gemm_coopmat_v6(VK, c, a_h, w_h, M, N, K);
    if (rc != 0) { fprintf(stderr, "FATAL: coopmat %s rc=%d (M=%u N=%u K=%u)\n", what, rc, M, N, K); exit(1); }
}
static void add_bias(wubumm_vk_buf_t *io, wubumm_vk_buf_t *bias, uint32_t total, uint32_t cols) {
    uint32_t p[] = {total, cols, 0, 0};
    wubumm_vk_buf_t *b[] = {io, bias, io};
    wubumm_vk_dispatch(VK, SH_ADDBIAS, b, 3, p, 4, (total + 255) / 256, 1, 1);
}
static void rmsnorm(wubumm_vk_buf_t *x, wubumm_vk_buf_t *w, wubumm_vk_buf_t *out, uint32_t rows, uint32_t dim) {
    uint32_t p[] = {rows, dim, 0};
    wubumm_vk_buf_t *b[] = {x, w, out};
    wubumm_vk_dispatch(VK, SH_RMS, b, 3, p, 3, rows, 1, 1);
}
static void scale_resid(wubumm_vk_buf_t *x, wubumm_vk_buf_t *scale, wubumm_vk_buf_t *tmp, uint32_t total, uint32_t hidden) {
    uint32_t p[] = {total, hidden, 0, 0};
    wubumm_vk_buf_t *b[] = {x, scale, tmp};
    wubumm_vk_dispatch(VK, SH_RESID, b, 3, p, 4, (total + 255) / 256, 1, 1);
}
static void dump_buf(const char *tag, wubumm_vk_buf_t *b, size_t bytes) {
    const char *pre = getenv("H3_SOL_DUMP");
    if (!pre) return;
    char path[1024];
    snprintf(path, sizeof path, "%s_%s.f32", pre, tag);
    float *h = malloc(bytes);
    wubumm_vk_buf_download(VK, b, h, bytes);
    FILE *f = fopen(path, "wb");
    if (f) { fwrite(h, 1, bytes, f); fclose(f); }
    free(h);
    fprintf(stderr, "[sol] dump %s\n", tag);
}

/* ---- window tables (per layer parity) ---- */
typedef struct {
    int nt, nh, nw, nW;
    int *gather;        /* [nW][1280] token idx or -1 (compacted valid first) */
    int *winValid;      /* [nW] valid window tokens */
    int *globTab;       /* [nW][10] global-token rows (into gkv rows) or -1 */
    int *globValid;     /* [nW] */
    wubumm_vk_buf_t *gather_b, *glob_b;
    wubumm_vk_buf_t *cos_b, *sin_b;
} WinTab;

static void build_rope(float *cos_t, float *sin_t, int T, int H, int W, int s, int st) {
    /* Sol _rope: window-local coords, inv_freq over 8 freqs/axis, angles tiled x2 -> 48 */
    for (int t = 0; t < T; t++)
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++) {
                int tok = (t * H + y) * W + x;
                double coords[3];
                coords[0] = ((double)((t + st) % 5) + 0.5) / 5.0 * 2.0 - 1.0;
                coords[1] = ((double)((y + s) % 16) + 0.5) / 16.0 * 2.0 - 1.0;
                coords[2] = ((double)((x + s) % 16) + 0.5) / 16.0 * 2.0 - 1.0;
                for (int half = 0; half < 2; half++)
                    for (int ax = 0; ax < 3; ax++)
                        for (int k = 0; k < 8; k++) {
                            double invf = pow(100.0, -(double)k / 8.0);
                            double ang = 2.0 * M_PI * coords[ax] * invf;
                            cos_t[tok * ROT + half * 24 + ax * 8 + k] = (float)cos(ang);
                            sin_t[tok * ROT + half * 24 + ax * 8 + k] = (float)sin(ang);
                        }
            }
}

static WinTab build_windows(int T, int H, int W, int parity) {
    WinTab wt;
    int s = parity ? 8 : 0, st = parity ? 2 : 0;
    int Tp = ((T + st + 4) / 5) * 5, Hp = ((H + s + 15) / 16) * 16, Wp = ((W + s + 15) / 16) * 16;
    wt.nt = Tp / 5; wt.nh = Hp / 16; wt.nw = Wp / 16;
    wt.nW = wt.nt * wt.nh * wt.nw;
    wt.gather = malloc(sizeof(int) * wt.nW * 1280);
    wt.winValid = calloc(wt.nW, sizeof(int));
    wt.globTab = malloc(sizeof(int) * wt.nW * 10);
    wt.globValid = calloc(wt.nW, sizeof(int));
    int seq = T * H * W;
    float *cost = malloc(sizeof(float) * seq * ROT), *sint = malloc(sizeof(float) * seq * ROT);
    build_rope(cost, sint, T, H, W, s, st);
    wt.cos_b = mkbuf((size_t)seq * ROT * 4);
    wt.sin_b = mkbuf((size_t)seq * ROT * 4);
    wubumm_vk_buf_upload(VK, wt.cos_b, cost, (size_t)seq * ROT * 4);
    wubumm_vk_buf_upload(VK, wt.sin_b, sint, (size_t)seq * ROT * 4);
    free(cost); free(sint);
    for (int wti = 0; wti < wt.nt; wti++)
        for (int wh = 0; wh < wt.nh; wh++)
            for (int ww = 0; ww < wt.nw; ww++) {
                int win = (wti * wt.nh + wh) * wt.nw + ww;
                int k = 0;
                for (int dt = 0; dt < 5; dt++)
                    for (int dy = 0; dy < 16; dy++)
                        for (int dx = 0; dx < 16; dx++) {
                            int t = wti * 5 + dt - st, y = wh * 16 + dy - s, x = ww * 16 + dx - s;
                            int *slot = &wt.gather[win * 1280];
                            if (t >= 0 && t < T && y >= 0 && y < H && x >= 0 && x < W)
                                slot[k++] = (t * H + y) * W + x;
                        }
                wt.winValid[win] = k;
                for (int i = k; i < 1280; i++) wt.gather[win * 1280 + i] = -1;
                int tw_lo = wti * 5 - st; if (tw_lo < 0) tw_lo = 0;
                int tw_hi = (wti + 1) * 5 - st - 1; if (tw_hi > T - 1) tw_hi = T - 1;
                int b0 = tw_lo / 5, b1 = tw_hi / 5;
                int *gt = &wt.globTab[win * 10];
                for (int j = 0; j < 5; j++) gt[j] = b0 * 5 + j;
                wt.globValid[win] = 5;
                if (b1 != b0) {
                    for (int j = 0; j < 5; j++) gt[5 + j] = b1 * 5 + j;
                    wt.globValid[win] = 10;
                } else
                    for (int j = 5; j < 10; j++) gt[j] = -1;
            }
    wt.gather_b = mkbuf(sizeof(int) * wt.nW * 1280);
    wubumm_vk_buf_upload(VK, wt.gather_b, wt.gather, sizeof(int) * wt.nW * 1280);
    wt.glob_b = mkbuf(sizeof(int) * wt.nW * 10);
    wubumm_vk_buf_upload(VK, wt.glob_b, wt.globTab, sizeof(int) * wt.nW * 10);
    return wt;
}

/* ---- globals ---- */
static int G_T, G_H, G_W, G_SEQ, G_PAD, G_NB, G_NB5, G_PADG, G_NW;
static wubumm_vk_buf_t *B_x, *B_g;              /* token residual streams [pad][2048] */
static wubumm_vk_buf_t *B_q, *B_k, *B_v, *B_gq, *B_gk, *B_gv;
static wubumm_vk_buf_t *B_cosG, *B_sinG;        /* ones/zeros [nb5][48] */
static wubumm_vk_buf_t *B_gatherTab[2];         /* per parity (in WinTab) -- accessed via WinTab */
static WinTab WT[2];

/* scratch (allocated once in main) */
static wubumm_vk_buf_t *S_xn, *S_qkv, *B_attno, *S_tmp, *S_acth, *S_acth8, *S_gate, *S_up, *S_ff2;
static wubumm_vk_buf_t *S_gn, *S_gqkv, *S_gattno, *S_gtmp, *S_gacth, *S_gacth8, *S_ggate, *S_gup, *S_gff2;
static wubumm_vk_buf_t *W_Qw, *W_Kw, *W_Vw, *W_Qh, *W_Kh, *W_Vh, *W_Vt, *W_sc, *W_pr, *W_ph, *W_outh;
static wubumm_vk_buf_t *G_Qw, *G_Kw, *G_Vw, *G_Qh, *G_Kh, *G_Vh, *G_Vt, *G_sc, *G_pr, *G_ph, *G_outh, *W_tab_dummy;

static void gather_dispatch(wubumm_vk_buf_t *in, wubumm_vk_buf_t *out, wubumm_vk_buf_t *tab,
                            uint32_t srcCols, uint32_t outStride, uint32_t rows, uint32_t headOff,
                            uint32_t outOff, uint32_t mode, uint32_t base, uint32_t colsOut, uint32_t tabOff,
                            uint32_t outHeadOff) {
    uint32_t p[10] = {srcCols, outStride, rows, headOff, outOff, mode, base, colsOut, tabOff, outHeadOff};
    wubumm_vk_buf_t *b[] = {in, out, tab};
    wubumm_vk_dispatch(VK, SH_GATHER, b, 3, p, 10, (rows * colsOut + 255) / 256, 1, 1);
}
static void softmax_rows(wubumm_vk_buf_t *sc, wubumm_vk_buf_t *pr, uint32_t stride, float scale, uint32_t rows, uint32_t valid) {
    union { float f; uint32_t u; } u; u.f = scale;
    uint32_t p[4] = {stride, u.u, rows, valid};
    wubumm_vk_buf_t *b[] = {sc, pr};
    wubumm_vk_dispatch(VK, SH_SOFTMAX, b, 2, p, 4, rows, 1, 1);
}
static void transpose16(wubumm_vk_buf_t *dst, wubumm_vk_buf_t *src, uint32_t N, uint32_t stride) {
    uint32_t p[3] = {HD, N, stride};
    wubumm_vk_buf_t *b[] = {src, dst};
    wubumm_vk_dispatch(VK, SH_TRK16, b, 2, p, 3, (HD + 15) / 16, (N + 15) / 16, 1);
}
static void gemm_tiled16(wubumm_vk_buf_t *c, wubumm_vk_buf_t *a_h, wubumm_vk_buf_t *w_h, uint32_t M, uint32_t N, uint32_t K) {
    uint32_t p[] = {M, N, K, 0, 0, 0};
    wubumm_vk_buf_t *b[] = {a_h, w_h, c};
    wubumm_vk_dispatch(VK, SH_GEMMT16, b, 3, p, 6, (N + 63) / 64, (M + 63) / 64, 1);
}

/* window attention for tokens: Q/K/V [seq][2048] -> attn_o [padSeq][2048] (only seq rows written) */
static void window_attention(WinTab *wt) {
    const int KW = 1408, QW = 1280;
    for (int win = 0; win < wt->nW; win++) {
        uint32_t validK = (uint32_t)(wt->winValid[win] + wt->globValid[win]);
        wubumm_vk_buf_zero(VK, W_Kw, (size_t)KW * HD * 4);
        wubumm_vk_buf_zero(VK, W_Vw, (size_t)KW * HD * 4);
        for (int h = 0; h < HEADS; h++) {
            uint32_t hoff = (uint32_t)h * HD;
            gather_dispatch(B_q, W_Qw, wt->gather_b, DIM, HD, QW, hoff, 0, 0, 0, HD, (uint32_t)win * QW, 0);
            gather_dispatch(B_k, W_Kw, wt->gather_b, DIM, HD, QW, hoff, 0, 0, 0, HD, (uint32_t)win * QW, 0);
            gather_dispatch(B_v, W_Vw, wt->gather_b, DIM, HD, QW, hoff, 0, 0, 0, HD, (uint32_t)win * QW, 0);
            gather_dispatch(B_gk, W_Kw, wt->glob_b, DIM, HD, 10, hoff, (uint32_t)wt->winValid[win], 0, 0, HD, (uint32_t)win * 10, 0);
            gather_dispatch(B_gv, W_Vw, wt->glob_b, DIM, HD, 10, hoff, (uint32_t)wt->winValid[win], 0, 0, HD, (uint32_t)win * 10, 0);
            cast_f32_f16(W_Qh, W_Qw, QW * HD);
            cast_f32_f16(W_Kh, W_Kw, KW * HD);
            cast_f32_f16(W_Vh, W_Vw, KW * HD);
            gemm_cmat(W_sc, W_Qh, W_Kh, QW, KW, HD, "win scores");
            if (getenv("H3_SOL_DUMP") && win == 0 && h == 0) {
                static int w0_done = 0;
                if (!w0_done) {
                    w0_done = 1;
                    dump_buf("w0_qw", W_Qw, (size_t)QW * HD * 4);
                    dump_buf("w0_kw", W_Kw, (size_t)KW * HD * 4);
                    dump_buf("w0_vw", W_Vw, (size_t)KW * HD * 4);
                    dump_buf("w0_sc", W_sc, (size_t)QW * KW * 4);
                }
            }
            softmax_rows(W_sc, W_pr, KW, 0.125f, QW, validK);
            if (getenv("H3_SOL_DUMP") && win == 0 && h == 0) {
                static int w0p_done = 0;
                if (!w0p_done) { w0p_done = 1; dump_buf("w0_pr", W_pr, (size_t)QW * KW * 4); }
            }
            transpose16(W_Vt, W_Vh, KW, KW);
            cast_f32_f16(W_ph, W_pr, QW * KW);
            gemm_cmat(W_outh, W_ph, W_Vt, QW, HD, KW, "win pv");
            gather_dispatch(W_outh, B_attno, wt->gather_b, DIM, DIM, QW, 0, 0, 2, 0, HD, (uint32_t)win * QW, hoff);
        }
    }
}

/* globals attention: Qg/Kg/Vg [nb5][2048], K/V tokens [seq][2048] -> gattno [gpad][2048] */
static void globals_attention(void) {
    int HW = G_H * G_W;
    for (int blk = 0; blk < G_NB; blk++) {
        int tb = G_T - blk * 5; if (tb > 5) tb = 5;
        uint32_t validTok = (uint32_t)(tb * HW);
        uint32_t Krows = validTok + 5;
        for (int h = 0; h < HEADS; h++) {
            uint32_t hoff = (uint32_t)h * HD;
            gather_dispatch(B_gq, G_Qw, W_tab_dummy, DIM, HD, 5, hoff, 0, 1, (uint32_t)blk * 5, HD, 0, 0);
            gather_dispatch(B_k, G_Kw, W_tab_dummy, DIM, HD, validTok, hoff, 0, 1, (uint32_t)blk * 5 * HW, HD, 0, 0);
            gather_dispatch(B_gk, G_Kw, W_tab_dummy, DIM, HD, 5, hoff, validTok, 1, (uint32_t)blk * 5, HD, 0, 0);
            gather_dispatch(B_v, G_Vw, W_tab_dummy, DIM, HD, validTok, hoff, 0, 1, (uint32_t)blk * 5 * HW, HD, 0, 0);
            gather_dispatch(B_gv, G_Vw, W_tab_dummy, DIM, HD, 5, hoff, validTok, 1, (uint32_t)blk * 5, HD, 0, 0);
            cast_f32_f16(G_Qh, G_Qw, 5 * HD);
            cast_f32_f16(G_Kh, G_Kw, (int64_t)Krows * HD);
            gemm_tiled16(G_sc, G_Qh, G_Kh, 5, Krows, HD);
            softmax_rows(G_sc, G_pr, Krows, 0.125f, 5, Krows);
            cast_f32_f16(G_Vh, G_Vw, (int64_t)Krows * HD);
            transpose16(G_Vt, G_Vh, Krows, Krows);
            cast_f32_f16(G_ph, G_pr, (int64_t)5 * Krows);
            gemm_tiled16(G_outh, G_ph, G_Vt, 5, HD, Krows);
            gather_dispatch(G_outh, S_gattno, W_tab_dummy, HD, DIM, 5, 0, (uint32_t)blk * 5, 1, 0, HD, 0, hoff);
        }
    }
}

/* ---- one transformer layer branch (tokens or globals share the op sequence) ---- */
typedef struct {
    wubumm_vk_buf_t *x, *xn, *qkv, *q, *k, *v, *attno, *tmp, *gate, *up, *ff2, *acth, *acth8;
    int rows, pad;
} Branch;

/* qkv stage is SEPARATED from attention: Sol's _layer computes q/k/v AND
 * qg/kg/vg before either attention (window attention consumes this layer's
 * globals K/V). Running token-attention before globals-qkv fed it the previous
 * layer's globals -- the stale-K bug caught by the w0_kw NaN compare. */
static void branch_qkv(Branch *br, wubumm_vk_buf_t *wn1,
                       wubumm_vk_buf_t *wqkv_h, wubumm_vk_buf_t *bqkv,
                       wubumm_vk_buf_t *cos_b, wubumm_vk_buf_t *sin_b) {
    rmsnorm(br->x, wn1, br->xn, br->rows, DIM);
    cast_f32_f16(br->acth, br->xn, (int64_t)br->pad * DIM);
    gemm_cmat(br->qkv, br->acth, wqkv_h, br->pad, 3 * DIM, DIM, "qkv");
    add_bias(br->qkv, bqkv, (uint32_t)br->rows * 3 * DIM, 3 * DIM);
    union { float f; uint32_t u; } e5; e5.f = EPSF;
    uint32_t pq[6] = {(uint32_t)br->rows, DIM, HEADS, HD, ROT, e5.u};
    wubumm_vk_buf_t *bq[] = {br->qkv, br->q, br->k, br->v, cos_b, sin_b};
    wubumm_vk_dispatch(VK, SH_QKVPOST, bq, 6, pq, 6, br->rows, HEADS, 1);
}

static void branch_attn_ff(Branch *br, WinTab *wt, int is_global,
                           wubumm_vk_buf_t *wn2,
                           wubumm_vk_buf_t *wout_h, wubumm_vk_buf_t *bout,
                           wubumm_vk_buf_t *s1, wubumm_vk_buf_t *s2,
                           wubumm_vk_buf_t *w1g_h, wubumm_vk_buf_t *bw1g,
                           wubumm_vk_buf_t *w1u_h, wubumm_vk_buf_t *bw1u,
                           wubumm_vk_buf_t *w2_h, wubumm_vk_buf_t *bw2) {
    if (is_global) {
        globals_attention();
    } else {
        static int l0_dumped = 0;
        if (getenv("H3_SOL_DUMP") && !l0_dumped) {
            l0_dumped = 1;
            dump_buf("l0_q", br->q, (size_t)br->rows * DIM * 4);
            dump_buf("l0_k", br->k, (size_t)br->rows * DIM * 4);
            dump_buf("l0_v", br->v, (size_t)br->rows * DIM * 4);
        }
        window_attention(wt);
        if (getenv("H3_SOL_DUMP") && l0_dumped == 1) { dump_buf("l0_attnout", br->attno, (size_t)br->rows * DIM * 4); l0_dumped = 2; }
    }
    cast_f32_f16(br->acth, br->attno, (int64_t)br->pad * DIM);
    gemm_cmat(br->tmp, br->acth, wout_h, br->pad, DIM, DIM, "out");
    add_bias(br->tmp, bout, (uint32_t)br->rows * DIM, DIM);
    scale_resid(br->x, s1, br->tmp, (uint32_t)br->rows * DIM, DIM);
    rmsnorm(br->x, wn2, br->xn, br->rows, DIM);
    cast_f32_f16(br->acth, br->xn, (int64_t)br->pad * DIM);
    gemm_cmat(br->gate, br->acth, w1g_h, br->pad, FFH, DIM, "ff gate");
    add_bias(br->gate, bw1g, (uint32_t)br->rows * FFH, FFH);
    gemm_cmat(br->up, br->acth, w1u_h, br->pad, FFH, DIM, "ff up");
    add_bias(br->up, bw1u, (uint32_t)br->rows * FFH, FFH);
    { uint32_t ps[] = {(uint32_t)br->rows * FFH, 0, 0, 0};
      wubumm_vk_buf_t *bs[] = {br->gate, br->up, br->ff2};
      wubumm_vk_dispatch(VK, SH_SWIGLU, bs, 3, ps, 4, (br->rows * FFH + 255) / 256, 1, 1); }
    cast_f32_f16(br->acth8, br->ff2, (int64_t)br->pad * FFH);
    gemm_cmat(br->tmp, br->acth8, w2_h, br->pad, DIM, FFH, "ff down");
    add_bias(br->tmp, bw2, (uint32_t)br->rows * DIM, DIM);
    scale_resid(br->x, s2, br->tmp, (uint32_t)br->rows * DIM, DIM);
}

static int resolve_shaders(void) {
    struct { const char *name; int *slot; } tbl[] = {
        {"h3_rmsnorm3_shader", &SH_RMS},
        {"h3_vae_qkv_post_shader", &SH_QKVPOST},
        {"h3_cast_f16_shader", &SH_CAST},
        {"add_bias_shader", &SH_ADDBIAS},
        {"swiglu_shader", &SH_SWIGLU},
        {"h3_residual_shader", &SH_RESID},
        {"h3_vae_softmax_rows_shader", &SH_SOFTMAX},
        {"h3_vae_transpose_k_f16_shader", &SH_TRK16},
        {"gemm_tiled_f16_shader", &SH_GEMMT16},
        {"h3_win_gather_shader", &SH_GATHER},
        {"h3_postquant_shader", &SH_POSTQ},
        {"h3_layernorm_shader", &SH_LNORM},
        {"h3_embed24_shader", &SH_EMBED24},
    };
    int bad = 0;
    for (size_t i = 0; i < sizeof tbl / sizeof tbl[0]; i++) {
        int id = wubumm_vk_shader_id(VK, tbl[i].name);
        if (id < 0) { fprintf(stderr, "SHADER %s NOT REGISTERED\n", tbl[i].name); bad = 1; continue; }
        *tbl[i].slot = id;
    }
    return bad ? -1 : 0;
}

static int probe_present(const char *name) {
    int64_t cnt = 0;
    float *p = wubumm_st_get_f32(ST, name, &cnt);
    if (p) free(p);
    return p != NULL;
}

int main(int argc, char **argv) {
    if (argc < 6) { fprintf(stderr, "usage: %s <adapter.safetensors> <features.bin> <out.f32> T H W\n", argv[0]); return 1; }
    const char *wpath = argv[1], *inpath = argv[2], *outpath = argv[3];
    G_T = atoi(argv[4]);
    int DIT_H = atoi(argv[5]), DIT_W = atoi(argv[6]);   /* DiT token grid */
    if (G_T <= 0 || DIT_H <= 0 || DIT_W <= 0) die("bad geometry");
    G_H = DIT_H * 2; G_W = DIT_W * 2;                    /* Sol token grid (feature_expand 2x2) */
    G_SEQ = G_T * G_H * G_W;
    G_PAD = (G_SEQ + 127) & ~127;
    G_NB = (G_T + 4) / 5;
    G_NB5 = G_NB * 5;
    G_PADG = (G_NB5 + 127) & ~127;

    ST = wubumm_st_open(wpath);
    if (!ST) die("open sol weights");
    VK = wubumm_vk2_create();
    if (!VK) die("vk create");
    if (resolve_shaders() != 0) die("shader resolution failed");

    /* Derive geometry from the checkpoint (printed every run). */
    { int64_t n = 0; char nm[256]; snprintf(nm, sizeof nm, "%sblocks.0.norm1.weight", G_PFX); float *t = load_f32(nm, &n); G_DIM = (int)n; free(t); }
    { int64_t n = 0; char nm[256]; snprintf(nm, sizeof nm, "%sblocks.0.ff.w2.weight", G_PFX); float *t = load_f32(nm, &n); G_FFH = (int)(n / G_DIM); free(t); }
    G_LAYERS = 0;
    for (int i = 0; i < 256; i++) {
        char nm[128];
        snprintf(nm, sizeof nm, "%sblocks.%d.norm1.weight", G_PFX, i);
        if (!probe_present(nm)) break;
        G_LAYERS = i + 1;
    }
    if (G_LAYERS <= 0 || G_DIM % HD != 0) die("derived geometry invalid");
    fprintf(stderr, "[sol] derived DIM=%d FFH=%d LAYERS=%d HEADS=%d HD=%d ROT=%d EPS=%g\n",
            G_DIM, G_FFH, G_LAYERS, HEADS, HD, ROT, (double)EPSF);

    /* synth tables per parity */
    WT[0] = build_windows(G_T, G_H, G_W, 0);
    WT[1] = build_windows(G_T, G_H, G_W, 1);
    /* globals rope identity tables */
    {
        int n5 = G_NB5;
        float *ones = malloc((size_t)n5 * ROT * 4), *zeros = calloc((size_t)n5 * ROT, 4);
        for (int i = 0; i < n5 * ROT; i++) ones[i] = 1.0f;
        B_cosG = mkbuf((size_t)n5 * ROT * 4);
        B_sinG = mkbuf((size_t)n5 * ROT * 4);
        wubumm_vk_buf_upload(VK, B_cosG, ones, (size_t)n5 * ROT * 4);
        wubumm_vk_buf_upload(VK, B_sinG, zeros, (size_t)n5 * ROT * 4);
        free(ones); free(zeros);
    }
    W_tab_dummy = mkbuf(4);

    /* scratch + streams */
    B_x = mkbuf((size_t)G_PAD * DIM * 4);
    B_g = mkbuf((size_t)G_PADG * DIM * 4);
    B_q = mkbuf((size_t)G_SEQ * DIM * 4); B_k = mkbuf((size_t)G_SEQ * DIM * 4); B_v = mkbuf((size_t)G_SEQ * DIM * 4);
    B_gq = mkbuf((size_t)G_NB5 * DIM * 4); B_gk = mkbuf((size_t)G_NB5 * DIM * 4); B_gv = mkbuf((size_t)G_NB5 * DIM * 4);
    S_xn = mkbuf((size_t)G_PAD * DIM * 4); S_qkv = mkbuf((size_t)G_PAD * 3 * DIM * 4);
    B_attno = mkbuf((size_t)G_PAD * DIM * 4);
    S_tmp = mkbuf((size_t)G_PAD * DIM * 4);
    S_acth = mkbuf((size_t)G_PAD * DIM * 2);
    S_gate = mkbuf((size_t)G_PAD * FFH * 4); S_up = mkbuf((size_t)G_PAD * FFH * 4); S_ff2 = mkbuf((size_t)G_PAD * FFH * 4);
    S_acth8 = mkbuf((size_t)G_PAD * FFH * 2);
    S_gn = mkbuf((size_t)G_PADG * DIM * 4); S_gqkv = mkbuf((size_t)G_PADG * 3 * DIM * 4);
    S_gattno = mkbuf((size_t)G_PADG * DIM * 4);
    S_gtmp = mkbuf((size_t)G_PADG * DIM * 4);
    S_gacth = mkbuf((size_t)G_PADG * DIM * 2);
    S_ggate = mkbuf((size_t)G_PADG * FFH * 4); S_gup = mkbuf((size_t)G_PADG * FFH * 4); S_gff2 = mkbuf((size_t)G_PADG * FFH * 4);
    S_gacth8 = mkbuf((size_t)G_PADG * FFH * 2);
    /* window scratch */
    W_Qw = mkbuf(1280 * HD * 4); W_Kw = mkbuf(1408 * HD * 4); W_Vw = mkbuf(1408 * HD * 4);
    W_Qh = mkbuf(1280 * HD * 2); W_Kh = mkbuf(1408 * HD * 2); W_Vh = mkbuf(1408 * HD * 2); W_Vt = mkbuf(1408 * HD * 2);
    W_sc = mkbuf((size_t)1280 * 1408 * 4); W_pr = mkbuf((size_t)1280 * 1408 * 4); W_ph = mkbuf((size_t)1280 * 1408 * 2);
    W_outh = mkbuf(1280 * HD * 4);
    int maxKrowsG = 5 * G_H * G_W + 5;
    G_Qw = mkbuf(5 * HD * 4); G_Kw = mkbuf((size_t)maxKrowsG * HD * 4); G_Vw = mkbuf((size_t)maxKrowsG * HD * 4);
    G_Qh = mkbuf(5 * HD * 2); G_Kh = mkbuf((size_t)maxKrowsG * HD * 2); G_Vh = mkbuf((size_t)maxKrowsG * HD * 2); G_Vt = mkbuf((size_t)maxKrowsG * HD * 2);
    G_sc = mkbuf((size_t)5 * maxKrowsG * 4); G_pr = mkbuf((size_t)5 * maxKrowsG * 4); G_ph = mkbuf((size_t)5 * maxKrowsG * 2);
    G_outh = mkbuf(5 * HD * 4);

    /* load DiT final features (raw f32 [NT][5376], post-dwd_norm_out) and expand */
    int NT = G_T * DIT_H * DIT_W;
    FILE *fi = fopen(inpath, "rb");
    if (!fi) die("open features");
    float *feat = malloc((size_t)NT * 5376 * 4);
    if (!feat) die("features alloc");
    if (fread(feat, 4, (size_t)NT * 5376, fi) != (size_t)NT * 5376) die("features read");
    fclose(fi);
    int padNT = (NT + 127) & ~127;
    float *featp = calloc((size_t)padNT * 5376, 4);
    if (!featp) die("features pad alloc");
    memcpy(featp, feat, (size_t)NT * 5376 * 4); free(feat);
    wubumm_vk_buf_t *B_f32 = mkbuf((size_t)padNT * 5376 * 4);
    wubumm_vk_buf_upload(VK, B_f32, featp, (size_t)padNT * 5376 * 4); free(featp);
    wubumm_vk_buf_t *B_f16 = mkbuf((size_t)padNT * 5376 * 2);
    cast_f32_f16(B_f16, B_f32, (int64_t)padNT * 5376);
    wubumm_vk_buf_destroy(VK, B_f32);
    wubumm_vk_buf_t *B_exp = mkbuf((size_t)padNT * 8192 * 4);
    {
        wubumm_vk_buf_t *Wex = up_f16("dwd_pixel_refiner.feature_expand.weight", (int64_t)8192 * 5376);
        gemm_cmat(B_exp, B_f16, Wex, (uint32_t)padNT, 8192, 5376, "feature_expand");
        wubumm_vk_buf_t *B_exb = up_f32("dwd_pixel_refiner.feature_expand.bias");
        add_bias(B_exp, B_exb, (uint32_t)padNT * 8192, 8192);
        wubumm_vk_buf_destroy(VK, Wex); wubumm_vk_buf_destroy(VK, B_exb);
    }
    wubumm_vk_buf_destroy(VK, B_f16);
    wubumm_vk_wait(VK);
    float *exph = malloc((size_t)NT * 8192 * 4);
    if (!exph) die("expand host alloc");
    wubumm_vk_buf_download(VK, B_exp, exph, (size_t)NT * 8192 * 4);
    wubumm_vk_buf_destroy(VK, B_exp);
    /* expand-reshape: token (t,dy,dx) 8192 = [eh][ew][DIM] -> Sol tokens (t, 2dy+eh, 2dx+ew) */
    float *solh = malloc((size_t)G_SEQ * DIM * 4);
    if (!solh) die("sol host alloc");
    for (int t = 0; t < G_T; t++)
        for (int dy = 0; dy < DIT_H; dy++)
            for (int dx = 0; dx < DIT_W; dx++) {
                const float *src = exph + (((size_t)t * DIT_H + dy) * DIT_W + dx) * 8192;
                for (int eh = 0; eh < 2; eh++)
                    for (int ew = 0; ew < 2; ew++) {
                        float *dst = solh + (((size_t)t * G_H + (dy * 2 + eh)) * G_W + (dx * 2 + ew)) * DIM;
                        memcpy(dst, src + (eh * 2 + ew) * DIM, (size_t)DIM * 4);
                    }
            }
    free(exph);
    wubumm_vk_buf_upload(VK, B_x, solh, (size_t)G_SEQ * DIM * 4);
    free(solh);
    dump_buf("embed", B_x, (size_t)G_SEQ * DIM * 4);
    /* globals init: [nb][4 register + 1 zero][2048] */
    {
        int64_t nreg = 0;
        float *reg = load_f32("dwd_pixel_refiner.register_tokens", &nreg);   /* [1][4][DIM] */
        int nregtok = (int)(nreg / DIM);
        float *gh = calloc((size_t)G_NB5 * DIM, sizeof(float));
        for (int b = 0; b < G_NB; b++)
            memcpy(gh + (size_t)b * 5 * DIM, reg, (size_t)nregtok * DIM * 4);
        free(reg);
        wubumm_vk_buf_upload(VK, B_g, gh, (size_t)G_NB5 * DIM * 4);
        free(gh);
    }

    Branch tok = {B_x, S_xn, S_qkv, B_q, B_k, B_v, B_attno, S_tmp, S_gate, S_up, S_ff2, S_acth, S_acth8, G_SEQ, G_PAD};
    Branch glo = {B_g, S_gn, S_gqkv, B_gq, B_gk, B_gv, S_gattno, S_gtmp, S_ggate, S_gup, S_gff2, S_gacth, S_gacth8, G_NB5, G_PADG};

    for (int li = 0; li < G_LAYERS; li++) {
        char nm[256];
        #define WB(suffix) (snprintf(nm, sizeof nm, "%sblocks.%d.%s", G_PFX, li, suffix), nm)
        wubumm_vk_buf_t *wn1 = up_f32(WB("norm1.weight"));
        wubumm_vk_buf_t *wn2 = up_f32(WB("norm2.weight"));
        wubumm_vk_buf_t *wqkv_h = up_f16(WB("attn.to_qkv.weight"), (int64_t)3 * DIM * DIM);
        wubumm_vk_buf_t *bqkv = up_f32(WB("attn.to_qkv.bias"));
        wubumm_vk_buf_t *wout_h = up_f16(WB("attn.to_out.weight"), (int64_t)DIM * DIM);
        wubumm_vk_buf_t *bout = up_f32(WB("attn.to_out.bias"));
        wubumm_vk_buf_t *s1 = up_f32(WB("scale1"));
        wubumm_vk_buf_t *s2 = up_f32(WB("scale2"));
        /* ff w1 halves: gate rows [0..FFH), up rows [FFH..2*FFH) of [2*FFH][DIM] */
        wubumm_vk_buf_t *w1g_h, *w1u_h, *bw1g, *bw1u;
        {
            int64_t n = 0;
            float *w1 = load_f32(WB("ff.w1.weight"), &n);
            if (n != (int64_t)2 * FFH * DIM) die("ff.w1 shape");
            uint16_t *hg = malloc((size_t)FFH * DIM * 2), *hu = malloc((size_t)FFH * DIM * 2);
            for (int64_t i = 0; i < (int64_t)FFH * DIM; i++) { hg[i] = f2h(w1[i]); hu[i] = f2h(w1[(int64_t)FFH * DIM + i]); }
            free(w1);
            w1g_h = mkbuf((size_t)FFH * DIM * 2);
            w1u_h = mkbuf((size_t)FFH * DIM * 2);
            wubumm_vk_buf_upload(VK, w1g_h, hg, (size_t)FFH * DIM * 2);
            wubumm_vk_buf_upload(VK, w1u_h, hu, (size_t)FFH * DIM * 2);
            free(hg); free(hu);
            float *b1 = load_f32(WB("ff.w1.bias"), &n);
            if (n != 2 * FFH) die("ff.w1 bias shape");
            bw1g = mkbuf((size_t)FFH * 4); bw1u = mkbuf((size_t)FFH * 4);
            wubumm_vk_buf_upload(VK, bw1g, b1, (size_t)FFH * 4);
            wubumm_vk_buf_upload(VK, bw1u, b1 + FFH, (size_t)FFH * 4);
            free(b1);
        }
        wubumm_vk_buf_t *w2_h = up_f16(WB("ff.w2.weight"), (int64_t)DIM * FFH);
        wubumm_vk_buf_t *bw2 = up_f32(WB("ff.w2.bias"));
        #undef WB
        branch_qkv(&tok, wn1, wqkv_h, bqkv, WT[li & 1].cos_b, WT[li & 1].sin_b);
        branch_qkv(&glo, wn1, wqkv_h, bqkv, B_cosG, B_sinG);
        branch_attn_ff(&tok, &WT[li & 1], 0, wn2, wout_h, bout, s1, s2, w1g_h, bw1g, w1u_h, bw1u, w2_h, bw2);
        branch_attn_ff(&glo, &WT[li & 1], 1, wn2, wout_h, bout, s1, s2, w1g_h, bw1g, w1u_h, bw1u, w2_h, bw2);
        if (li == 0) {
            dump_buf("l0_attn", B_x, (size_t)G_SEQ * DIM * 4);
            dump_buf("l0_g", B_g, (size_t)G_NB5 * DIM * 4);
            dump_buf("l0_q", B_q, (size_t)G_SEQ * DIM * 4);
            dump_buf("l0_gq", B_gq, (size_t)G_NB5 * DIM * 4);
        }
        wubumm_vk_buf_destroy(VK, wn1); wubumm_vk_buf_destroy(VK, wn2);
        wubumm_vk_buf_destroy(VK, wqkv_h); wubumm_vk_buf_destroy(VK, bqkv);
        wubumm_vk_buf_destroy(VK, wout_h); wubumm_vk_buf_destroy(VK, bout);
        wubumm_vk_buf_destroy(VK, s1); wubumm_vk_buf_destroy(VK, s2);
        wubumm_vk_buf_destroy(VK, w1g_h); wubumm_vk_buf_destroy(VK, bw1g);
        wubumm_vk_buf_destroy(VK, w1u_h); wubumm_vk_buf_destroy(VK, bw1u);
        wubumm_vk_buf_destroy(VK, w2_h); wubumm_vk_buf_destroy(VK, bw2);
        fprintf(stderr, "[sol] layer %d/%d done\n", li + 1, G_LAYERS);
    }

    /* norm_out (LayerNorm) + proj_out / first_frame_proj_out (adapter head weights) */
    wubumm_vk_buf_t *B_nout = mkbuf((size_t)G_PAD * DIM * 4);
    {
        wubumm_vk_buf_t *nw_ = up_f32("dwd_pixel_refiner.norm_out.weight");
        wubumm_vk_buf_t *nb_ = up_f32("dwd_pixel_refiner.norm_out.bias");
        union { float f; uint32_t u; } e5; e5.f = EPSF;
        uint32_t p[3] = {(uint32_t)G_SEQ, DIM, e5.u};
        wubumm_vk_buf_t *b[] = {B_x, nw_, nb_, B_nout};
        wubumm_vk_dispatch(VK, SH_LNORM, b, 4, p, 3, G_SEQ, 1, 1);
        wubumm_vk_buf_destroy(VK, nw_);
        wubumm_vk_buf_destroy(VK, nb_);
    }
    dump_buf("normout", B_nout, (size_t)G_SEQ * DIM * 4);
    cast_f32_f16(S_acth, B_nout, (int64_t)G_PAD * DIM);
    wubumm_vk_buf_t *B_proj = mkbuf((size_t)G_PAD * 3072 * 4);
    {
        wubumm_vk_buf_t *wp_h = up_f16("dwd_pixel_refiner.proj_out.weight", (int64_t)3072 * DIM);
        wubumm_vk_buf_t *bp = up_f32("dwd_pixel_refiner.proj_out.bias");
        gemm_cmat(B_proj, S_acth, wp_h, G_PAD, 3072, DIM, "proj_out");
        add_bias(B_proj, bp, (uint32_t)G_SEQ * 3072, 3072);
        wubumm_vk_buf_destroy(VK, wp_h);
        wubumm_vk_buf_destroy(VK, bp);
    }
    wubumm_vk_buf_t *B_projF = mkbuf((size_t)G_PAD * 768 * 4);
    {
        wubumm_vk_buf_t *wp_h = up_f16("dwd_pixel_refiner.first_frame_proj_out.weight", (int64_t)768 * DIM);
        wubumm_vk_buf_t *bp = up_f32("dwd_pixel_refiner.first_frame_proj_out.bias");
        gemm_cmat(B_projF, S_acth, wp_h, G_PAD, 768, DIM, "first_frame_proj_out");
        add_bias(B_projF, bp, (uint32_t)G_SEQ * 768, 768);
        wubumm_vk_buf_destroy(VK, wp_h);
        wubumm_vk_buf_destroy(VK, bp);
    }
    wubumm_vk_wait(VK);
    float *proj = malloc((size_t)G_SEQ * 3072 * 4);
    float *projF = malloc((size_t)G_SEQ * 768 * 4);
    if (!proj || !projF) die("proj host alloc");
    wubumm_vk_buf_download(VK, B_proj, proj, (size_t)G_SEQ * 3072 * 4);
    wubumm_vk_buf_download(VK, B_projF, projF, (size_t)G_SEQ * 768 * 4);
    dump_buf("proj", B_proj, (size_t)G_SEQ * 3072 * 4);

    /* assemble per _project_pixels: per 5-latent chunk, first latent -> 1 frame via
     * first_frame_proj_out ([3][1][16][16]), remaining latents -> 4 frames each via
     * proj_out ([3][4][16][16]). Color: Sol-native RGB -> affine decode -> [0,1] (unclamped). */
    int F = 0;
    for (int c0 = 0; c0 < G_T; c0 += 5) { int len = G_T - c0 < 5 ? G_T - c0 : 5; F += 1 + 4 * (len - 1); }
    int PH = 16 * G_H, PW = 16 * G_W;
    float *frames = calloc((size_t)F * 3 * PH * PW, 4);
    if (!frames) die("frames alloc");
    static const float CMEA[3] = {-0.03f, -0.088f, -0.188f};
    static const float CSTD[3] = {0.458f, 0.448f, 0.45f};
    int fi_ = 0;
    for (int c0 = 0; c0 < G_T; c0 += 5) {
        int len = G_T - c0 < 5 ? G_T - c0 : 5;
        for (int tt = 0; tt < len; tt++) {
            int t = c0 + tt;
            int nfr = (tt == 0) ? 1 : 4;
            for (int pt = 0; pt < nfr; pt++) {
                for (int c = 0; c < 3; c++)
                    for (int h = 0; h < G_H; h++)
                        for (int w = 0; w < G_W; w++) {
                            size_t tidx = ((size_t)t * G_H + h) * G_W + w;
                            const float *tok = (tt == 0) ? (projF + tidx * 768 + ((c * 1 + 0) * 256))
                                                          : (proj + tidx * 3072 + ((c * 4 + pt) * 256));
                            float *dstp = frames + (((size_t)fi_ * 3 + c) * PH + h * 16) * PW + w * 16;
                            for (int py = 0; py < 16; py++) {
                                float *drow = dstp + py * PW;
                                const float *srow = tok + py * 16;
                                for (int px = 0; px < 16; px++)
                                    drow[px] = (srow[px] * CSTD[c] + CMEA[c] + 1.0f) * 0.5f;
                            }
                        }
                fi_++;
            }
        }
    }
    if (fi_ != F) die("frame accounting");
    FILE *fo = fopen(outpath, "wb");
    if (!fo) die("open output");
    fwrite(frames, 4, (size_t)F * 3 * PH * PW, fo);
    fclose(fo);
    fprintf(stderr, "[dwd] frames [3][%d][%d][%d] -> %s\n", F, PH, PW, outpath);
    return 0;
}
