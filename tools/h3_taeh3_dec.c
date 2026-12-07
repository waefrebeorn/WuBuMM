/* h3_taeh3_dec.c — TAEH3 tiny decoder (madebyollin/taehv, MIT) on Vulkan.
 *
 * Draft/preview decode of normalized H3 latents at ~1.8ms/frame class (64-256ch
 * 2D convs + MemBlock temporal memory + TGrow). Final renders use the released
 * (or Sol) decoder; this exists for per-step previews and fast QC.
 *
 * Architecture (taehv.py TAEH3 base decoder, verified vs taeh3.safetensors shapes):
 *   Clamp(tanh(x/3)*3) -> conv(24,256)+ReLU
 *   x3 levels nf = 256,128,64: [MemBlock x3 -> Upsample2x -> TGrow(1,2,2) -> conv3x3 nb]
 *   ReLU -> conv(64,12) -> pixel_shuffle2 -> clamp(0,1)
 *   MemBlock(x): act(conv4( act(conv2( act(conv0(cat[x, past(x)])) )) + x )  [skip=Identity]
 * H3 chunking (taehv._decode_h3_video): decode whole clip, zero-pad frames to a
 * multiple of 20 (5 latents x4), drop first 3 frames of every 20-chunk, drop last
 * 12 frames overall. 5 latent frames decode to 17 video frames (17n+5 lattice).
 *
 * Usage: h3_taeh3_dec <taeh3.safetensors> <in.f32 [24,T,H,W] normalized> <out.f32 [3,F,16H,16W] 0..1> T H W
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include "wubumm_vk2.h"
#include "wubumm_safetensors.h"

typedef struct { wubumm_vk_buf_t *b; int C, T, H, W; } Tensor;
static wubumm_vk_ctx_t *VK;
static wubumm_st_t *ST;
static int SH_CONV, SH_STACK, SH_RELU, SH_ADD, SH_CLAMP;

static void die(const char *m) { fprintf(stderr, "FATAL: %s\n", m); exit(1); }
static Tensor talloc(int C, int T, int H, int W) {
    Tensor t; t.C = C; t.T = T; t.H = H; t.W = W;
    t.b = wubumm_vk_buf_create(VK, (size_t)C * T * H * W * sizeof(float), 0);
    if (!t.b) die("talloc");
    return t;
}
static void tfree(Tensor t) { wubumm_vk_buf_destroy(VK, t.b); }
static int64_t tn(Tensor t) { return (int64_t)t.C * t.T * t.H * t.W; }

static float *load_f32(const char *name, int64_t *out_n) {
    int64_t n = 0;
    float *p = wubumm_st_get_f32(ST, name, &n);
    if (!p) { fprintf(stderr, "FATAL: tensor %s not found\n", name); exit(1); }
    if (out_n) *out_n = n;
    return p;
}

static Tensor conv2(Tensor x, const char *wpre, int Cout, int k, int stride, int bias) {
    char wb[512], bb[512];
    snprintf(wb, sizeof wb, "%s.weight", wpre);
    snprintf(bb, sizeof bb, "%s.bias", wpre);
    float *wf = load_f32(wb, NULL);
    wubumm_vk_buf_t *bw = wubumm_vk_buf_create(VK, (size_t)Cout * x.C * k * k * sizeof(float), 0);
    wubumm_vk_buf_upload(VK, bw, wf, (size_t)Cout * x.C * k * k * sizeof(float));
    free(wf);
    wubumm_vk_buf_t *bbf;
    if (bias) {
        float *bf = load_f32(bb, NULL);
        bbf = wubumm_vk_buf_create(VK, (size_t)Cout * sizeof(float), 0);
        wubumm_vk_buf_upload(VK, bbf, bf, (size_t)Cout * sizeof(float));
        free(bf);
    } else {
        bbf = wubumm_vk_buf_create(VK, (size_t)Cout * sizeof(float), 0);
        wubumm_vk_buf_zero(VK, bbf, (size_t)Cout * sizeof(float));
    }
    int padS = (k == 3) ? 1 : 0;
    int oH = (x.H + 2 * padS - k) / stride + 1;
    int oW = (x.W + 2 * padS - k) / stride + 1;
    Tensor o = talloc(Cout, x.T, oH, oW);
    uint32_t p[14] = {(uint32_t)x.C, (uint32_t)Cout,
                      (uint32_t)x.T, (uint32_t)x.H, (uint32_t)x.W,
                      1, (uint32_t)stride, (uint32_t)stride,
                      1, (uint32_t)k, (uint32_t)k,
                      0, (uint32_t)padS, 2};
    wubumm_vk_buf_t *bs[] = {x.b, bw, bbf, o.b};
    wubumm_vk_dispatch(VK, SH_CONV, bs, 4, p, 14, (uint32_t)((tn(o) + 255) / 256), 1, 1);
    wubumm_vk_buf_destroy(VK, bw);
    wubumm_vk_buf_destroy(VK, bbf);
    return o;
}

static void inplace1(Tensor t, int sh) {
    uint32_t p[1] = {(uint32_t)tn(t)};
    wubumm_vk_buf_t *bs[] = {t.b};
    wubumm_vk_dispatch(VK, sh, bs, 1, p, 1, (uint32_t)((tn(t) + 255) / 256), 1, 1);
}

/* stack modes: 0 past-cat [C][T]->[2C][T]; 3 tgrow-split [C*S][T]->[C][T*S] (chunkT=S);
 * 5 upsample2 [C][T][H][W]->[C][T][2H][2W] */
static Tensor stack2_ct(Tensor x, int mode, int chunkT) {
    Tensor o;
    /* mode 3 (TGrow split): kernel's C is the BASE channel count (in-channels = C*stride) */
    uint32_t p[6] = {(uint32_t)(mode == 3 ? x.C / chunkT : x.C), (uint32_t)x.T, (uint32_t)x.H, (uint32_t)x.W, (uint32_t)mode, (uint32_t)chunkT};
    if (mode == 0) o = talloc(2 * x.C, x.T, x.H, x.W);
    else if (mode == 3) o = talloc(x.C / chunkT, x.T * chunkT, x.H, x.W);
    else o = talloc(x.C, x.T, x.H * 2, x.W * 2);   /* mode 5 */
    wubumm_vk_buf_t *bs[] = {x.b, o.b};
    wubumm_vk_dispatch(VK, SH_STACK, bs, 2, p, 6, (uint32_t)((tn(o) + 255) / 256), 1, 1);
    return o;
}

static Tensor memblock(Tensor x, const char *pre, int C) {
    char b[512];
    Tensor cat = stack2_ct(x, 0, 0);
    snprintf(b, sizeof b, "%s.conv.0", pre);
    Tensor y = conv2(cat, b, C, 3, 1, 1);
    tfree(cat);
    inplace1(y, SH_RELU);
    snprintf(b, sizeof b, "%s.conv.2", pre);
    Tensor z = conv2(y, b, C, 3, 1, 1);
    tfree(y);
    inplace1(z, SH_RELU);
    snprintf(b, sizeof b, "%s.conv.4", pre);
    Tensor w = conv2(z, b, C, 3, 1, 1);
    tfree(z);
    uint32_t pa[4] = {(uint32_t)tn(x), 0, 0, 0};
    wubumm_vk_buf_t *bs[] = {w.b, x.b, w.b};
    wubumm_vk_dispatch(VK, SH_ADD, bs, 3, pa, 4, (uint32_t)((tn(x) + 63) / 64), 1, 1);
    inplace1(w, SH_RELU);
    return w;
}

static void dump_t(const char *tag, Tensor t) {
    const char *pre = getenv("H3_TAE_DEC_DUMP");
    if (!pre) return;
    char path[1024];
    snprintf(path, sizeof path, "%s_%s.f32", pre, tag);
    float *h = malloc((size_t)tn(t) * sizeof(float));
    wubumm_vk_buf_download(VK, t.b, h, (size_t)tn(t) * sizeof(float));
    FILE *f = fopen(path, "wb");
    if (f) { fwrite(h, sizeof(float), (size_t)tn(t), f); fclose(f); }
    free(h);
}

int main(int argc, char **argv) {
    if (argc < 6) { fprintf(stderr, "usage: %s <taeh3.safetensors> <in.f32> <out.f32> T H W\n", argv[0]); return 1; }
    const char *wpath = argv[1], *inpath = argv[2], *outpath = argv[3];
    int T = atoi(argv[4]), H = atoi(argv[5]), W = atoi(argv[6]);
    if (T <= 0 || H <= 0 || W <= 0) die("bad geometry");

    ST = wubumm_st_open(wpath);
    if (!ST) die("open taeh3 weights");
    VK = wubumm_vk2_create();
    if (!VK) die("vk create");
    SH_CONV = wubumm_vk_shader_id(VK, "h3_conv3d_shader");
    SH_STACK = wubumm_vk_shader_id(VK, "h3_frame_stack_shader");
    SH_RELU = wubumm_vk_shader_id(VK, "h3_relu_shader");
    SH_ADD = wubumm_vk_shader_id(VK, "elementwise_add_shader");
    SH_CLAMP = wubumm_vk_shader_id(VK, "h3_clamp3_shader");
    if (SH_CONV < 0 || SH_STACK < 0 || SH_RELU < 0 || SH_ADD < 0 || SH_CLAMP < 0) die("shader resolution failed");

    Tensor x = talloc(24, T, H, W);
    FILE *fi = fopen(inpath, "rb");
    if (!fi) die("open input");
    float *host = malloc((size_t)tn(x) * sizeof(float));
    if (fread(host, sizeof(float), (size_t)tn(x), fi) != (size_t)tn(x)) die("read input");
    fclose(fi);
    wubumm_vk_buf_upload(VK, x.b, host, (size_t)tn(x) * sizeof(float));
    free(host);

    inplace1(x, SH_CLAMP);   /* tanh(x/3)*3 */
    Tensor y = conv2(x, "decoder.1", 256, 3, 1, 1);
    tfree(x); x = y;
    inplace1(x, SH_RELU);
    dump_t("conv1", x);

    static const int NF[3] = {256, 128, 64};
    static const int MB0[3] = {3, 9, 15};
    static const int TG[3] = {7, 13, 19};
    static const int CV[3] = {8, 14, 20};
    static const int TS[3] = {1, 2, 2};   /* decoder_time_upscale (False, True, True) */
    for (int lvl = 0; lvl < 3; lvl++) {
        char b[512];
        for (int m = 0; m < 3; m++) {
            snprintf(b, sizeof b, "decoder.%d", MB0[lvl] + m);
            y = memblock(x, b, NF[lvl]);
            tfree(x); x = y;
        }
        y = stack2_ct(x, 5, 0);   /* Upsample 2x nearest */
        tfree(x); x = y;
        { char tg[64]; snprintf(tg, sizeof tg, "lvl%d_up", lvl); dump_t(tg, x); }
        snprintf(b, sizeof b, "decoder.%d.conv", TG[lvl]);
        y = conv2(x, b, NF[lvl] * TS[lvl], 1, 1, 0);
        tfree(x); x = y;
        if (TS[lvl] == 2) {
            y = stack2_ct(x, 3, 2);   /* TGrow split channels -> frames */
            tfree(x); x = y;
        }
        { char tg[64]; snprintf(tg, sizeof tg, "lvl%d_tg", lvl); dump_t(tg, x); }
        snprintf(b, sizeof b, "decoder.%d", CV[lvl]);
        static const int COUT[3] = {128, 64, 64};
        y = conv2(x, b, COUT[lvl], 3, 1, 0);
        tfree(x); x = y;
        { char tg[64]; snprintf(tg, sizeof tg, "lvl%d_cv", lvl); dump_t(tg, x); }
    }
    inplace1(x, SH_RELU);
    y = conv2(x, "decoder.22", 12, 3, 1, 1);
    tfree(x); x = y;
    dump_t("final22", x);

    /* x: [12][F=4T][8H][8W]. Zero-pad frames to multiple of 20 (host-side trim below):
     * download full, then keep frames [c*20+3 .. c*20+19] per chunk, drop last 12. */
    int F = x.T, hw = x.H * x.W;
    int Fpad = ((F + 19) / 20) * 20;
    int nch = Fpad / 20;
    int Fout = Fpad - 3 * nch - 12;
    if (Fout <= 0) die("bad frame count");
    float *dec = malloc((size_t)tn(x) * sizeof(float));
    wubumm_vk_buf_download(VK, x.b, dec, (size_t)tn(x) * sizeof(float));
    /* kept frame source indices (before shuffle) */
    int *keep = malloc(sizeof(int) * Fpad);
    int ki = 0;
    for (int c = 0; c < nch; c++)
        for (int i = 3; i < 20; i++) {
            int f = c * 20 + i;
            keep[ki++] = (f < F) ? f : -1;   /* -1 = zero pad frame */
        }
    ki -= 12;   /* drop last 12 */
    if (ki != Fout) die("frame accounting");
    int Ho = x.H, Wo = x.W;
    float *out = calloc((size_t)3 * Fout * (4 * hw), sizeof(float));
    for (int oi = 0; oi < Fout; oi++) {
        int f = keep[oi];
        if (f < 0) continue;
        for (int c = 0; c < 3; c++)
            for (int dy = 0; dy < 2; dy++)
                for (int dx = 0; dx < 2; dx++) {
                    const float *src = dec + ((size_t)(c * 4 + dy * 2 + dx) * F + f) * hw;
                    float *dst = out + ((size_t)c * Fout + oi) * (4 * hw);
                    for (int yy = 0; yy < Ho; yy++)
                        for (int xx = 0; xx < Wo; xx++) {
                            float v = src[yy * Wo + xx];
                            dst[(2 * yy + dy) * (2 * Wo) + (2 * xx + dx)] = v < 0.f ? 0.f : (v > 1.f ? 1.f : v);
                        }
                }
    }
    FILE *fo = fopen(outpath, "wb");
    if (!fo) die("open output");
    fwrite(out, sizeof(float), (size_t)3 * Fout * 4 * hw, fo);
    fclose(fo);
    fprintf(stderr, "[tae-dec] frames [3][%d][%d][%d] -> %s\n", Fout, 2 * Ho, 2 * Wo, outpath);
    return 0;
}
