/* h3_taeh3_enc.c — TAEH3 tiny encoder (madebyollin/taehv, MIT) on Vulkan.
 *
 * 64-channel 2D-conv encoder with per-frame MemBlock temporal memory — ~100x fewer
 * MACs than the released FCN3D encoder. Used for REFERENCE conditioning (refs/FL2VA
 * cond frames) where approximate latents trained to match the FCN3D encoder suffice.
 * The FCN3D encoder (tools/h3_vae_enc_gpu.c) remains the exact path.
 *
 * Architecture (taehv.py TAEH3, verified against taeh3.safetensors shapes):
 *   pixel_unshuffle2 -> conv(12,64)+ReLU
 *   per level x3: [TPool(stride 2,2,1) -> conv1x1 -> conv3x3 stride2 (no bias) -> MemBlock x3]
 *   conv(64,24)
 *   MemBlock(x): ReLU(conv4( ReLU(conv2( ReLU(conv0(cat[x, past(x)])) )) + x )   [skip=Identity]
 *   past(x)[t] = x[t-1] (zero at t=0), over the FLATTENED frame sequence.
 * H3 chunking (taehv._encode_h3_video): repeat-last pad frames to multiple of 17,
 * per chunk prepend 3 zero frames (20/clip), encode all, drop last 3 output tokens.
 * Input frames are [0,1] floats in [3][T][H][W] f32 (taehv encode_video contract).
 * Output: [24][Tlat][H/16][W/16] f32 (same file layout as the FCN3D encoder).
 *
 * Usage: h3_taeh3_enc <taeh3.safetensors> <in.f32 [3,T,H,W] 0..1> <out.f32> T H W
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
static int SH_CONV, SH_STACK, SH_RELU, SH_ADD;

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

/* 2D conv over the (T as batch) tensor: kernel h3_conv3d with kT=1, sT=1, padTF=0,
 * spatMode=2 (ZERO spatial padding = nn.Conv2d padding=1 semantics). */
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

static void relu_inplace(Tensor t) {
    uint32_t p[1] = {(uint32_t)tn(t)};
    wubumm_vk_buf_t *bs[] = {t.b};
    wubumm_vk_dispatch(VK, SH_RELU, bs, 1, p, 1, (uint32_t)((tn(t) + 255) / 256), 1, 1);
}

/* stack mode 0: [C][T] -> [2C][T] = cat[x, past(x)] ; mode 1: [C][2T] -> [2C][T] tpool stack;
 * mode 2: unshuffle2 [C][T][H][W] -> [4C][T][H/2][W/2]. chunkT>0 (mode 0 only): past resets
 * to zero at chunk boundaries (t % chunkT == 0), matching taehv's per-chunk memory pad. */
static Tensor stack2_ct(Tensor x, int mode, int chunkT) {
    Tensor o;
    uint32_t p[6] = {(uint32_t)x.C, (uint32_t)x.T, (uint32_t)x.H, (uint32_t)x.W, (uint32_t)mode, (uint32_t)chunkT};
    if (mode == 0) o = talloc(2 * x.C, x.T, x.H, x.W);
    else if (mode == 1) o = talloc(2 * x.C, x.T / 2, x.H, x.W);
    else o = talloc(4 * x.C, x.T, x.H / 2, x.W / 2);
    wubumm_vk_buf_t *bs[] = {x.b, o.b};
    wubumm_vk_dispatch(VK, SH_STACK, bs, 2, p, 6, (uint32_t)((tn(o) + 255) / 256), 1, 1);
    return o;
}
static Tensor stack2(Tensor x, int mode) { return stack2_ct(x, mode, 0); }

static void dump_t(const char *tag, Tensor t);

static Tensor memblock(Tensor x, const char *pre, int chunkT) {
    static int mb_seen = 0;
    int dbg = (mb_seen++ == 0);
    char b[512];
    Tensor cat = stack2_ct(x, 0, chunkT);
    if (dbg) dump_t("mb_cat", cat);
    snprintf(b, sizeof b, "%s.conv.0", pre);
    Tensor y = conv2(cat, b, 64, 3, 1, 1);
    tfree(cat);
    relu_inplace(y);
    if (dbg) dump_t("mb_c0", y);
    snprintf(b, sizeof b, "%s.conv.2", pre);
    Tensor z = conv2(y, b, 64, 3, 1, 1);
    tfree(y);
    relu_inplace(z);
    if (dbg) dump_t("mb_c2", z);
    snprintf(b, sizeof b, "%s.conv.4", pre);
    Tensor w = conv2(z, b, 64, 3, 1, 1);
    tfree(z);
    if (dbg) dump_t("mb_c4", w);
    /* w += x; relu */
    uint32_t pa[4] = {(uint32_t)tn(x), 0, 0, 0};
    wubumm_vk_buf_t *bs[] = {w.b, x.b, w.b};
    wubumm_vk_dispatch(VK, SH_ADD, bs, 3, pa, 4, (uint32_t)((tn(x) + 63) / 64), 1, 1);
    relu_inplace(w);
    return w;
}

static void dump_t(const char *tag, Tensor t) {
    const char *pre = getenv("H3_TAE_DUMP");
    if (!pre) return;
    char path[1024];
    snprintf(path, sizeof path, "%s_%s.f32", pre, tag);
    float *h = malloc((size_t)tn(t) * sizeof(float));
    wubumm_vk_buf_download(VK, t.b, h, (size_t)tn(t) * sizeof(float));
    FILE *f = fopen(path, "wb");
    if (f) { fwrite(h, sizeof(float), (size_t)tn(t), f); fclose(f); }
    free(h);
    fprintf(stderr, "[tae] dump %s (%dx%dx%dx%d)\n", tag, t.C, t.T, t.H, t.W);
}

int main(int argc, char **argv) {
    if (argc < 6) { fprintf(stderr, "usage: %s <taeh3.safetensors> <in.f32> <out.f32> T H W\n", argv[0]); return 1; }
    const char *wpath = argv[1], *inpath = argv[2], *outpath = argv[3];
    int T = atoi(argv[4]), H = atoi(argv[5]), W = atoi(argv[6]);
    if (T <= 0 || H <= 0 || W <= 0 || (H % 16) || (W % 16)) die("bad geometry");

    ST = wubumm_st_open(wpath);
    if (!ST) die("open taeh3 weights");
    VK = wubumm_vk2_create();
    if (!VK) die("vk create");
    SH_CONV = wubumm_vk_shader_id(VK, "h3_conv3d_shader");
    SH_STACK = wubumm_vk_shader_id(VK, "h3_frame_stack_shader");
    SH_RELU = wubumm_vk_shader_id(VK, "h3_relu_shader");
    SH_ADD = wubumm_vk_shader_id(VK, "elementwise_add_shader");
    if (SH_CONV < 0 || SH_STACK < 0 || SH_RELU < 0 || SH_ADD < 0) die("shader resolution failed");

    /* Build the flattened frame sequence host-side: repeat-last pad to multiple of 17,
     * then per 17-chunk prepend 3 zero frames. Sequence layout [3][NT][H][W]. */
    int T17 = ((T + 16) / 17) * 17;
    int nch = T17 / 17;
    int NT = nch * 20;
    FILE *fi = fopen(inpath, "rb");
    if (!fi) die("open input");
    float *frames = malloc((size_t)3 * T * H * W * sizeof(float));
    if (fread(frames, sizeof(float), (size_t)3 * T * H * W, fi) != (size_t)3 * T * H * W) die("read input");
    fclose(fi);
    float *seq = calloc((size_t)3 * NT * H * W, sizeof(float));   /* zero frames stay 0.0 */
    for (int c = 0; c < nch; c++)
        for (int i = 0; i < 17; i++) {
            int srcf = c * 17 + i;
            if (srcf >= T) srcf = T - 1;
            int dstf = c * 20 + 3 + i;
            for (int ch = 0; ch < 3; ch++)
                memcpy(seq + ((size_t)ch * NT + dstf) * H * W,
                       frames + ((size_t)ch * T + srcf) * H * W,
                       (size_t)H * W * sizeof(float));
        }
    free(frames);
    Tensor x = talloc(3, NT, H, W);
    wubumm_vk_buf_upload(VK, x.b, seq, (size_t)tn(x) * sizeof(float));
    free(seq);
    dump_t("seq", x);

    x = stack2(x, 2);   /* pixel_unshuffle2: 3 -> 12 ch, H/2 W/2 (input Tensor was [3][NT][H][W]) */
    { Tensor t = x; (void)t; }
    dump_t("unshuffle", x);
    Tensor y = conv2(x, "encoder.0", 64, 3, 1, 1);
    tfree(x); x = y;
    relu_inplace(x);
    dump_t("conv0", x);

    static const int TP[3] = {2, 2, 1};   /* level TPool strides (True,True,False) */
    static const int IDX[3][4] = {{2, 3, 4, 6}, {7, 8, 9, 11}, {12, 13, 14, 16}};
    for (int lvl = 0; lvl < 3; lvl++) {
        char b[512];
        if (TP[lvl] == 2) {
            Tensor s = stack2(x, 1);
            tfree(x); x = s;
        }
        snprintf(b, sizeof b, "encoder.%d.conv", IDX[lvl][0]);   /* TPool's inner 1x1 conv */
        y = conv2(x, b, 64, 1, 1, 0);
        tfree(x); x = y;
        { char tg[64]; snprintf(tg, sizeof tg, "lvl%da_pool", lvl); dump_t(tg, x); }
        snprintf(b, sizeof b, "encoder.%d", IDX[lvl][1]);
        y = conv2(x, b, 64, 3, 2, 0);
        tfree(x); x = y;
        { char tg[64]; snprintf(tg, sizeof tg, "lvl%da_down", lvl); dump_t(tg, x); }
        for (int m = 0; m < 3; m++) {
            snprintf(b, sizeof b, "encoder.%d", IDX[lvl][2] + m);
            y = memblock(x, b, x.T / nch);
            tfree(x); x = y;
            { char tg[64]; snprintf(tg, sizeof tg, "lvl%da_mb%d", lvl, m); dump_t(tg, x); }
        }
        char tag[64];
        snprintf(tag, sizeof tag, "lvl%d", lvl);
        dump_t(tag, x);
    }
    y = conv2(x, "encoder.17", 24, 3, 1, 1);
    tfree(x); x = y;
    dump_t("final", x);

    /* Drop last 3 tokens: output T = NT/4 - 3. */
    int Tin = x.T, Tout = Tin - 3;
    if (Tout <= 0) die("bad token count");
    float *out = malloc((size_t)tn(x) * sizeof(float));
    wubumm_vk_buf_download(VK, x.b, out, (size_t)tn(x) * sizeof(float));
    FILE *fo = fopen(outpath, "wb");
    if (!fo) die("open output");
    int hw = x.H * x.W;
    for (int c = 0; c < x.C; c++)
        fwrite(out + (size_t)c * Tin * hw, sizeof(float), (size_t)Tout * hw, fo);
    fclose(fo);
    fprintf(stderr, "[tae] latent [24][%d][%d][%d] -> %s\n", Tout, x.H, x.W, outpath);
    return 0;
}
