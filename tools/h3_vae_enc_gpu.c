/* h3_vae_enc_gpu.c — H3 video VAE ENCODER (EncoderFCN3D) on Vulkan.
 *
 * Mirror of comfy/ldm/minimax/vae.py single-pass encode (_encode_moments):
 *   conv_in -> 6 levels x (2 ResnetBlock3D [+ Downsample3D]) -> silu(norm_out)
 *   -> conv_out -> quant_conv -> moments[48]; latent = (mean - latents_mean)/latents_std
 *   where mean = moments[0:24] channels. Input pixels [0,1] go through the reference
 *   _normalize_pixels: ((x01) - ImageNet mean) / ImageNet std per channel (encode() takes
 *   [-1,1] and normalizes identically).
 *
 * Structure (channels, strides) is DERIVED from checkpoint tensor shapes, not compiled in:
 * levels/blocks exist iff their tensors exist; downsample iff downsample.conv exists.
 * Convs are CausalConv3d (reflect spatial, causal temporal front-pad) via h3_conv3d;
 * GroupNorm is per-frame (TemporalIsolatedGroupNorm, 32 groups) via h3_gnorm3d_*.
 *
 * Usage: h3_vae_enc_gpu <vae.safetensors> <in.f32 [C,T,H,W] in [0,1]> <out_latent.f32> <T> <H> <W>
 * Output: normalized latents f32 [24][T/4][H/16][W/16] (C-major), no header.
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
static int SH_CONV, SH_GNS, SH_GNA, SH_ADD;

static void die(const char *m) { fprintf(stderr, "FATAL: %s\n", m); exit(1); }

static int64_t shape_count(const st_tensor_info_t *ti) {
    int64_t n = 1;
    for (int i = 0; i < ti->ndim; i++) n *= ti->shape[i];
    return n;
}

/* Load an fp16 tensor as a fresh f32 host buffer (loud on any mismatch). */
static float *load_f32(const char *name, int64_t *out_count) {
    const st_tensor_info_t *ti = wubumm_st_find(ST, name);
    if (!ti) { fprintf(stderr, "FATAL: tensor %s not in checkpoint\n", name); exit(1); }
    int64_t n = shape_count(ti);
    float *out = malloc((size_t)n * sizeof(float));
    if (!out) die("OOM load_f32");
    int rc;
    if (ti->dtype == ST_DTYPE_F16) rc = wubumm_st_get_f16_as_f32(ST, name, out, n);
    else if (ti->dtype == ST_DTYPE_F32) rc = wubumm_st_get_f32_direct(ST, name, out, n);
    else if (ti->dtype == ST_DTYPE_BF16) rc = wubumm_st_get_bf16_as_f32(ST, name, out, n);
    else rc = -1;
    if (rc != 0) { fprintf(stderr, "FATAL: load %s (dtype %d) failed\n", name, (int)ti->dtype); exit(1); }
    if (out_count) *out_count = n;
    return out;
}

static int g_dumpn = 0;
static void dump_stage(const char *name, Tensor t) {
    if (!getenv("H3_ENC_DUMP")) return;
    char path[512];
    snprintf(path, sizeof path, "%s/stage_%02d_%s.f32", getenv("H3_ENC_DUMP"), g_dumpn++, name);
    int64_t n = (int64_t)t.C * t.T * t.H * t.W;
    float *h = malloc((size_t)n * sizeof(float));
    wubumm_vk_buf_download(VK, t.b, h, (size_t)n * sizeof(float));
    FILE *f = fopen(path, "wb");
    if (f) { fwrite(h, sizeof(float), (size_t)n, f); fclose(f); }
    free(h);
    fprintf(stderr, "[enc-dump] %s C%d T%d %dx%d\n", path, t.C, t.T, t.H, t.W);
}

static Tensor talloc(int C, int T, int H, int W) {
    Tensor t; t.C = C; t.T = T; t.H = H; t.W = W;
    t.b = wubumm_vk_buf_create(VK, (size_t)C * T * H * W * sizeof(float), 0);
    if (!t.b) die("buf_create failed");
    return t;
}
static void tfree(Tensor *t) { if (t->b) wubumm_vk_buf_destroy(VK, t->b); t->b = NULL; }

/* Causal conv3d. wname/bname from checkpoint; shapes derived from the weight tensor.
   mode0: symmetric reflect pad (padS) + temporal front pad padTF.
   mode1: downsample semantics (right/bottom reflect +1, temporal front pad padTF). */
static Tensor conv3d(Tensor x, const char *wname, const char *bname,
                     int sT, int sH, int sW, int padTF, int padS, int spatMode) {
    char wb[320], bb[320];
    snprintf(wb, sizeof wb, "%s.weight", wname);
    snprintf(bb, sizeof bb, "%s.bias", bname);
    const st_tensor_info_t *ti = wubumm_st_find(ST, wb);
    if (!ti || ti->ndim != 5) die(wb);
    const int Cout = (int)ti->shape[0], Cin = (int)ti->shape[1];
    const int kT = (int)ti->shape[2], kH = (int)ti->shape[3], kW = (int)ti->shape[4];
    if (Cin != x.C) die("conv cin mismatch");
    const int padHtot = (spatMode == 1) ? 1 : 2 * padS;
    const int oT = (x.T + padTF - kT) / sT + 1;
    const int oH = (x.H + padHtot - kH) / sH + 1;
    const int oW = (x.W + padHtot - kW) / sW + 1;
    if (oT <= 0 || oH <= 0 || oW <= 0) die("conv output dim <= 0");
    Tensor o = talloc(Cout, oT, oH, oW);
    float *wf = load_f32(wb, NULL);
    float *bf = load_f32(bb, NULL);
    wubumm_vk_buf_t *bw = wubumm_vk_buf_create(VK, (size_t)Cin * Cout * kT * kH * kW * sizeof(float), 0);
    wubumm_vk_buf_t *bb2 = wubumm_vk_buf_create(VK, (size_t)Cout * sizeof(float), 0);
    wubumm_vk_buf_upload(VK, bw, wf, (size_t)Cin * Cout * kT * kH * kW * sizeof(float));
    wubumm_vk_buf_upload(VK, bb2, bf, (size_t)Cout * sizeof(float));
    free(wf); free(bf);
    uint32_t p[14] = {(uint32_t)Cin, (uint32_t)Cout,
                      (uint32_t)x.T, (uint32_t)x.H, (uint32_t)x.W,
                      (uint32_t)sT, (uint32_t)sH, (uint32_t)sW,
                      (uint32_t)kT, (uint32_t)kH, (uint32_t)kW,
                      (uint32_t)padTF, (uint32_t)padS, (uint32_t)spatMode};
    wubumm_vk_buf_t *bufs[4] = {x.b, bw, bb2, o.b};
    uint32_t total = (uint32_t)((int64_t)Cout * oT * oH * oW);
    wubumm_vk_dispatch(VK, SH_CONV, bufs, 4, p, 14, (total + 255u) / 256u, 1, 1);
    wubumm_vk_wait(VK);
    wubumm_vk_buf_destroy(VK, bw);
    wubumm_vk_buf_destroy(VK, bb2);
    return o;
}

/* Per-frame GroupNorm (32 groups) + optional SiLU. */
static Tensor gnorm_silu(Tensor x, const char *wname, const char *bname, int silu) {
    char wb[320], bb[320];
    snprintf(wb, sizeof wb, "%s.weight", wname);
    snprintf(bb, sizeof bb, "%s.bias", bname);
    const int GROUPS = 32;
    if (x.C % GROUPS) die("gnorm channels not divisible by 32");
    Tensor o = talloc(x.C, x.T, x.H, x.W);
    wubumm_vk_buf_t *bmean = wubumm_vk_buf_create(VK, (size_t)x.T * GROUPS * sizeof(float), 0);
    wubumm_vk_buf_t *brstd = wubumm_vk_buf_create(VK, (size_t)x.T * GROUPS * sizeof(float), 0);
    float *gw = load_f32(wb, NULL);
    float *gb = load_f32(bb, NULL);
    wubumm_vk_buf_t *bgw = wubumm_vk_buf_create(VK, (size_t)x.C * sizeof(float), 0);
    wubumm_vk_buf_t *bgb = wubumm_vk_buf_create(VK, (size_t)x.C * sizeof(float), 0);
    wubumm_vk_buf_upload(VK, bgw, gw, (size_t)x.C * sizeof(float));
    wubumm_vk_buf_upload(VK, bgb, gb, (size_t)x.C * sizeof(float));
    free(gw); free(gb);
    uint32_t ps[5] = {(uint32_t)x.C, (uint32_t)x.T, (uint32_t)x.H, (uint32_t)x.W, GROUPS};
    wubumm_vk_buf_t *bs[3] = {x.b, bmean, brstd};
    wubumm_vk_dispatch(VK, SH_GNS, bs, 3, ps, 5, (uint32_t)(x.T * GROUPS), 1, 1);
    wubumm_vk_wait(VK);
    if (getenv("H3_ENC_DEBUG_GN")) {
        float mn[8], rs[8];
        wubumm_vk_buf_download(VK, bmean, mn, sizeof mn);
        wubumm_vk_buf_download(VK, brstd, rs, sizeof rs);
        fprintf(stderr, "[gn-debug] C%d T%d %dx%d mean0=%.6f rstd0=%.4f mean1=%.6f rstd1=%.4f\n",
                x.C, x.T, x.H, x.W, mn[0], rs[0], mn[1], rs[1]);
    }
    uint32_t pa[7] = {(uint32_t)x.C, (uint32_t)x.T, (uint32_t)x.H, (uint32_t)x.W, GROUPS,
                      (uint32_t)silu, (uint32_t)((int64_t)x.C * x.T * x.H * x.W)};
    wubumm_vk_buf_t *ba[6] = {x.b, bmean, brstd, bgw, bgb, o.b};
    uint32_t total = pa[6];
    wubumm_vk_dispatch(VK, SH_GNA, ba, 6, pa, 7, (total + 255u) / 256u, 1, 1);
    wubumm_vk_wait(VK);
    wubumm_vk_buf_destroy(VK, bmean); wubumm_vk_buf_destroy(VK, brstd);
    wubumm_vk_buf_destroy(VK, bgw); wubumm_vk_buf_destroy(VK, bgb);
    return o;
}

/* Residual add: out = a + b (same shape). */
static Tensor add_tensors(Tensor a, Tensor b) {
    if (a.C != b.C || a.T != b.T || a.H != b.H || a.W != b.W) die("add shape mismatch");
    Tensor o = talloc(a.C, a.T, a.H, a.W);
    uint32_t n = (uint32_t)((int64_t)a.C * a.T * a.H * a.W);
    uint32_t p[4] = {n, 0, 0, 0};
    wubumm_vk_buf_t *bufs[3] = {a.b, b.b, o.b};
    wubumm_vk_dispatch(VK, SH_ADD, bufs, 3, p, 4, (n + 63u) / 64u, 1, 1);
    wubumm_vk_wait(VK);
    return o;
}

static void pjoin(char *dst, size_t cap, const char *pre, const char *suf) {
    snprintf(dst, cap, "%s.%s", pre, suf);
}

int main(int argc, char **argv) {
    if (argc < 7) {
        fprintf(stderr, "usage: %s <vae.safetensors> <in.f32 [3,T,H,W] 0..1> <out_latent.f32> <T> <H> <W>\n", argv[0]);
        return 2;
    }
    const char *ckpt = argv[1], *inpath = argv[2], *outpath = argv[3];
    const int T = atoi(argv[4]), H = atoi(argv[5]), W = atoi(argv[6]);
    if (T < 1 || H < 16 || W < 16 || (H % 16) || (W % 16)) die("bad geometry (H,W multiples of 16)");

    ST = wubumm_st_open(ckpt);
    if (!ST) die("st_open failed");
    VK = wubumm_vk2_create();
    if (!VK) die("vk create failed");
    SH_CONV = wubumm_vk_shader_id(VK, "h3_conv3d_shader");
    SH_GNS = wubumm_vk_shader_id(VK, "h3_gnorm3d_stats_shader");
    SH_GNA = wubumm_vk_shader_id(VK, "h3_gnorm3d_apply_shader");
    SH_ADD = wubumm_vk_shader_id(VK, "elementwise_add_shader");
    if (SH_CONV < 0 || SH_GNS < 0 || SH_GNA < 0 || SH_ADD < 0) die("shader resolution failed");

    /* input pixels [0,1] -> _normalize_pixels: (x - ImageNet mean)/std per channel */
    static const float PM[3] = {0.485f, 0.456f, 0.406f};
    static const float PS[3] = {0.229f, 0.224f, 0.225f};
    const int64_t in_elems = (int64_t)3 * T * H * W;
    float *host = malloc((size_t)in_elems * sizeof(float));
    FILE *fi = fopen(inpath, "rb");
    if (!fi) die("open input");
    if (fread(host, sizeof(float), (size_t)in_elems, fi) != (size_t)in_elems) die("short input read");
    fclose(fi);
    for (int c = 0; c < 3; c++)
        for (int64_t i = 0; i < (int64_t)T * H * W; i++) {
            float v = host[(size_t)c * T * H * W + i];
            host[(size_t)c * T * H * W + i] = (v - PM[c]) / PS[c];
        }
    Tensor x = talloc(3, T, H, W);
    wubumm_vk_buf_upload(VK, x.b, host, (size_t)in_elems * sizeof(float));
    free(host);

    /* conv_in: k=3 causal (temporal front pad 2, spatial reflect 1) */
    Tensor cur = conv3d(x, "encoder.conv_in", "encoder.conv_in", 1, 1, 1, 2, 1, 0);
    tfree(&x);
    dump_stage("conv_in", cur);
    fprintf(stderr, "[enc] conv_in -> C%d T%d %dx%d\n", cur.C, cur.T, cur.H, cur.W);

    for (int lvl = 0; lvl < 16; lvl++) {
        char probe[320];
        snprintf(probe, sizeof probe, "encoder.down.%d.block.0.conv1.weight", lvl);
        if (!wubumm_st_find(ST, probe)) break;
        for (int blk = 0; blk < 16; blk++) {
            char pre[256];
            snprintf(pre, sizeof pre, "encoder.down.%d.block.%d", lvl, blk);
            char pw[320];
            snprintf(pw, sizeof pw, "%s.conv1.weight", pre);
            if (!wubumm_st_find(ST, pw)) break;
            char mod[320], sub[320];
            snprintf(mod, sizeof mod, "%s.norm1", pre);
            Tensor h1 = gnorm_silu(cur, mod, mod, 1);
            if (lvl == 0 && blk == 0) dump_stage("blk_gn1", h1);
            pjoin(sub, sizeof sub, pre, "conv1");
            Tensor h2 = conv3d(h1, sub, sub, 1, 1, 1, 2, 1, 0);
            tfree(&h1);
            snprintf(mod, sizeof mod, "%s.norm2", pre);
            Tensor h3 = gnorm_silu(h2, mod, mod, 1);
            if (lvl == 0 && blk == 0) { dump_stage("blk_conv1", h2); dump_stage("blk_gn2", h3); }
            tfree(&h2);
            pjoin(sub, sizeof sub, pre, "conv2");
            Tensor h4 = conv3d(h3, sub, sub, 1, 1, 1, 2, 1, 0);
            tfree(&h3);
            if (lvl == 0 && blk == 0) dump_stage("blk_conv2", h4);
            char nin[320];
            snprintf(nin, sizeof nin, "%s.nin_shortcut.weight", pre);
            Tensor out;
            if (wubumm_st_find(ST, nin)) {
                pjoin(sub, sizeof sub, pre, "nin_shortcut");
                Tensor sc = conv3d(cur, sub, sub, 1, 1, 1, 0, 0, 0);
                out = add_tensors(h4, sc);
                tfree(&sc);
            } else {
                out = add_tensors(h4, cur);
            }
            tfree(&h4);
            tfree(&cur);
            cur = out;
            { char dn2[64]; snprintf(dn2, sizeof dn2, "L%dB%d", lvl, blk); dump_stage(dn2, cur); }
            fprintf(stderr, "[enc] L%dB%d -> C%d T%d %dx%d\n", lvl, blk, cur.C, cur.T, cur.H, cur.W);
        }
        char ds[320];
        snprintf(ds, sizeof ds, "encoder.down.%d.downsample.conv.weight", lvl);
        const st_tensor_info_t *dti = wubumm_st_find(ST, ds);
        if (dti) {
            /* strides derived from shape ratio: out dims computed in conv3d via sT/sH;
               Downsample3D config: space stride 2 (levels 0..3), time stride from level:
               derive after first conv by probing output: try (t_stride,2,2) with
               t_stride = (dti shape[2]==3) ? level time_down : 1 -- read from level index
               via the reference config table is NOT derivable from shapes alone, so probe:
               time_down[l] is in {1,2}; spatial is 2 whenever a downsample exists here. */
            static const int TDOWN[6] = {1, 2, 2, 1, 1, 1}; /* reference time_down config (vae.py:337); NOT in tensor shapes -- loud via oracle gate */
            int ts = (lvl < 6) ? TDOWN[lvl] : 1;
            char dmod[320];
            snprintf(dmod, sizeof dmod, "encoder.down.%d.downsample.conv", lvl);
            Tensor dn = conv3d(cur, dmod, dmod, ts, 2, 2, 2, 0, 1);
            tfree(&cur);
            cur = dn;
            { char dn2[64]; snprintf(dn2, sizeof dn2, "L%ddown", lvl); dump_stage(dn2, cur); }
            fprintf(stderr, "[enc] L%d downsample -> C%d T%d %dx%d\n", lvl, cur.C, cur.T, cur.H, cur.W);
        }
    }

    Tensor hn = gnorm_silu(cur, "encoder.norm_out", "encoder.norm_out", 1);
    tfree(&cur);
    dump_stage("norm_out", hn);
    Tensor mo = conv3d(hn, "encoder.conv_out", "encoder.conv_out", 1, 1, 1, 2, 1, 0);
    tfree(&hn);
    dump_stage("conv_out", mo);
    Tensor mq = conv3d(mo, "quant_conv", "quant_conv", 1, 1, 1, 0, 0, 0);
    tfree(&mo);
    dump_stage("moments", mq);
    if (mq.C != 48) die("moments channels != 48");

    const int oT = mq.T, oH = mq.H, oW = mq.W;
    const int64_t mn = (int64_t)48 * oT * oH * oW;
    float *mh = malloc((size_t)mn * sizeof(float));
    wubumm_vk_buf_download(VK, mq.b, mh, (size_t)mn * sizeof(float));
    tfree(&mq);

    static const float LM[24] = {0.858090341091156f, -0.9606591463088989f, 1.0661640167236328f, -0.5090325474739075f, -0.2727581858634949f, -1.3675414323806763f, -0.2553254961967468f, -0.26907554268836975f, -0.5376840829849243f, -0.0464097298681736f, 0.6657370328903198f, 0.19690127670764923f, -0.5460608005523682f, -0.4035342037677765f, -0.23683024942874908f, 0.25928452610969543f, -0.30133944749832153f, 0.211341992020607f, -1.1206848621368408f, 0.3581933379173279f, -0.04225143790245056f, 0.2604829967021942f, 0.22864092886447906f, 0.7056031823158264f};
    static const float LS[24] = {1.2223774194717407f, 1.2767263650894165f, 1.68317747116088865f, 1.7549455165863037f, 1.5636216402053833f, 2.194143533706665f, 0.9653137922286987f, 1.0569885969161987f, 0.841948926448822f, 0.7729952931404114f, 1.8955937623977661f, 0.946841835975647f, 0.7996809482574463f, 0.44988900423049927f, 0.7197399735450745f, 0.6936293244361877f, 2.961095094680786f, 2.7694199085235596f, 3.0496184825897217f, 2.1088054180145265f, 3.276226282119751f, 3.1627357006073f, 2.2816812992095947f, 2.6127843856811525f};
    float *lat = malloc((size_t)24 * oT * oH * oW * sizeof(float));
    for (int c = 0; c < 24; c++)
        for (int64_t i = 0; i < (int64_t)oT * oH * oW; i++) {
            float mean = mh[(size_t)c * oT * oH * oW + i];
            lat[(size_t)c * oT * oH * oW + i] = (mean - LM[c]) / LS[c];
        }
    free(mh);
    FILE *fo = fopen(outpath, "wb");
    if (!fo) die("open output");
    fwrite(lat, sizeof(float), (size_t)24 * oT * oH * oW, fo);
    fclose(fo);
    free(lat);
    fprintf(stderr, "[enc] latent [24][%d][%d][%d] -> %s\n", oT, oH, oW, outpath);
    return 0;
}
