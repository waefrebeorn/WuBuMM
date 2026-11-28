/*
 * c_h3_audio_enc_st.c - parity harness for the H3 audio VAE ENCODER trunk.
 *
 * Drives src/wubumm_h3_audio_enc.c one stage at a time and diffs against the reference dumps
 * produced by tools/h3_audio_enc_ref.py (build/enc/ref_enc_<tag>.bin), which carry the same
 * {int32 C, int32 T, float32[]} header the decoder harness already uses.
 *
 * "It compiles" is not evidence: every stage prints rms and cosine against the reference, and
 * the exit code is non-zero if any stage is below 0.999 cosine.
 *
 * Usage: c_h3_audio_enc_st.exe <ckpt.safetensors> <refdir> <outdir>
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "wubumm_h3_audio_enc.h"
#include "wubumm_h3_conv.h"
#include "wubumm_h3_snake.h"
#include "wubumm_safetensors.h"

static h3_audio_encoder_t enc;
static h3_enc_pre_t pre;
static const int DIL[3] = {1, 3, 9};

static float *take(wubumm_st_t *st, const char *name, int64_t expect, int *bad) {
    int64_t n = 0;
    float *p = wubumm_st_get_f32(st, name, &n);
    if (!p) {
        fprintf(stderr, "MISSING %s\n", name);
        *bad = 1;
        return NULL;
    }
    if (expect > 0 && n != expect) {
        fprintf(stderr, "SIZE %s: got %lld want %lld\n", name, (long long)n, (long long)expect);
        *bad = 1;
    }
    return p;
}

/* ---- reference dump I/O: {int32 C, int32 T, float32[C*T]} ---- */
typedef struct { int ch, T; float *d; } ref_t;

static ref_t ref_load(const char *dir, const char *tag) {
    ref_t r = {0, 0, NULL};
    char path[512];
    snprintf(path, sizeof(path), "%s/ref_enc_%s.bin", dir, tag);
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "no ref %s\n", path); return r; }
    if (fread(&r.ch, 4, 1, f) != 1 || fread(&r.T, 4, 1, f) != 1) { fclose(f); return r; }
    size_t n = (size_t)r.ch * r.T;
    r.d = (float *)malloc(n * sizeof(float));
    if (r.d && fread(r.d, sizeof(float), n, f) != n) { free(r.d); r.d = NULL; }
    fclose(f);
    return r;
}

static void dump(const char *dir, const char *tag, const float *v, int ch, int T) {
    char path[512];
    snprintf(path, sizeof(path), "%s/c_enc_%s.bin", dir, tag);
    FILE *f = fopen(path, "wb");
    if (!f) { fprintf(stderr, "cannot write %s\n", path); return; }
    fwrite(&ch, 4, 1, f);
    fwrite(&T, 4, 1, f);
    fwrite(v, sizeof(float), (size_t)ch * T, f);
    fclose(f);
}

/* cosine + rms, computed in double so the comparison is not itself the error */
static int cmp(const char *tag, const float *c, int ch, int T, const char *refdir) {
    ref_t r = ref_load(refdir, tag);
    if (!r.d) return 1;
    if (r.ch != ch || r.T != T) {
        printf("  %-10s SHAPE MISMATCH c[%d,%d] ref[%d,%d]\n", tag, ch, T, r.ch, r.T);
        free(r.d);
        return 1;
    }
    size_t n = (size_t)ch * T;
    double dot = 0, nc = 0, nr = 0, md = 0, rc = 0, rr = 0;
    for (size_t i = 0; i < n; i++) {
        double a = c[i], b = r.d[i];
        dot += a * b; nc += a * a; nr += b * b;
        double d = fabs(a - b); if (d > md) md = d;
        rc += a * a; rr += b * b;
    }
    double cos = (nc > 0 && nr > 0) ? dot / (sqrt(nc) * sqrt(nr)) : 0.0;
    printf("  %-10s [%5d,%6d]  cos %.9f  rms C %.6f ref %.6f  max|d| %.3e\n",
           tag, ch, T, cos, sqrt(rc / n), sqrt(rr / n), md);
    free(r.d);
    return (cos < 0.999) ? 1 : 0;
}


/* Latent normalisation constants shipped in models/minimax_h3/audio_vae.py (LATENTS_MEAN/STD).
 * They are NOT in the checkpoint: the decoder multiplies by std and adds mean, so the encoder has
 * to invert exactly these numbers or every latent is quietly wrong. */
static const float LAT_MEAN[32] = {
    -0.020211687488382354f, 0.3876466479950502f, -0.04398279799186767f, -0.28591514936373f,
     0.08179686214561671f, -0.35782641352446604f, 0.040623809960919084f, -0.01552534501956604f,
    -0.223362481667332f, 0.1821006842509091f, 0.2941778783780663f, -0.07901167601970885f,
    -0.056815072777201f, -0.3699028221860095f, -0.31616315591624855f, 0.5905951377425391f,
    -0.052139568068853864f, 0.013673160263486295f, -0.03691647864630577f, 0.09732660653298163f,
    -0.3394662328788498f, -0.30685677538541667f, -0.24504598907458763f, -0.034698524462007344f,
     0.02868032184767538f, -0.21217779266454084f, -0.1678263169941987f, 0.3221287889040614f,
    -0.1223055851554907f, 0.4356604928128464f, -0.0502599202236253f, 0.3979258376211797f,
};
static const float LAT_STD[32] = {
    1.6895524230479284f, 2.76263727217653f, 1.7945344281264435f, 1.6801681847309828f,
    1.6390226546605453f, 2.7788298348882177f, 1.7659090095747236f, 1.6199757612137327f,
    2.6336525640336896f, 1.8539356672817833f, 2.5056497896915633f, 1.811019237886178f,
    1.9579657790720237f, 1.6685498243529284f, 1.4922469314453364f, 3.298670198067373f,
    1.9491804496832168f, 1.8720003270431442f, 1.8334080103291832f, 1.6488070416529093f,
    1.6176957696319716f, 1.9131449234774398f, 1.5695245398428617f, 1.6943659940418612f,
    1.8318420762504692f, 1.5540637421583379f, 1.9344930328968526f, 1.599198216109855f,
    1.718045989838149f, 1.6307219190837705f, 1.8661226051202384f, 1.5613768203168363f,
};

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s <ckpt.safetensors> <refdir> <outdir>\n", argv[0]);
        return 2;
    }
    const char *ckpt = argv[1], *refdir = argv[2], *outdir = argv[3];
    wubumm_st_t *st = wubumm_st_open(ckpt);
    if (!st) { fprintf(stderr, "cannot open %s\n", ckpt); return 1; }

    memset(&enc, 0, sizeof(enc));
    int bad = 0;
    char nm[192];

    enc.conv0_v = take(st, "encoder.block.0.weight_v", 64 * 1 * 7, &bad);
    enc.conv0_g = take(st, "encoder.block.0.weight_g", 64, &bad);
    enc.conv0_b = take(st, "encoder.block.0.bias", 64, &bad);

    for (int s = 0; s < 5; s++) {
        h3_enc_block_t *b = &enc.blk[s];
        b->dim_out = 128 << s;              /* 128,256,512,1024,2048 */
        b->dim_in = b->dim_out / 2;
        b->stride = (s == 0) ? 2 : (s <= 2 ? 4 : 5);
        const int ci = b->dim_in;
        for (int r = 0; r < 3; r++) {
            h3_enc_resunit_t *u = &b->ru[r];
            snprintf(nm, sizeof(nm), "encoder.block.%d.block.%d.block.0.alpha", s + 1, r);
            u->a1 = take(st, nm, ci, &bad);
            snprintf(nm, sizeof(nm), "encoder.block.%d.block.%d.block.1.weight_v", s + 1, r);
            u->v1 = take(st, nm, (int64_t)ci * ci * 7, &bad);
            snprintf(nm, sizeof(nm), "encoder.block.%d.block.%d.block.1.weight_g", s + 1, r);
            u->g1 = take(st, nm, ci, &bad);
            snprintf(nm, sizeof(nm), "encoder.block.%d.block.%d.block.1.bias", s + 1, r);
            u->b1 = take(st, nm, ci, &bad);
            snprintf(nm, sizeof(nm), "encoder.block.%d.block.%d.block.2.alpha", s + 1, r);
            u->a2 = take(st, nm, ci, &bad);
            snprintf(nm, sizeof(nm), "encoder.block.%d.block.%d.block.3.weight_v", s + 1, r);
            u->v2 = take(st, nm, (int64_t)ci * ci, &bad);
            snprintf(nm, sizeof(nm), "encoder.block.%d.block.%d.block.3.weight_g", s + 1, r);
            u->g2 = take(st, nm, ci, &bad);
            snprintf(nm, sizeof(nm), "encoder.block.%d.block.%d.block.3.bias", s + 1, r);
            u->b2 = take(st, nm, ci, &bad);
        }
        snprintf(nm, sizeof(nm), "encoder.block.%d.block.3.alpha", s + 1);
        b->a_out = take(st, nm, ci, &bad);
        snprintf(nm, sizeof(nm), "encoder.block.%d.block.4.weight_v", s + 1);
        b->v = take(st, nm, (int64_t)b->dim_out * ci * 2 * b->stride, &bad);
        snprintf(nm, sizeof(nm), "encoder.block.%d.block.4.weight_g", s + 1);
        b->g = take(st, nm, b->dim_out, &bad);
        snprintf(nm, sizeof(nm), "encoder.block.%d.block.4.bias", s + 1);
        b->b = take(st, nm, b->dim_out, &bad);
        fprintf(stderr, "[map] block %d: %d -> %d stride %d\n", s, ci, b->dim_out, b->stride);
    }
    enc.a_final = take(st, "encoder.block.6.alpha", 2048, &bad);
    enc.v_final = take(st, "encoder.block.7.weight_v", (int64_t)2048 * 2048 * 3, &bad);
    enc.g_final = take(st, "encoder.block.7.weight_g", 2048, &bad);
    enc.b_final = take(st, "encoder.block.7.bias", 2048, &bad);

    /* ---- pre_block + posterior heads ---- */
    pre.n1_w = take(st, "pre_block.norm1.weight", 2048, &bad);
    pre.n1_b = take(st, "pre_block.norm1.bias", 2048, &bad);
    pre.n3_w = take(st, "pre_block.norm3.weight", 2048, &bad);
    pre.n3_b = take(st, "pre_block.norm3.bias", 2048, &bad);
    pre.qkv_w = take(st, "pre_block.attn.qkv.weight", (int64_t)6144 * 2048, &bad);
    pre.q_bias = take(st, "pre_block.attn.q_bias", 2048, &bad);
    pre.v_bias = take(st, "pre_block.attn.v_bias", 2048, &bad);
    pre.attn_proj_w = take(st, "pre_block.attn.proj.weight", 32 * 32, &bad);
    pre.attn_proj_b = take(st, "pre_block.attn.proj.bias", 32, &bad);
    pre.proj_w = take(st, "pre_block.proj.weight", (int64_t)32 * 2048, &bad);
    pre.proj_b = take(st, "pre_block.proj.bias", 32, &bad);
    pre.n2_w = take(st, "pre_block.norm2.weight", 32, &bad);
    pre.n2_b = take(st, "pre_block.norm2.bias", 32, &bad);
    pre.nm_w = take(st, "pre_block.mlp.norm.weight", 32, &bad);
    pre.nm_b = take(st, "pre_block.mlp.norm.bias", 32, &bad);
    pre.w0_w = take(st, "pre_block.mlp.w0.weight", 64 * 32, &bad);
    pre.w0_b = take(st, "pre_block.mlp.w0.bias", 64, &bad);
    pre.w1_w = take(st, "pre_block.mlp.w1.weight", 64 * 32, &bad);
    pre.w1_b = take(st, "pre_block.mlp.w1.bias", 64, &bad);
    pre.w2_w = take(st, "pre_block.mlp.w2.weight", 32 * 64, &bad);
    pre.w2_b = take(st, "pre_block.mlp.w2.bias", 32, &bad);
    pre.mean_w = take(st, "mean_proj.weight", 32 * 32, &bad);
    pre.mean_b = take(st, "mean_proj.bias", 32, &bad);
    pre.logs_w = take(st, "logs_proj.weight", 32 * 32, &bad);
    pre.logs_b = take(st, "logs_proj.bias", 32, &bad);

    if (bad) { fprintf(stderr, "ABORT: weight map incomplete\n"); wubumm_st_close(st); return 1; }
    fprintf(stderr, "[map] all encoder weights mapped\n");

    ref_t in = ref_load(refdir, "input");
    if (!in.d) return 1;
    const int T = in.T;

    /* conv 1 -> 64, dumped as blk0 by the reference */
    int ch = 64;
    float *cur = (float *)malloc((size_t)ch * T * sizeof(float));
    h3_conv1d_weight_norm_forward(in.d, enc.conv0_v, enc.conv0_g, enc.conv0_b, cur,
                                  1, ch, 7, 1, 3, 1, T, 1);
    dump(outdir, "blk0", cur, ch, T);
    int fails = cmp("blk0", cur, ch, T, refdir);

    /* the five downsampling blocks, dumped as blk1..blk5; the Snake is blk6, final conv blk7 */
    int cur_T = T;
    for (int s = 0; s < 5; s++) {
        h3_enc_block_t *b = &enc.blk[s];
        int out_T = 0;
        size_t sc = h3_enc_block_scratch(b, cur_T);
        float *scratch = (float *)malloc(sc * sizeof(float));
        float *nxt = (float *)malloc((size_t)b->dim_out * (size_t)(cur_T + 8) * sizeof(float));
        if (!scratch || !nxt) { fprintf(stderr, "alloc fail\n"); return 1; }
        h3_enc_block_forward(b, cur, nxt, scratch, cur_T, &out_T);
        free(scratch); free(cur);
        cur = nxt; ch = b->dim_out; cur_T = out_T;
        snprintf(nm, sizeof(nm), "blk%d", s + 1);
        dump(outdir, nm, cur, ch, cur_T);
        fails += cmp(nm, cur, ch, cur_T, refdir);
    }

    /* Snake1d(2048) -> blk6 */
    float *sn = (float *)malloc((size_t)ch * cur_T * sizeof(float));
    h3_snake_forward(cur, sn, enc.a_final, ch, cur_T);
    dump(outdir, "blk6", sn, ch, cur_T);
    fails += cmp("blk6", sn, ch, cur_T, refdir);

    /* final conv 2048 -> 2048 k=3 pad=1 -> blk7 */
    float *fin = (float *)malloc((size_t)2048 * cur_T * sizeof(float));
    h3_conv1d_weight_norm_forward(sn, enc.v_final, enc.g_final, enc.b_final, fin,
                                  2048, 2048, 3, 1, 1, 1, cur_T, 1);
    dump(outdir, "blk7", fin, 2048, cur_T);
    fails += cmp("blk7", fin, 2048, cur_T, refdir);

    /* ---- pre_block: [2048,T] -> [32,T], plus the two posterior heads ---- */
    {
        const int C = 32, TT = cur_T;
        float *lat = (float *)malloc((size_t)C * TT * sizeof(float));
        float *mn = (float *)malloc((size_t)C * TT * sizeof(float));
        float *lg = (float *)malloc((size_t)C * TT * sizeof(float));
        if (!lat || !mn || !lg) { fprintf(stderr, "alloc fail (pre)\n"); return 1; }
        h3_enc_pre_block_forward(&pre, fin, lat, mn, lg, TT);
        dump(outdir, "preblock", lat, C, TT);
        fails += cmp("preblock", lat, C, TT, refdir);
        dump(outdir, "mean", mn, C, TT);
        fails += cmp("mean", mn, C, TT, refdir);
        dump(outdir, "logs", lg, C, TT);
        fails += cmp("logs", lg, C, TT, refdir);
        free(lat); free(mn); free(lg);
    }

    /* ---- full end-to-end encode(): right_pad -> trunk -> pre_block -> mean -> normalise ---- */
    {
        const float *chans[1] = { in.d };
        float *lat = NULL;
        int lf = 0;
        if (h3_audio_encode(&enc, &pre, chans, 1, T, LAT_MEAN, LAT_STD, &lat, &lf) == 0) {
            dump(outdir, "latents1", lat, 32, lf);
            fprintf(stderr, "[enc] full encode -> [32, %d] normalised latents\n", lf);
            free(lat);
        } else {
            fprintf(stderr, "[enc] encode failed\n");
            fails++;
        }
    }

    printf("\n%s  (%d stage(s) below cos 0.999)\n", fails ? "ENCODER: FAIL" : "ENCODER: 1:1", fails);
    free(sn); free(fin); free(cur); free(in.d);
    wubumm_st_close(st);
    return fails ? 1 : 0;
}
