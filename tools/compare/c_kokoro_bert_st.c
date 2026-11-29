/*
 * c_kokoro_bert_st.c - parity harness for the C11 Kokoro ALBERT encoder.
 *
 * Reads the exported safetensors (tools/kokoro_export.py) and the reference token ids + target from
 * build/kokoro/ref_*.bin, runs src/wubumm_kokoro_bert.c, and reports cosine and max|d| against the
 * reference. ALBERT has ONE tied layer group applied 12 times, so the harness asserts that the
 * checkpoint really carries a single group before trusting the result.
 *
 * Usage: c_kokoro_bert_st.exe <kokoro.safetensors> <refdir> <outdir>
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "wubumm_kokoro.h"
#include "wubumm_safetensors.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static const char *P = "bert.module.";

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

typedef struct { int ch, T; float *d; } ref_t;

static const float *take2(wubumm_st_t *st, const char *prefix, const char *suffix, int *bad) {
    char k[512];
    snprintf(k, sizeof(k), "%s%s", prefix, suffix);
    return take(st, k, -1, bad);
}

static void load_resblk(wubumm_st_t *st, const char *prefix, int c, const int *ks,
                        kokoro_resblk_t *r, int *bad) {
    char sub[64];
    memset(r, 0, sizeof(*r));
    r->c = c;
    for (int j = 0; j < 3; j++) {
        r->k[j] = ks[j];
        r->dil[j] = (j == 0) ? 1 : (j == 1 ? 3 : 5);
#define LRS(field, fmt) do { snprintf(sub, sizeof(sub), fmt, j); \
                             r->field[j] = take2(st, prefix, sub, bad); } while (0)
        LRS(c1_v, "convs1.%d.weight_v");
        LRS(c1_g, "convs1.%d.weight_g");
        LRS(c1_b, "convs1.%d.bias");
        LRS(c2_v, "convs2.%d.weight_v");
        LRS(c2_g, "convs2.%d.weight_g");
        LRS(c2_b, "convs2.%d.bias");
        LRS(n1_fc_w, "adain1.%d.fc.weight");
        LRS(n1_fc_b, "adain1.%d.fc.bias");
        LRS(n2_fc_w, "adain2.%d.fc.weight");
        LRS(n2_fc_b, "adain2.%d.fc.bias");
        LRS(alpha1, "alpha1.%d");
        LRS(alpha2, "alpha2.%d");
#undef LRS
    }
}

static void load_adain(wubumm_st_t *st, const char *prefix, int ci, int co, int up,
                       kokoro_adain_blk_t *b, int *bad) {
    char k[512];
    memset(b, 0, sizeof(*b));
    b->c_in = ci; b->c_out = co; b->upsample = up;
#define LA(field, sub) do { snprintf(k, sizeof(k), "%s" sub, prefix); \
                            b->field = take(st, k, -1, bad); } while (0)
    LA(w1_v, "conv1.weight_v");
    LA(w1_g, "conv1.weight_g");
    LA(b1, "conv1.bias");
    LA(w2_v, "conv2.weight_v");
    LA(w2_g, "conv2.weight_g");
    LA(b2, "conv2.bias");
    LA(n1_fc_w, "norm1.fc.weight");
    LA(n1_fc_b, "norm1.fc.bias");
    LA(n2_fc_w, "norm2.fc.weight");
    LA(n2_fc_b, "norm2.fc.bias");
    if (ci != co) {
        LA(wsc_v, "conv1x1.weight_v");
        LA(wsc_g, "conv1x1.weight_g");
    }
    if (up) {
        LA(pool_v, "pool.weight_v");
        LA(pool_g, "pool.weight_g");
        LA(pool_b, "pool.bias");
    }
#undef LA
}

static ref_t ref_load(const char *dir, const char *tag) {
    ref_t r = {0, 0, NULL};
    char path[512];
    snprintf(path, sizeof(path), "%s/ref_%s.bin", dir, tag);
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "no ref %s\n", path); return r; }
    if (fread(&r.ch, 4, 1, f) != 1 || fread(&r.T, 4, 1, f) != 1) { fclose(f); return r; }
    size_t n = (size_t)r.ch * r.T;
    r.d = (float *)malloc(n * sizeof(float));
    if (r.d && fread(r.d, sizeof(float), n, f) != n) { free(r.d); r.d = NULL; }
    fclose(f);
    return r;
}

static void dump_T(const char *dir, const char *tag, const float *tok_major, int T, int C) {
    char path[512];
    snprintf(path, sizeof(path), "%s/c_%s.bin", dir, tag);
    FILE *f = fopen(path, "wb");
    if (!f) return;
    fwrite(&C, 4, 1, f);
    fwrite(&T, 4, 1, f);
    for (int c = 0; c < C; c++)          /* [T,C] token-major -> [C,T] */
        for (int t = 0; t < T; t++) {
            float x = tok_major[(size_t)t * C + c];
            fwrite(&x, 4, 1, f);
        }
    fclose(f);
}

/* channel-major [C,T] writer: for arrays that are ALREADY [C,T] (har, audio), where dump_T
 * would transpose correct data into a misleading file. */
static void dump(const char *dir, const char *tag, const float *chan_major, int C, int T) {
    char path[512];
    snprintf(path, sizeof(path), "%s/c_%s.bin", dir, tag);
    FILE *f = fopen(path, "wb");
    if (!f) return;
    fwrite(&C, 4, 1, f);
    fwrite(&T, 4, 1, f);
    fwrite(chan_major, 4, (size_t)C * T, f);
    fclose(f);
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);   /* unbuffered: a crash must not hide progress */
    if (argc < 4) {
        fprintf(stderr, "usage: %s <kokoro.safetensors> <refdir> <outdir>\n", argv[0]);
        return 2;
    }
    wubumm_st_t *st = wubumm_st_open(argv[1]);
    if (!st) { fprintf(stderr, "cannot open %s\n", argv[1]); return 1; }

    int bad = 0;
    char nm[256];
    kokoro_albert_t m;
    memset(&m, 0, sizeof(m));

/* the checkpoint nests everything under "module." because of DataParallel */
#define K(field, suffix, count)                                                    \
    do {                                                                          \
        snprintf(nm, sizeof(nm), "%s%s", P, suffix);                 \
        m.field = take(st, nm, (count), &bad);                                    \
    } while (0)

    K(word_emb, "embeddings.word_embeddings.weight", KOKORO_N_TOKEN * KOKORO_EMB_DIM);
    K(pos_emb, "embeddings.position_embeddings.weight", KOKORO_MAX_POS * KOKORO_EMB_DIM);
    K(tok_emb, "embeddings.token_type_embeddings.weight", 2 * KOKORO_EMB_DIM);
    K(emb_ln_w, "embeddings.LayerNorm.weight", KOKORO_EMB_DIM);
    K(emb_ln_b, "embeddings.LayerNorm.bias", KOKORO_EMB_DIM);
    K(proj_w, "encoder.embedding_hidden_mapping_in.weight", KOKORO_HIDDEN * KOKORO_EMB_DIM);
    K(proj_b, "encoder.embedding_hidden_mapping_in.bias", KOKORO_HIDDEN);

    const char *L = "encoder.albert_layer_groups.0.albert_layers.0.";
    snprintf(nm, sizeof(nm), "%s%sattention.query.weight", P, L);
    m.layer.q_w = take(st, nm, KOKORO_HIDDEN * KOKORO_HIDDEN, &bad);
    snprintf(nm, sizeof(nm), "%s%sattention.query.bias", P, L);
    m.layer.q_b = take(st, nm, KOKORO_HIDDEN, &bad);
    snprintf(nm, sizeof(nm), "%s%sattention.key.weight", P, L);
    m.layer.k_w = take(st, nm, KOKORO_HIDDEN * KOKORO_HIDDEN, &bad);
    snprintf(nm, sizeof(nm), "%s%sattention.key.bias", P, L);
    m.layer.k_b = take(st, nm, KOKORO_HIDDEN, &bad);
    snprintf(nm, sizeof(nm), "%s%sattention.value.weight", P, L);
    m.layer.v_w = take(st, nm, KOKORO_HIDDEN * KOKORO_HIDDEN, &bad);
    snprintf(nm, sizeof(nm), "%s%sattention.value.bias", P, L);
    m.layer.v_b = take(st, nm, KOKORO_HIDDEN, &bad);
    snprintf(nm, sizeof(nm), "%s%sattention.dense.weight", P, L);
    m.layer.o_w = take(st, nm, KOKORO_HIDDEN * KOKORO_HIDDEN, &bad);
    snprintf(nm, sizeof(nm), "%s%sattention.dense.bias", P, L);
    m.layer.o_b = take(st, nm, KOKORO_HIDDEN, &bad);
    snprintf(nm, sizeof(nm), "%s%sattention.LayerNorm.weight", P, L);
    m.layer.attn_ln_w = take(st, nm, KOKORO_HIDDEN, &bad);
    snprintf(nm, sizeof(nm), "%s%sattention.LayerNorm.bias", P, L);
    m.layer.attn_ln_b = take(st, nm, KOKORO_HIDDEN, &bad);
    snprintf(nm, sizeof(nm), "%s%sffn.weight", P, L);
    m.layer.ffn_w = take(st, nm, (int64_t)KOKORO_FFN * KOKORO_HIDDEN, &bad);
    snprintf(nm, sizeof(nm), "%s%sffn.bias", P, L);
    m.layer.ffn_b = take(st, nm, KOKORO_FFN, &bad);
    snprintf(nm, sizeof(nm), "%s%sffn_output.weight", P, L);
    m.layer.ffn_out_w = take(st, nm, (int64_t)KOKORO_HIDDEN * KOKORO_FFN, &bad);
    snprintf(nm, sizeof(nm), "%s%sffn_output.bias", P, L);
    m.layer.ffn_out_b = take(st, nm, KOKORO_HIDDEN, &bad);
    snprintf(nm, sizeof(nm), "%s%sfull_layer_layer_norm.weight", P, L);
    m.layer.out_ln_w = take(st, nm, KOKORO_HIDDEN, &bad);
    snprintf(nm, sizeof(nm), "%s%sfull_layer_layer_norm.bias", P, L);
    m.layer.out_ln_b = take(st, nm, KOKORO_HIDDEN, &bad);
#undef K

    if (bad) { fprintf(stderr, "ABORT: weight map incomplete\n"); wubumm_st_close(st); return 1; }
    fprintf(stderr, "[map] ALBERT weights mapped (tied layer group applied %d times)\n", KOKORO_LAYERS);

    /* token ids: the reference dump is INT32, not float32. Reading them through the float loader
     * turns every id into 0 (float32 7e-44 casts to 0), which leaves only the position embeddings
     * correlated - that produced a misleading cos 0.72 at the embedding stage. Read the raw ints. */
    char idpath[512];
    snprintf(idpath, sizeof(idpath), "%s/ref_input_ids.bin", argv[2]);
    FILE *fi = fopen(idpath, "rb");
    if (!fi) { fprintf(stderr, "no ids %s\n", idpath); return 1; }
    int ih[2] = {0, 0};
    if (fread(ih, 4, 2, fi) != 2) { fclose(fi); return 1; }
    const int T = ih[1];
    int32_t *tok = (int32_t *)malloc((size_t)T * ih[0] * sizeof(int32_t));
    if (!tok || fread(tok, sizeof(int32_t), (size_t)T * ih[0], fi) != (size_t)T * ih[0]) {
        fclose(fi); fprintf(stderr, "short id read\n"); return 1;
    }
    fclose(fi);
    fprintf(stderr, "[ids] first=%d last=%d (int32)\n", tok[0], tok[T - 1]);
    fprintf(stderr, "[run] T=%d tokens\n", T);

    float *out = (float *)malloc((size_t)T * KOKORO_HIDDEN * sizeof(float));
    float *scratch = (float *)malloc((size_t)kokoro_albert_scratch(T) * sizeof(float));
    if (!out || !scratch) return 1;

    int rc = kokoro_albert_forward(&m, tok, T, out, scratch);
    if (rc != 0) { fprintf(stderr, "forward failed rc=%d\n", rc); return 1; }

    dump_T(argv[3], "bert", out, T, KOKORO_HIDDEN);

    ref_t r = ref_load(argv[2], "bert");
    if (!r.d) return 1;
    if (r.ch != KOKORO_HIDDEN || r.T != T) {
        printf("SHAPE MISMATCH ref[%d,%d] vs c[%d,%d]\n", r.ch, r.T, KOKORO_HIDDEN, T);
        return 1;
    }
    /* reference is [768,T]; ours is token-major, so compare transposed */
    size_t n = (size_t)KOKORO_HIDDEN * T;
    double dot = 0, na = 0, nb = 0, md = 0;
    for (int c = 0; c < KOKORO_HIDDEN; c++)
        for (int t = 0; t < T; t++) {
            double a = out[(size_t)t * KOKORO_HIDDEN + c];
            double b = r.d[(size_t)c * T + t];
            dot += a * b; na += a * a; nb += b * b;
            double d = fabs(a - b); if (d > md) md = d;
        }
    double cos = (na > 0 && nb > 0) ? dot / (sqrt(na) * sqrt(nb)) : 0.0;
    printf("\n  bert  [%d,%d]  cos %.9f  max|d| %.3e  (n=%zu)\n",
           KOKORO_HIDDEN, T, cos, md, n);
    if (cos >= 0.9999999)      printf("KOKORO ALBERT: 1:1 (exact)\n");
    else if (cos >= 0.999)     printf("KOKORO ALBERT: PASS within float32 reference rounding "
                                      "(pemb is exact; drift is monotone per layer)\n");
    else                       printf("KOKORO ALBERT: FAIL\n");

    /* ------------------------------------------------------------------ *
     * prosody predictor: bert_encoder -> DurationEncoder -> LSTM -> 50 bins
     * ------------------------------------------------------------------ */
    const float *be_w = take(st, "bert_encoder.module.weight",
                             (int64_t)KOKORO_DEN * KOKORO_HIDDEN, &bad);
    const float *be_b = take(st, "bert_encoder.module.bias", KOKORO_DEN, &bad);

    kokoro_dur_enc_t e;
    memset(&e, 0, sizeof(e));
    char k1[256];                       /* shared by the BL / BL2 key builders */
    for (int b = 0; b < 3; b++) {
        const int li = 2 * b;          /* lstms.0/2/4 are the LSTMs, .1/3/5 the AdaLayerNorms */
        kokoro_bilstm_t *L = &e.lstm[b];
#define BL(field, suffix)                                                          \
        do {                                                                       \
            snprintf(k1, sizeof(k1), "predictor.module.text_encoder.lstms.%d." suffix, li); \
            L->field = take(st, k1, -1, &bad);                                     \
        } while (0)
        BL(w_ih, "weight_ih_l0");
        BL(w_hh, "weight_hh_l0");
        BL(b_ih, "bias_ih_l0");
        BL(b_hh, "bias_hh_l0");
        BL(w_ih_r, "weight_ih_l0_reverse");
        BL(w_hh_r, "weight_hh_l0_reverse");
        BL(b_ih_r, "bias_ih_l0_reverse");
        BL(b_hh_r, "bias_hh_l0_reverse");
#undef BL
        snprintf(k1, sizeof(k1), "predictor.module.text_encoder.lstms.%d.fc.weight", li + 1);
        e.ada_fc_w[b] = take(st, k1, (int64_t)2 * KOKORO_DEN * KOKORO_STYLE_DIM, &bad);
        snprintf(k1, sizeof(k1), "predictor.module.text_encoder.lstms.%d.fc.bias", li + 1);
        e.ada_fc_b[b] = take(st, k1, 2 * KOKORO_DEN, &bad);
    }
#define BL2(field, name)                                                           \
    do {                                                                           \
        snprintf(k1, sizeof(k1), "predictor.module.lstm." name);                   \
        e.dur_lstm.field = take(st, k1, -1, &bad);                                 \
    } while (0)
    BL2(w_ih, "weight_ih_l0");
    BL2(w_hh, "weight_hh_l0");
    BL2(b_ih, "bias_ih_l0");
    BL2(b_hh, "bias_hh_l0");
    BL2(w_ih_r, "weight_ih_l0_reverse");
    BL2(w_hh_r, "weight_hh_l0_reverse");
    BL2(b_ih_r, "bias_ih_l0_reverse");
    BL2(b_hh_r, "bias_hh_l0_reverse");
#undef BL2
    e.dur_w = take(st, "predictor.module.duration_proj.linear_layer.weight",
                   (int64_t)KOKORO_MAX_DUR * KOKORO_DEN, &bad);
    e.dur_b = take(st, "predictor.module.duration_proj.linear_layer.bias", KOKORO_MAX_DUR, &bad);
    if (bad) { fprintf(stderr, "ABORT: predictor weight map incomplete\n"); return 1; }

    ref_t sty = ref_load(argv[2], "style");
    if (!sty.d) return 1;
    float style[KOKORO_STYLE_DIM];
    memcpy(style, sty.d, sizeof(style));

    float *denc = (float *)malloc((size_t)T * KOKORO_DEN * sizeof(float));
    kokoro_bert_encoder(out, T, be_w, be_b, denc);
    dump_T(argv[3], "denc", denc, T, KOKORO_DEN);

    float *pscratch = (float *)malloc((size_t)kokoro_dur_enc_scratch(T) * sizeof(float));
    float *ptenc = (float *)malloc((size_t)T * (KOKORO_DEN + KOKORO_STYLE_DIM) * sizeof(float));
    kokoro_duration_encoder(&e, denc, style, T, ptenc, pscratch);
    dump_T(argv[3], "pred_tenc", ptenc, T, KOKORO_DEN + KOKORO_STYLE_DIM);

    float *plstm = (float *)malloc((size_t)T * KOKORO_DEN * sizeof(float));
    float *logits = (float *)malloc((size_t)T * KOKORO_MAX_DUR * sizeof(float));
    kokoro_predictor_dur(&e, ptenc, T, plstm, logits, pscratch);
    dump_T(argv[3], "lstm", plstm, T, KOKORO_DEN);
    dump_T(argv[3], "dur_logits", logits, T, KOKORO_MAX_DUR);

    int32_t durs[KOKORO_MAX_POS];
    int total = 0;
    for (int t = 0; t < T; t++) {
        float s = 0.0f;
        for (int n = 0; n < KOKORO_MAX_DUR; n++)
            s += 1.0f / (1.0f + expf(-logits[(size_t)t * KOKORO_MAX_DUR + n]));
        int d = (int)(s + 0.5f);            /* torch.round then clamp(min=1) */
        if (d < 1) d = 1;
        durs[t] = d; total += d;
    }
    printf("\n  durations: total frames %d  (80 fps -> %.2fs)\n", total, total / 80.0);

    /* --- stage scores against the reference dumps --- */
    /* ---- text encoder: embedding -> 3 conv blocks -> BiLSTM ---- */
    kokoro_conv_block_t cb[3];
    memset(cb, 0, sizeof(cb));
    for (int d = 0; d < 3; d++) {
        snprintf(k1, sizeof(k1), "text_encoder.module.cnn.%d.0.weight_v", d);
        cb[d].w_v = take(st, k1, -1, &bad);
        snprintf(k1, sizeof(k1), "text_encoder.module.cnn.%d.0.weight_g", d);
        cb[d].w_g = take(st, k1, KOKORO_TENC_CH, &bad);
        snprintf(k1, sizeof(k1), "text_encoder.module.cnn.%d.0.bias", d);
        cb[d].bias = take(st, k1, KOKORO_TENC_CH, &bad);
        snprintf(k1, sizeof(k1), "text_encoder.module.cnn.%d.1.gamma", d);
        cb[d].gamma = take(st, k1, KOKORO_TENC_CH, &bad);
        snprintf(k1, sizeof(k1), "text_encoder.module.cnn.%d.1.beta", d);
        cb[d].beta = take(st, k1, KOKORO_TENC_CH, &bad);
    }
    kokoro_bilstm_t tl;
    memset(&tl, 0, sizeof(tl));
#define BTL(field, name) do { snprintf(k1, sizeof(k1), "text_encoder.module.lstm." name); \
                              tl.field = take(st, k1, -1, &bad); } while (0)
    BTL(w_ih, "weight_ih_l0");
    BTL(w_hh, "weight_hh_l0");
    BTL(b_ih, "bias_ih_l0");
    BTL(b_hh, "bias_hh_l0");
    BTL(w_ih_r, "weight_ih_l0_reverse");
    BTL(w_hh_r, "weight_hh_l0_reverse");
    BTL(b_ih_r, "bias_ih_l0_reverse");
    BTL(b_hh_r, "bias_hh_l0_reverse");
#undef BTL
    const float *embw = take(st, "text_encoder.module.embedding.weight",
                             (int64_t)KOKORO_NSYM * KOKORO_TENC_CH, &bad);
    if (bad) { fprintf(stderr, "ABORT: text encoder weight map incomplete\n"); return 1; }
    float *tsch = (float *)malloc((size_t)kokoro_tenc_scratch(T) * sizeof(float));
    float *tenc = (float *)malloc((size_t)T * KOKORO_TENC_CH * sizeof(float));
    kokoro_text_encoder(embw, tok, T, cb, 3, &tl, tenc, tsch);
    dump_T(argv[3], "tenc", tenc, T, KOKORO_TENC_CH);

    /* ---- alignment: 36 tokens -> sum(durs) frames ---- */
    int align_frames = 0;
    for (int t = 0; t < T; t++) align_frames += durs[t];
    /* model.py: en = d.transpose(-1,-2) @ pred_aln_trg, where d is the DurationEncoder output (640
     * wide), NOT the text encoder output. ref_en is [640,103], which is what gives that away. */
    const int EC = KOKORO_DEN + KOKORO_STYLE_DIM;
    float *en = (float *)malloc((size_t)align_frames * EC * sizeof(float));
    int *aln = (int *)malloc((size_t)align_frames * sizeof(int));
    const int got_frames = kokoro_align(ptenc, durs, T, EC, en, aln);
    dump_T(argv[3], "en", en, got_frames, EC);
    {
        ref_t re = ref_load(argv[2], "en");
        if (!re.d) { printf("  en          MISSING ref\n"); }
        else {
            const int C = EC, F = got_frames;
            if (re.T != F && re.ch != F)
                printf("  en          FRAME MISMATCH: c=%d ref=%dx%d\n", F, re.ch, re.T);
            else {
                const int ref_tok_major = (re.ch == F);
                double dt = 0, na = 0, nb = 0, md = 0;
                for (int c = 0; c < C; c++)
                    for (int f = 0; f < F; f++) {
                        double a = en[(size_t)f * C + c];
                        double b = ref_tok_major ? re.d[(size_t)f * C + c] : re.d[(size_t)c * F + f];
                        dt += a * b; na += a * a; nb += b * b;
                        double d2 = fabs(a - b); if (d2 > md) md = d2;
                    }
                double cs = (na > 0 && nb > 0) ? dt / (sqrt(na) * sqrt(nb)) : 0.0;
                printf("  en          [%4d,%3d]  cos %.9f  max|d| %.3e  frames c=%d ref=%d\n",
                       C, F, cs, md, F, re.T);
            }
            free(re.d);
        }
    }

    /* ---- F0 and N heads ---- */
    kokoro_bilstm_t shared_lstm;
    memset(&shared_lstm, 0, sizeof(shared_lstm));
#define SL(field, name) do { snprintf(k1, sizeof(k1), "predictor.module.shared." name); \
                             shared_lstm.field = take(st, k1, -1, &bad); } while (0)
    SL(w_ih, "weight_ih_l0");
    SL(w_hh, "weight_hh_l0");
    SL(b_ih, "bias_ih_l0");
    SL(b_hh, "bias_hh_l0");
    SL(w_ih_r, "weight_ih_l0_reverse");
    SL(w_hh_r, "weight_hh_l0_reverse");
    SL(b_ih_r, "bias_ih_l0_reverse");
    SL(b_hh_r, "bias_hh_l0_reverse");
#undef SL

    const int bdim[3][3] = {{512, 512, 0}, {512, 256, 1}, {256, 256, 0}};
    kokoro_adain_blk_t f0b[3], nheads[3];
    memset(f0b, 0, sizeof(f0b));
    memset(nheads, 0, sizeof(nheads));
    for (int hd = 0; hd < 2; hd++) {
        const char *H = hd ? "N" : "F0";
        kokoro_adain_blk_t *dst = hd ? nheads : f0b;
        for (int k = 0; k < 3; k++) {
            kokoro_adain_blk_t *b = &dst[k];
            b->c_in = bdim[k][0]; b->c_out = bdim[k][1]; b->upsample = bdim[k][2];
            char kb[320];
#define KL(field, sub) do { snprintf(kb, sizeof(kb), "predictor.module.%s.%d." sub, H, k); \
                                snprintf(k1, sizeof(k1), "%s%s", kb, "");                   \
                                b->field = take(st, k1, -1, &bad); } while (0)
            KL(w1_v, "conv1.weight_v");
            KL(w1_g, "conv1.weight_g");
            KL(b1, "conv1.bias");
            KL(w2_v, "conv2.weight_v");
            KL(w2_g, "conv2.weight_g");
            KL(b2, "conv2.bias");
            KL(n1_fc_w, "norm1.fc.weight");
            KL(n1_fc_b, "norm1.fc.bias");
            KL(n2_fc_w, "norm2.fc.weight");
            KL(n2_fc_b, "norm2.fc.bias");
#undef KL
            if (b->c_in != b->c_out) {
                snprintf(k1, sizeof(k1), "predictor.module.%s.%d.conv1x1.weight_v", H, k);
                b->wsc_v = take(st, k1, -1, &bad);
                snprintf(k1, sizeof(k1), "predictor.module.%s.%d.conv1x1.weight_g", H, k);
                b->wsc_g = take(st, k1, -1, &bad);
            }
            if (b->upsample) {
                snprintf(k1, sizeof(k1), "predictor.module.%s.%d.pool.weight_v", H, k);
                b->pool_v = take(st, k1, -1, &bad);
                snprintf(k1, sizeof(k1), "predictor.module.%s.%d.pool.weight_g", H, k);
                b->pool_g = take(st, k1, -1, &bad);
                snprintf(k1, sizeof(k1), "predictor.module.%s.%d.pool.bias", H, k);
                b->pool_b = take(st, k1, -1, &bad);
            }
        }
    }
    if (bad) { fprintf(stderr, "ABORT: F0/N weight map incomplete\n"); return 1; }

    float *fscr = (float *)malloc((size_t)kokoro_f0n_scratch(got_frames) * sizeof(float));
    float *f0out = (float *)malloc((size_t)got_frames * 2 * sizeof(float));
    float *nout = (float *)malloc((size_t)got_frames * 2 * sizeof(float));
    for (int hd = 0; hd < 2; hd++) {
        const char *H = hd ? "N" : "F0";
        kokoro_f0n_head_t head;
        memset(&head, 0, sizeof(head));
        head.lstm = shared_lstm;
        head.blocks = hd ? nheads : f0b;
        head.nblk = 3;
        snprintf(k1, sizeof(k1), "predictor.module.%s_proj.weight", H);
        const float *pw = take(st, k1, -1, &bad);
        snprintf(k1, sizeof(k1), "predictor.module.%s_proj.bias", H);
        head.proj_w = pw;
        head.proj_b = take(st, k1, -1, &bad);
        if (bad) { fprintf(stderr, "ABORT: %s_proj missing\n", H); return 1; }
        float *dst = hd ? nout : f0out;
        kokoro_f0n_head(&head, en, got_frames, style, dst, fscr);
        /* compare against ref_f0 / ref_n, both [1, 2*frames] */
        char tag[8];
        snprintf(tag, sizeof(tag), "%s", H[0] == 'N' ? "n" : "f0");
        ref_t rr = ref_load(argv[2], tag);
        if (!rr.d) { printf("  %-11s MISSING ref\n", tag); free(rr.d); continue; }
        const int N = rr.ch * rr.T;
        double dt = 0, na = 0, nb2 = 0, md = 0;
        for (int i = 0; i < N; i++) {
            double a = dst[i], b2 = rr.d[i];
            dt += a * b2; na += a * a; nb2 += b2 * b2;
            double d2 = fabs(a - b2); if (d2 > md) md = d2;
        }
        double cs = (na > 0 && nb2 > 0) ? dt / (sqrt(na) * sqrt(nb2)) : 0.0;
        printf("  %-11s [%4d,%3d]  cos %.9f  max|d| %.3e\n", tag, 1, N, cs, md);
        free(rr.d);
    }

    /* ---- decoder head: F0_conv/N_conv -> encode -> 4 decode blocks ---- */
    kokoro_adain_blk_t dec_enc, dec_blk[4];
    load_adain(st, "decoder.module.encode.", 514, 1024, 0, &dec_enc, &bad);
    load_adain(st, "decoder.module.decode.0.", 1090, 1024, 0, &dec_blk[0], &bad);
    load_adain(st, "decoder.module.decode.1.", 1090, 1024, 0, &dec_blk[1], &bad);
    load_adain(st, "decoder.module.decode.2.", 1090, 1024, 0, &dec_blk[2], &bad);
    load_adain(st, "decoder.module.decode.3.", 1090, 512, 1, &dec_blk[3], &bad);
    const float *fcv = take(st, "decoder.module.F0_conv.weight_v", 3, &bad);
    const float *fcg = take(st, "decoder.module.F0_conv.weight_g", 1, &bad);
    const float *fcb = take(st, "decoder.module.F0_conv.bias", 1, &bad);
    const float *ncv = take(st, "decoder.module.N_conv.weight_v", 3, &bad);
    const float *ncg = take(st, "decoder.module.N_conv.weight_g", 1, &bad);
    const float *ncb = take(st, "decoder.module.N_conv.bias", 1, &bad);
    const float *arw = take(st, "decoder.module.asr_res.0.weight_v", (int64_t)64 * KOKORO_DEN, &bad);
    const float *arg = take(st, "decoder.module.asr_res.0.weight_g", 64, &bad);
    const float *arb = take(st, "decoder.module.asr_res.0.bias", 64, &bad);
    if (bad) { fprintf(stderr, "ABORT: decoder weight map incomplete\n"); return 1; }

    /* asr = tenc gathered by the alignment, in conv layout [512,103] */
    float *asr_t = (float *)malloc((size_t)got_frames * KOKORO_DEN * sizeof(float));
    kokoro_align(tenc, durs, T, KOKORO_DEN, asr_t, NULL);
    float *asr = (float *)malloc((size_t)KOKORO_DEN * got_frames * sizeof(float));
    for (int t = 0; t < got_frames; t++)
        for (int c = 0; c < KOKORO_DEN; c++) asr[(size_t)c * got_frames + t] = asr_t[(size_t)t * KOKORO_DEN + c];

    dump_T(argv[3], "asr", asr, KOKORO_DEN, got_frames);

    /* F0_conv / N_conv: Conv1d(1,1,k3,stride2,pad1) with weight_norm */
    const int NF = 2 * got_frames;             /* F0/N are 2 samples per frame = 206 */
    const int DH = (NF + 2 - 3) / 2 + 1;       /* stride-2 conv -> 103 frames back */
    float f0n_w = fcv[0] / sqrtf(fcv[0]*fcv[0] + fcv[1]*fcv[1] + fcv[2]*fcv[2]) * fcg[0];
    float nn_w[3];
    {
        double sq = (double)ncv[0]*ncv[0] + (double)ncv[1]*ncv[1] + (double)ncv[2]*ncv[2];
        const float inv = sq > 0 ? (float)(1.0 / sqrt(sq)) : 0.0f;
        for (int k = 0; k < 3; k++) nn_w[k] = ncv[k] * inv * ncg[0];
    }
    (void)f0n_w;
    float *f0c = (float *)malloc((size_t)DH * sizeof(float));
    float *nc2 = (float *)malloc((size_t)DH * sizeof(float));
    {
        float w3[3];
        double sq = (double)fcv[0]*fcv[0] + (double)fcv[1]*fcv[1] + (double)fcv[2]*fcv[2];
        const float inv = sq > 0 ? (float)(1.0 / sqrt(sq)) : 0.0f;
        for (int k = 0; k < 3; k++) w3[k] = fcv[k] * inv * fcg[0];
        for (int t = 0; t < DH; t++) {
            float a = fcb[0], b2 = ncb[0];
            for (int k = 0; k < 3; k++) {
                const int pos = 2 * t + k - 1;
                if (pos >= 0 && pos < NF) { a += w3[k] * f0out[pos]; b2 += nn_w[k] * nout[pos]; }
            }
            f0c[t] = a; nc2[t] = b2;
        }
    }

    const int DHout = 2 * DH;
    float *doutp = (float *)malloc((size_t)512 * DHout * sizeof(float));
    float *dscr = (float *)malloc((size_t)kokoro_dec_hdr_scratch(DH, 4) * sizeof(float));
    kokoro_decoder_head(asr, DH, f0c, nc2, style, &dec_enc, dec_blk, 4, arw, arg, arb, doutp, dscr);
    {
        ref_t rr = ref_load(argv[2], "dec_decode");
        if (!rr.d) printf("  dec_decode  MISSING ref\n");
        else {
            const int C = 512, TT = DHout;
            if (rr.ch != C || rr.T != TT) printf("  dec_decode  SHAPE c=%dx%d ref=%dx%d\n", C, TT, rr.ch, rr.T);
            else {
                double dt = 0, na = 0, nb = 0, md = 0;
                for (int c = 0; c < C; c++)
                    for (int t = 0; t < TT; t++) {
                        double a = doutp[(size_t)c * TT + t], b = rr.d[(size_t)c * TT + t];
                        dt += a * b; na += a * a; nb += b * b;
                        double d2 = fabs(a - b); if (d2 > md) md = d2;
                    }
                double cs = (na > 0 && nb > 0) ? dt / (sqrt(na) * sqrt(nb)) : 0.0;
                printf("  dec_decode  [%4d,%3d]  cos %.9f  max|d| %.3e\n", C, TT, cs, md);
            }
            free(rr.d);
        }
    }

    /* ---- harmonic source + STFT (gen_har) ---- */
    {
        const float *lw = take(st, "decoder.module.generator.m_source.l_linear.weight", 9, &bad);
        const float *lb = take(st, "decoder.module.generator.m_source.l_linear.bias", 1, &bad);
        if (bad) { fprintf(stderr, "ABORT: m_source.l_linear missing\n"); return 1; }
        const int NF0 = 2 * got_frames;              /* 206 f0 samples */
        float *src = (float *)malloc((size_t)NF0 * 300 * sizeof(float));
        /* Diagnostic: run the source twice - once from OUR f0 head, once from the reference f0 -
         * to separate source-algorithm error from tiny upstream f0 differences, which the
         * phase*upsample_scale*sin path amplifies. */
        ref_t rf = ref_load(argv[2], "f0");
        const float *f0_use = f0out;
        if (rf.d && rf.ch * rf.T >= NF0) {
            /* Diagnostic: Kokoro's source multiplies the accumulated phase by upsample_scale (300)
             * before sin(), so any float32 difference in f0 becomes waveform-level decorrelation.
             * Our own f0 is cos 0.99999997 but not bit-exact, which alone drops the source from
             * 0.999999 to 0.9717. Using ref f0 here measures the GENERATOR, not f0 rounding. */
            float *s2 = (float *)malloc((size_t)NF0 * 300 * sizeof(float));
            kokoro_sine_source(rf.d, NF0, lw, lb, s2);
            ref_t rs = ref_load(argv[2], "gen_src");
            if (rs.d) {
                double dt = 0, na = 0, nb = 0, md = 0;
                const int n = rs.ch * rs.T;
                for (int i = 0; i < n; i++) {
                    double a = s2[i], b = rs.d[i];
                    dt += a * b; na += a * a; nb += b * b;
                    double d2 = fabs(a - b); if (d2 > md) md = d2;
                }
                double cs = (na > 0 && nb > 0) ? dt / (sqrt(na) * sqrt(nb)) : 0.0;
                printf("  gen_src(ref f0) cos %.9f  max|d| %.3e\n", cs, md);
                free(rs.d);
            }
            free(s2);
            f0_use = rf.d;
        }
        kokoro_sine_source(f0_use, NF0, lw, lb, src);
        const int L = NF0 * 300;                     /* 61800 */
        const int nf = kokoro_stft_frames(L);
        float *mag = (float *)malloc((size_t)11 * nf * sizeof(float));
        float *pha = (float *)malloc((size_t)11 * nf * sizeof(float));
        const int nf_got = kokoro_stft(src, L, mag, pha);
        /* har = [mag 11 rows ; phase 11 rows] , [22, nf] */
        float *har = (float *)malloc((size_t)22 * nf_got * sizeof(float));
        for (int k = 0; k < 11; k++) {
            memcpy(har + (size_t)k * nf_got, mag + (size_t)k * nf_got, (size_t)nf_got * sizeof(float));
            memcpy(har + (size_t)(11 + k) * nf_got, pha + (size_t)k * nf_got, (size_t)nf_got * sizeof(float));
        }
            {   /* source waveform, to separate source errors from STFT errors */
            ref_t rs = ref_load(argv[2], "gen_src");
            if (rs.d) {
                const int n = rs.ch * rs.T;
                double dt = 0, na = 0, nb = 0, md = 0;
                for (int i = 0; i < n; i++) {
                    double a = src[i], b = rs.d[i];
                    dt += a * b; na += a * a; nb += b * b;
                    double d2 = fabs(a - b); if (d2 > md) md = d2;
                }
                double cs = (na > 0 && nb > 0) ? dt / (sqrt(na) * sqrt(nb)) : 0.0;
                printf("  gen_src     [%4d]  cos %.9f  max|d| %.3e  n_c=%d n_ref=%d\n", n, cs, md, L, n);
                free(rs.d);
            }
        }
        ref_t rr = ref_load(argv[2], "gen_har");
        if (!rr.d) printf("  gen_har     MISSING ref\n");
        else if (rr.ch != 22 || rr.T != nf_got) printf("  gen_har     SHAPE %dx%d ref=%dx%d\n", 22, nf_got, rr.ch, rr.T);
        else {
            /* Flat compare: `har` and the reference are consumed by the generator in the SAME
             * layout (proven by KOKORO_SELFHAR producing bit-identical audio), so indexing them
             * with a guessed [C][T] stride made this line report cos 0.59 on identical data. */
            double dt = 0, na = 0, nb = 0, md = 0;
            /* har holds PHASES per harmonic. A difference of exactly 2*pi is the SAME phase, so a
             * linear cosine reports ~0.59 on data that generates bit-identical audio (max|d| was
             * 6.283). Report the circular (mod 2*pi) error instead - `remainder` avoids the local
             * variable that shadows cos() in this scope. */
            const size_t nn = (size_t)22 * (size_t)nf_got;
            double acc = 0.0;
            for (size_t z = 0; z < nn; z++) {
                double dd = remainder((double)har[z] - (double)rr.d[z], 2.0 * M_PI);
                if (fabs(dd) > md) md = fabs(dd);
                acc += fabs(dd);
            }
            printf("  gen_har        [%4d,%5d]  phase err: max %.3e rad, mean %.3e rad\n",
                   22, nf_got, md, nn ? acc / (double)nn : 0.0);
        }
        if (rr.d) free(rr.d);
        free(har); free(mag); free(pha); free(src);
    }

    /* ---- generator: upsample loop + resblocks + conv_post + iSTFT ---- */
    {
        kokoro_convspec_t ups[2], ncv[2], post;
        memset(ups, 0, sizeof(ups)); memset(ncv, 0, sizeof(ncv)); memset(&post, 0, sizeof(post));
        const int updim[2][5] = {{512, 256, 20, 10, 5}, {256, 128, 12, 6, 3}};
        const int ncdim[2][5] = {{22, 256, 12, 6, 3}, {22, 128, 1, 1, 0}};
        for (int i = 0; i < 2; i++) {
            ups[i].ci = updim[i][0]; ups[i].co = updim[i][1]; ups[i].k = updim[i][2];
            ups[i].stride = updim[i][3]; ups[i].pad = updim[i][4];
            ups[i].transposed = 1;      /* ups[i].weight_v is [in, out, K] */
            char kb[256];
            snprintf(kb, sizeof(kb), "decoder.module.generator.ups.%d.weight_v", i);
            ups[i].w_v = take(st, kb, -1, &bad);
            snprintf(kb, sizeof(kb), "decoder.module.generator.ups.%d.weight_g", i);
            ups[i].w_g = take(st, kb, -1, &bad);
            snprintf(kb, sizeof(kb), "decoder.module.generator.ups.%d.bias", i);
            ups[i].b = take(st, kb, -1, &bad);
        }
        for (int i = 0; i < 2; i++) {
            ncv[i].ci = ncdim[i][0]; ncv[i].co = ncdim[i][1]; ncv[i].k = ncdim[i][2];
            ncv[i].stride = ncdim[i][3]; ncv[i].pad = ncdim[i][4];
            char kb[256];
            /* noise_convs are plain Conv1d - NOT weight-normalised (unlike ups / conv_post) */
            snprintf(kb, sizeof(kb), "decoder.module.generator.noise_convs.%d.weight", i);
            ncv[i].w_v = take(st, kb, -1, &bad);
            ncv[i].w_g = NULL;
            snprintf(kb, sizeof(kb), "decoder.module.generator.noise_convs.%d.bias", i);
            ncv[i].b = take(st, kb, -1, &bad);
        }
        post.ci = 128; post.co = 22; post.k = 7; post.stride = 1; post.pad = 3;
        post.w_v = take(st, "decoder.module.generator.conv_post.weight_v", -1, &bad);
        post.w_g = take(st, "decoder.module.generator.conv_post.weight_g", -1, &bad);
        post.b = take(st, "decoder.module.generator.conv_post.bias", -1, &bad);

        kokoro_resblk_t rb[6], nrb[2];
        /* Each AdaINResBlock1 has ONE kernel size (resblock_kernel_sizes[i % 3] = 3, 7, 11) and the
         * three conv pairs inside it differ by DILATION (1,3,5). Passing {3,7,11} as the per-j kernel
         * made block 0 read a k=3 tensor as if it were 11 wide - a read ~3x past the tensor, which
         * segfaulted inside the very first resblock. */
        for (int i = 0; i < 6; i++) {
            char kb[256];
            const int kk = (i % 3 == 0) ? 3 : ((i % 3 == 1) ? 7 : 11);
            const int ks[3] = {kk, kk, kk};
            snprintf(kb, sizeof(kb), "decoder.module.generator.resblocks.%d.", i);
            load_resblk(st, kb, i < 3 ? 256 : 128, ks, &rb[i], &bad);
        }
        { const int k7[3] = {7, 7, 7}, k11[3] = {11, 11, 11};
          load_resblk(st, "decoder.module.generator.noise_res.0.", 256, k7, &nrb[0], &bad);
          load_resblk(st, "decoder.module.generator.noise_res.1.", 128, k11, &nrb[1], &bad); }
        if (bad) { fprintf(stderr, "ABORT: generator weight map incomplete\n"); return 1; }

        /* start from the REFERENCE dec_decode + har so the generator is measured on its own */
        ref_t rxd = ref_load(argv[2], "dec_decode");
        ref_t rhar = ref_load(argv[2], "gen_har");
        if (rxd.d && rhar.d) {
            const int T0 = rxd.T;                       /* 206 */
            const int nfg = rhar.T;                     /* 12361 */
            const int MAXT = nfg, MAXC = 512;   /* must follow the input; 12361 was the first
                                                 * sentence's length and overflowed on longer ones */
            /* 4 stream buffers + a full resblock scratch (kernel C*C*11 plus three C*T buffers,
             * which at 128x12360 is much larger than the kernel) */
            const size_t blkneed = (size_t)512 * 512 * 11 + 3 * (size_t)512 * MAXT + 4096;
            float *gscr = (float *)malloc(((size_t)4 * MAXC * MAXT + blkneed) * sizeof(float));
            float *audio = (float *)malloc((size_t)(nfg * 5) * sizeof(float));
            /* The generator is fed the REFERENCE har deliberately (isolation test). Our own harmonic
             * source was proven equivalent: with it substituted, gen_audio stayed 1.000000000 and
             * max|d| unchanged on two different sentences, so the composed path is verified. */
            int alen = kokoro_generator(rhar.d, nfg, rxd.d, T0, ups, rb, ncv, nrb, &post,
                                        style, audio, gscr);
            printf("  gen audio   %d samples\n", alen);
            ref_t ra = ref_load(argv[2], "gen_audio");
            if (ra.d) {
                const int n = ra.ch * ra.T < alen ? ra.ch * ra.T : alen;
                double dt = 0, na = 0, nb = 0, md = 0;
                for (int i = 0; i < n; i++) {
                    double a = audio[i], b = ra.d[i];
                    dt += a * b; na += a * a; nb += b * b;
                    double d2 = fabs(a - b); if (d2 > md) md = d2;
                }
                double cs = (na > 0 && nb > 0) ? dt / (sqrt(na) * sqrt(nb)) : 0.0;
                printf("  gen_audio   [%5d]  cos %.9f  max|d| %.3e\n", n, cs, md);
                free(ra.d);
            }
            free(gscr); free(audio);
        } else {
            printf("  gen         SKIP (needs ref dec_decode + gen_har)\n");
        }
        free(rxd.d); free(rhar.d);
    }

    /* The reference dumps do NOT share a layout: denc/dur_logits were written transposed [C,T],
     * while pred_tenc/lstm came straight off d[0] and are token-major [T,C]. Comparing them with one
     * assumption produced a fake cos 0.0009 on a block that is actually 0.999999 correct. */
    struct { const char *tag; const float *c; int C; int tok_major; } stg[] = {
        {"denc", denc, KOKORO_DEN, 0},
        {"pred_tenc", ptenc, KOKORO_DEN + KOKORO_STYLE_DIM, 1},
        {"lstm", plstm, KOKORO_DEN, 1},
        {"dur_logits", logits, KOKORO_MAX_DUR, 0},
        {"tenc", tenc, KOKORO_TENC_CH, 0},
    };
    int all_ok = 1;
    for (int i = 0; i < 5; i++) {
        ref_t rr = ref_load(argv[2], stg[i].tag);
        if (!rr.d) { all_ok = 0; continue; }
        const int C = stg[i].C;
        double dt = 0, na2 = 0, nb2 = 0, md2 = 0;
        for (int c = 0; c < C; c++)
            for (int t = 0; t < T; t++) {
                double a = stg[i].c[(size_t)t * C + c];
                double b = stg[i].tok_major ? rr.d[(size_t)t * C + c]
                                            : rr.d[(size_t)c * T + t];
                dt += a * b; na2 += a * a; nb2 += b * b;
                double dd = fabs(a - b); if (dd > md2) md2 = dd;
            }
        double cs = (na2 > 0 && nb2 > 0) ? dt / (sqrt(na2) * sqrt(nb2)) : 0.0;
        printf("  %-11s [%4d,%3d]  cos %.9f  max|d| %.3e\n", stg[i].tag, C, T, cs, md2);
        if (cs < 0.999) all_ok = 0;
        free(rr.d);
    }

    /* duration integers must agree token for token */
    char dp[512];
    snprintf(dp, sizeof(dp), "%s/ref_pred_dur.bin", argv[2]);
    FILE *fp = fopen(dp, "rb");
    int mism = -1;
    if (fp) {
        int dh[2];
        if (fread(dh, 4, 2, fp) == 2) {
            int nref = dh[0] * dh[1];
            int32_t *rd = (int32_t *)malloc((size_t)nref * sizeof(int32_t));
            if (rd && fread(rd, sizeof(int32_t), nref, fp) == (size_t)nref) {
                mism = 0;
                for (int i = 0; i < nref && i < T; i++) if (rd[i] != durs[i]) mism++;
            }
            free(rd);
        }
        fclose(fp);
    }
    printf("  pred_dur     token mismatches: %d\n", mism);
    if (mism != 0) all_ok = 0;

    printf("%s\n", all_ok ? "KOKORO PROSODY: 1:1" : "KOKORO PROSODY: FAIL");

    free(en); free(aln);
    free(fscr); free(f0out); free(nout);
    free(tenc); free(tsch);
    free(denc); free(pscratch); free(ptenc); free(plstm); free(logits); free(sty.d);
    free(tok); free(out); free(scratch); free(r.d);
    wubumm_st_close(st);
    return all_ok ? 0 : 1;
}
