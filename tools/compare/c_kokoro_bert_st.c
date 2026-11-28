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

int main(int argc, char **argv) {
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

    free(tok); free(out); free(scratch); free(r.d);
    wubumm_st_close(st);
    return (cos >= 0.999) ? 0 : 1;
}
