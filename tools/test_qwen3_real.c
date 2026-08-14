/*
 * test_qwen3_real.c — WuBuMM engine on REAL Music3 Qwen3 LLM weights.
 *
 * Loads layer 0 of the actual 8B model via wubumm_st, builds a wubumm_qwen3
 * block, and runs a decode step on a real embedding vector. Verifies the
 * whole pipeline: safetensors reader -> dequant -> AVX2 kernels -> engine.
 *
 * Uses the shard index (model.safetensors.index.json) to find which shard
 * holds each tensor, then reads each weight. This proves real weights flow
 * through our engine.
 *
 * Run: gcc -O2 -mavx2 -mfma -I src tools/test_qwen3_real.c $(SRC) -o build/test_qwen3_real.exe
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "wubumm_st.h"
#include "wubumm_qwen3.h"

static const char *SHARD_DIR = "D:/1aivoice/WuBuMM/models/MiniMax-Music3/language_model";
static const char *INDEX = "D:/1aivoice/WuBuMM/models/MiniMax-Music3/language_model/model.safetensors.index.json";

/* Find which shard file contains `tensor` by parsing the index JSON.
 * Returns a malloc'd path or NULL. Uses a naive scan for "tensor":"shard". */
static char *shard_for(const char *index_path, const char *tensor, const char *shard_dir) {
    FILE *f = fopen(index_path, "rb");
    if (!f) return NULL;
    long sz; fseek(f,0,SEEK_END); sz=ftell(f); fseek(f,0,SEEK_SET);
    char *js = (char *)malloc(sz+1); if (!js){fclose(f);return NULL;}
    fread(js,1,sz,f); js[sz]=0; fclose(f);
    /* find "tensor": "shard_name" — tolerate optional whitespace after colon */
    char key[1024];
    snprintf(key,sizeof key, "\"%s\":", tensor);
    char *pos = strstr(js, key);
    char *result = NULL;
    if (pos) {
        pos += strlen(key);
        while (*pos==' '||*pos=='\t') pos++;
        if (*pos=='"') {
            pos++;
            char *end = strchr(pos, '"');
            if (end) {
                size_t n = (size_t)(end-pos);
                char shard[512]; snprintf(shard, sizeof shard, "%.*s", (int)n, pos);
                size_t plen = strlen(shard_dir) + strlen(shard) + 2;
                result = (char *)malloc(plen);
                if (result) snprintf(result, plen, "%s/%s", shard_dir, shard);
            }
        }
    }
    free(js);
    return result;
}

/* Load one weight tensor (as F32) into a freshly malloc'd buffer. */
static float *load_tensor(const char *tensor, const char *index, const char *dir,
                          uint64_t *n_el, int verbose) {
    char *shard = shard_for(index, tensor, dir);
    if (!shard) { fprintf(stderr, "  [ERR] no shard for %s\n", tensor); return NULL; }
    if (verbose) printf("  load %s <- %s\n", tensor, strrchr(shard,'/')+1);
    wst_ctx_t *ctx = wst_open(shard);
    free(shard);
    if (!ctx) { fprintf(stderr, "  [ERR] open failed\n"); return NULL; }
    const wst_tensor_t *t = wst_find_tensor(ctx, tensor);
    if (!t) { fprintf(stderr, "  [ERR] tensor %s not found\n", tensor); wst_close(ctx); return NULL; }
    float *buf = (float *)malloc((size_t)t->n_elements * sizeof(float));
    if (!buf || !wst_read_tensor_f32(ctx, t, buf)) { free(buf); wst_close(ctx); return NULL; }
    *n_el = t->n_elements;
    wst_close(ctx);
    return buf;
}

static int failures = 0;
#define CHECK(c,name) do{ if(c) printf("  [PASS] %s\n",name); else { printf("  [FAIL] %s\n",name); failures++; } }while(0)

int main(void) {
    printf("== WuBuMM engine on REAL Music3 Qwen3 weights ==\n");
    /* Config: hidden 4096, 32q/8kv, head_dim 128, FFN 12288, vocab 200000 */
    const int H=4096, QH=32, KVH=8, HD=128, FFN=12288, MAXCTX=16;

    /* Check weights present */
    FILE *probe = fopen(INDEX, "rb");
    if (!probe) { printf("  SKIP: language_model index not present\n"); return 0; }
    fclose(probe);

    /* Load layer 0 weights. */
    uint64_t n;
    float *wq   = load_tensor("model.layers.0.self_attn.q_proj.weight", INDEX, SHARD_DIR, &n, 1);
    float *wk   = load_tensor("model.layers.0.self_attn.k_proj.weight", INDEX, SHARD_DIR, &n, 0);
    float *wv   = load_tensor("model.layers.0.self_attn.v_proj.weight", INDEX, SHARD_DIR, &n, 0);
    float *wo   = load_tensor("model.layers.0.self_attn.o_proj.weight", INDEX, SHARD_DIR, &n, 0);
    float *fg   = load_tensor("model.layers.0.mlp.gate_proj.weight", INDEX, SHARD_DIR, &n, 0);
    float *fu   = load_tensor("model.layers.0.mlp.up_proj.weight", INDEX, SHARD_DIR, &n, 0);
    float *fd   = load_tensor("model.layers.0.mlp.down_proj.weight", INDEX, SHARD_DIR, &n, 0);
    float *n1   = load_tensor("model.layers.0.input_layernorm.weight", INDEX, SHARD_DIR, &n, 0);
    float *n2   = load_tensor("model.layers.0.post_attention_layernorm.weight", INDEX, SHARD_DIR, &n, 0);
    float *emb  = load_tensor("model.embed_tokens.weight", INDEX, SHARD_DIR, &n, 0);
    printf("  embed_tokens n_el=%llu (vocab*hidden=%llu)\n", (unsigned long long)n,
           (unsigned long long)(200000ull*4096ull));

    CHECK(wq && wk && wv && wo && fg && fu && fd && n1 && n2 && emb, "all layer-0 weights loaded");
    if (!(wq&&wk&&wv&&wo&&fg&&fu&&fd&&n1&&n2&&emb)) { return 1; }

    /* KV cache */
    float *kc = (float *)calloc((size_t)KVH*MAXCTX*HD, sizeof(float));
    float *vc = (float *)calloc((size_t)KVH*MAXCTX*HD, sizeof(float));

    wubumm_qwen3_t *block = wubumm_qwen3_init(H, QH, KVH, HD, FFN, MAXCTX,
        wq, wk, wv, wo, fg, fu, fd, n1, n2, kc, vc);
    CHECK(block != NULL, "qwen3 block init on real weights");

    /* Build a real input embedding: embed token 5 (a real token id) */
    float *x = (float *)malloc((size_t)H * sizeof(float));
    memcpy(x, emb + 5*H, (size_t)H * sizeof(float));
    float xnorm0 = 0; for (int i=0;i<H;i++) xnorm0 += x[i]*x[i];
    xnorm0 = sqrtf(xnorm0 / H);
    printf("  input embedding (token 5) RMS = %.4f\n", xnorm0);
    CHECK(isfinite(xnorm0) && xnorm0 > 0, "real embedding vector is sane");

    /* Run decode at pos 0 (no prior context) */
    wubumm_qwen3_forward(block, x, 0);
    float xnorm = 0; int nz = 0; int finite = 1;
    for (int i=0;i<H;i++){ xnorm += x[i]*x[i]; if (x[i]!=0) nz++; if (!isfinite(x[i])) finite=0; }
    xnorm = sqrtf(xnorm / H);
    printf("  after 1 block fwd: RMS=%.4f nonzero=%d finite=%d\n", xnorm, nz, finite);
    CHECK(finite, "real-weight forward is finite (no NaN)");
    CHECK(nz > H/2, "real-weight forward produces dense output");
    CHECK(xnorm > 0 && xnorm < 1000, "real-weight output RMS sane (<1000)");

    /* A second step with cached context */
    memcpy(x, emb + 5*H, (size_t)H * sizeof(float));
    wubumm_qwen3_forward(block, x, 1);
    finite = 1; for (int i=0;i<H;i++) if (!isfinite(x[i])) finite=0;
    CHECK(finite, "pos1 (with KV ctx) finite");

    wubumm_qwen3_close(block);
    free(kc); free(vc); free(x);
    free(wq); free(wk); free(wv); free(wo); free(fg); free(fu); free(fd);
    free(n1); free(n2); free(emb);

    printf("\n%s (%d failures)\n", failures==0 ? "ALL PASSED" : "FAILURES", failures);
    return failures==0 ? 0 : 1;
}
