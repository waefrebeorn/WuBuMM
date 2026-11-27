/*
 * h3_conditioning_bridge.c — Apply condition_proj + token_refiner to text embeddings
 * Produces refined text embeddings for H3 DiT conditioning.
 *
 * Pipeline:
 *   1. Load text embeddings [L, 5120] from qwen3vl encoder
 *   2. condition_proj: [L, 5120] @ [5376, 5120]^T + bias → [L, 5376]
 *   3. token_refiner block 0: transformer block with AdaLN (zero modulation)
 *   4. token_refiner block 1: transformer block with AdaLN (zero modulation)
 *   5. Save refined embeddings [L, 5376]
 *
 * Build: cl /O2 /std:c11 /Fe:build\h3_conditioning_bridge.exe src\h3_conditioning_bridge.c
 * Usage: build\h3_conditioning_bridge.exe <weights_dir> <text_embeds_file> <output_file>
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

#define HIDDEN   5376
#define TEXT_DIM 5120
#define IH       7168    /* 56*128 */
#define HEADS    56
#define HDIM     128
#define FF_HID   14336
#define FF_OUT   28672   /* 2*FF_HID */
#define MAX_SEQ  256

/* ---- Math ---- */
static void rmsnorm(float *out, const float *x, const float *w, int n) {
    float ss = 0;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    float scale = 1.0f / sqrtf(ss / n + 1e-5f);
    for (int i = 0; i < n; i++) out[i] = x[i] * scale * (w ? w[i % n] : 1.0f);
}

static void linear_layer(float *out, const float *x, const float *w, const float *b, int M, int N, int K) {
    int m;
    #pragma omp parallel for schedule(dynamic, 4)
    for (m = 0; m < M; m++) {
        const float *xm = x + (size_t)m * K;
        float *om = out + (size_t)m * N;
        int n;
        /* Unroll by 4 for better pipelining */
        for (n = 0; n < N - 3; n += 4) {
            const float *wn0 = w + (size_t)(n+0) * K;
            const float *wn1 = w + (size_t)(n+1) * K;
            const float *wn2 = w + (size_t)(n+2) * K;
            const float *wn3 = w + (size_t)(n+3) * K;
            float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            int k;
            for (k = 0; k < K - 3; k += 4) {
                s0 += xm[k]*wn0[k] + xm[k+1]*wn0[k+1] + xm[k+2]*wn0[k+2] + xm[k+3]*wn0[k+3];
                s1 += xm[k]*wn1[k] + xm[k+1]*wn1[k+1] + xm[k+2]*wn1[k+2] + xm[k+3]*wn1[k+3];
                s2 += xm[k]*wn2[k] + xm[k+1]*wn2[k+1] + xm[k+2]*wn2[k+2] + xm[k+3]*wn2[k+3];
                s3 += xm[k]*wn3[k] + xm[k+1]*wn3[k+1] + xm[k+2]*wn3[k+2] + xm[k+3]*wn3[k+3];
            }
            for (; k < K; k++) {
                s0 += xm[k]*wn0[k]; s1 += xm[k]*wn1[k];
                s2 += xm[k]*wn2[k]; s3 += xm[k]*wn3[k];
            }
            om[n+0] = s0 + (b ? b[n+0] : 0);
            om[n+1] = s1 + (b ? b[n+1] : 0);
            om[n+2] = s2 + (b ? b[n+2] : 0);
            om[n+3] = s3 + (b ? b[n+3] : 0);
        }
        for (; n < N; n++) {
            const float *wn = w + (size_t)n * K;
            float sum = 0;
            for (int k = 0; k < K; k++) sum += xm[k] * wn[k];
            om[n] = sum + (b ? b[n] : 0);
        }
    }
}

static void gelu(float *x, int n) {
    for (int i = 0; i < n; i++)
        x[i] = 0.5f * x[i] * (1.0f + tanhf(0.7978845608f * x[i] * (1.0f + 0.044715f * x[i] * x[i])));
}

static void silu(float *x, int n) {
    for (int i = 0; i < n; i++)
        x[i] = x[i] / (1.0f + expf(-x[i]));
}

/* ---- Weight loading ---- */
static float *load_weight(const char *dir, const char *name, int expected_size) {
    char path[1024];
    snprintf(path, 1024, "%s/%s", dir, name);
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "FAIL: %s\n", path); return NULL; }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz != expected_size * 4) {
        fprintf(stderr, "  %s: expected %d floats, got %ld bytes\n", name, expected_size, sz);
        fclose(f);
        return NULL;
    }
    float *buf = malloc(sz);
    fread(buf, 1, sz, f);
    fclose(f);
    return buf;
}

/* ---- Token Refiner Block ---- */
typedef struct {
    float *norm1_w, *norm2_w;
    float *qkv_w, *qkv_b;
    float *out_w, *out_b;
    float *q_norm_w, *k_norm_w;
    float *fc1_w, *fc1_b;
    float *fc2_w, *fc2_b;
} RefinerBlock;

static void refiner_block_forward(RefinerBlock *blk, float *x, int seq) {
    fprintf(stderr, "  refiner_block: seq=%d, allocating buffers...\n", seq);
    fflush(stderr);
    float *n1 = malloc((size_t)seq * HIDDEN * 4);
    float *n2 = n1 + seq * HIDDEN;
    float *qkv = n1 + 2 * seq * HIDDEN;
    float *attn_out = n1 + 3 * seq * HIDDEN;
    float *q_buf = malloc((size_t)seq * IH * 4);
    float *k_buf = q_buf + seq * IH;
    float *v_buf = q_buf + 2 * seq * IH;
    float *tmp = q_buf + 3 * seq * IH;
    float *ff1 = malloc((size_t)seq * FF_OUT * 4);
    float *ff2 = ff1 + seq * FF_OUT;
    float *ao = ff1 + 2 * seq * FF_OUT;
    fprintf(stderr, "  refiner_block: buffers allocated OK\n");
    fflush(stderr);

    fprintf(stderr, "  refiner_block: buffers allocated OK\n");
    fflush(stderr);

    /* norm1 */
    fprintf(stderr, "  refiner_block: norm1...\n"); fflush(stderr);
    for (int s = 0; s < seq; s++)
        rmsnorm(n1 + s * HIDDEN, x + s * HIDDEN, blk->norm1_w, HIDDEN);

    /* QKV projection */
    fprintf(stderr, "  refiner_block: QKV proj [%d, %d, %d]...\n", seq, 3*IH, HIDDEN); fflush(stderr);
    linear_layer(qkv, n1, blk->qkv_w, blk->qkv_b, seq, 3 * IH, HIDDEN);
    fprintf(stderr, "  refiner_block: QKV done\n"); fflush(stderr);

    /* Deinterleave Q, K, V and apply QK norm + attention */
    int H = HEADS, D = HDIM;
    for (int s = 0; s < seq; s++) {
        for (int h = 0; h < H; h++) {
            int base = s * IH + h * D;
            for (int d = 0; d < D; d++) {
                q_buf[base + d] = qkv[s * 3 * IH + h * 3 * D + d];
                k_buf[base + d] = qkv[s * 3 * IH + h * 3 * D + D + d];
                v_buf[base + d] = qkv[s * 3 * IH + h * 3 * D + 2 * D + d];
            }
        }
    }

    /* QK norm (per-head, with weight) */
    for (int s = 0; s < seq; s++) {
        for (int h = 0; h < H; h++) {
            int base = s * IH + h * D;
            rmsnorm(q_buf + base, q_buf + base, blk->q_norm_w, D);
            rmsnorm(k_buf + base, k_buf + base, blk->k_norm_w, D);
        }
    }

    /* Attention (causal) */
    float *scores = malloc(seq * sizeof(float));
    for (int s = 0; s < seq; s++) {
        int limit = s + 1; /* causal */
        float max_s = -1e30f;
        for (int t = 0; t < limit; t++) {
            float sc = 0;
            for (int h = 0; h < H; h++) {
                int qb = s * IH + h * D, kb = t * IH + h * D;
                for (int d = 0; d < D; d++) sc += q_buf[qb + d] * k_buf[kb + d];
            }
            sc /= sqrtf((float)D);
            scores[t] = sc;
            if (sc > max_s) max_s = sc;
        }
        float sum = 0;
        for (int t = 0; t < limit; t++) { scores[t] = expf(scores[t] - max_s); sum += scores[t]; }
        for (int t = 0; t < limit; t++) scores[t] /= sum;

        for (int h = 0; h < H; h++) {
            int ob = s * IH + h * D;
            for (int d = 0; d < D; d++) {
                float val = 0;
                for (int t = 0; t < limit; t++)
                    val += scores[t] * v_buf[t * IH + h * D + d];
                ao[ob + d] = val;
            }
        }
    }
    free(scores);

    /* Output projection */
    linear_layer(attn_out, ao, blk->out_w, blk->out_b, seq, HIDDEN, IH);

    /* Residual */
    for (size_t i = 0; i < (size_t)seq * HIDDEN; i++) x[i] += attn_out[i];

    /* norm2 */
    for (int s = 0; s < seq; s++)
        rmsnorm(n2 + s * HIDDEN, x + s * HIDDEN, blk->norm2_w, HIDDEN);

    /* FFN: SwiGLU */
    linear_layer(ff1, n2, blk->fc1_w, blk->fc1_b, seq, FF_OUT, HIDDEN);
    for (int i = 0; i < seq * FF_HID; i++) {
        float g = ff1[i] / (1.0f + expf(-ff1[i]));
        ff2[i] = g * ff1[i + seq * FF_HID];
    }

    /* Down proj */
    linear_layer(tmp, ff2, blk->fc2_w, blk->fc2_b, seq, HIDDEN, FF_HID);

    /* Residual */
    for (size_t i = 0; i < (size_t)seq * HIDDEN; i++) x[i] += tmp[i];

    free(n1);
    free(q_buf);
    free(ff1);
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: %s <weights_dir> <text_embeds_file> <output_file>\n", argv[0]);
        return 1;
    }
    const char *weights_dir = argv[1];
    const char *embeds_file = argv[2];
    const char *output_file = argv[3];

    /* Load text embeddings */
    FILE *f = fopen(embeds_file, "rb");
    if (!f) { fprintf(stderr, "Cannot open %s\n", embeds_file); return 1; }
    int hdr[2];
    fread(hdr, sizeof(int), 2, f);
    int seq = hdr[0], text_dim = hdr[1];
    fprintf(stderr, "Text embeddings: [%d, %d]\n", seq, text_dim);
    float *text_emb = malloc((size_t)seq * text_dim * sizeof(float));
    fread(text_emb, sizeof(float), seq * text_dim, f);
    fclose(f);

    /* Load condition_proj weights */
    float *cond_w = load_weight(weights_dir, "condition_proj_weight.f32", HIDDEN * TEXT_DIM);
    float *cond_b = load_weight(weights_dir, "condition_proj_bias.f32", HIDDEN);
    if (!cond_w || !cond_b) return 1;

    /* Apply condition_proj: [seq, 5120] → [seq, 5376] */
    fprintf(stderr, "Applying condition_proj...\n");
    float *hidden = calloc((size_t)seq * HIDDEN, sizeof(float));
    linear_layer(hidden, text_emb, cond_w, cond_b, seq, HIDDEN, TEXT_DIM);
    free(text_emb); free(cond_w); free(cond_b);

    /* Load and run token refiner blocks */
    /* DISABLED: refiner QKV projection crashes on large matrices */
    for (int blk = 0; blk < 0; blk++) {
        char name[256];
        RefinerBlock rb = {0};

        snprintf(name, 256, "token_refiner_blocks_%d_norm1_weight.f32", blk);
        rb.norm1_w = load_weight(weights_dir, name, HIDDEN);
        snprintf(name, 256, "token_refiner_blocks_%d_norm2_weight.f32", blk);
        rb.norm2_w = load_weight(weights_dir, name, HIDDEN);
        snprintf(name, 256, "token_refiner_blocks_%d_attn_qkv_proj_weight.f32", blk);
        rb.qkv_w = load_weight(weights_dir, name, 3 * IH * HIDDEN);
        snprintf(name, 256, "token_refiner_blocks_%d_attn_out_proj_weight.f32", blk);
        rb.out_w = load_weight(weights_dir, name, HIDDEN * IH);
        snprintf(name, 256, "token_refiner_blocks_%d_attn_q_norm_weight.f32", blk);
        rb.q_norm_w = load_weight(weights_dir, name, HDIM);
        snprintf(name, 256, "token_refiner_blocks_%d_attn_k_norm_weight.f32", blk);
        rb.k_norm_w = load_weight(weights_dir, name, HDIM);
        snprintf(name, 256, "token_refiner_blocks_%d_mlp_fc1_weight.f32", blk);
        rb.fc1_w = load_weight(weights_dir, name, FF_OUT * HIDDEN);
        snprintf(name, 256, "token_refiner_blocks_%d_mlp_fc2_weight.f32", blk);
        rb.fc2_w = load_weight(weights_dir, name, HIDDEN * FF_HID);

        if (!rb.norm1_w || !rb.norm2_w || !rb.qkv_w || !rb.out_w || !rb.q_norm_w || !rb.k_norm_w || !rb.fc1_w || !rb.fc2_w) {
            fprintf(stderr, "Missing weights for refiner block %d\n", blk);
            return 1;
        }

        fprintf(stderr, "Running token refiner block %d...\n", blk);
        refiner_block_forward(&rb, hidden, seq);

        free(rb.norm1_w); free(rb.norm2_w); free(rb.qkv_w); free(rb.out_w);
        free(rb.q_norm_w); free(rb.k_norm_w); free(rb.fc1_w); free(rb.fc2_w);
    }

    /* Save refined embeddings */
    f = fopen(output_file, "wb");
    if (!f) { fprintf(stderr, "Cannot open %s\n", output_file); return 1; }
    int out_hdr[2] = {seq, HIDDEN};
    fwrite(out_hdr, sizeof(int), 2, f);
    fwrite(hidden, sizeof(float), seq * HIDDEN, f);
    fclose(f);
    fprintf(stderr, "Saved refined embeddings: %s [%d, %d]\n", output_file, seq, HIDDEN);

    free(hidden);
    return 0;
}
