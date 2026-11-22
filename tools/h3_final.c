/*
 * h3_final.c — Ultimate H3 pipeline: threaded + reweight + FTZ+DAZ.
 *
 * Combines all proven optimizations:
 * 1. Threaded load/forward overlap (2.27×)
 * 2. Block reweight (eliminates VSA malloc/free per block)
 * 3. FTZ+DAZ
 * 4. Persistent block struct
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <pthread.h>

#ifdef __x86_64__
#include <xmmintrin.h>
#endif

#include "wubumm_safetensors.h"
#include "wubumm_h3block_vsa.h"

/* Compatibility shim: this tool was written against the old st_* safetensors
 * API, replaced by wubumm_st_*. Keep the tool buildable without rewriting the
 * loader; scaled I8 dequant applies the adjacent *_scale tensor. */
typedef wubumm_st_t st_ctx_t;
static st_ctx_t *st_open(const char *p) { return wubumm_st_open(p); }
static void st_close(st_ctx_t *c) { wubumm_st_close(c); }
static const st_tensor_info_t *st_find_tensor(st_ctx_t *c, const char *n) {
    return wubumm_st_find(c, n);
}
static float *st_tensor_to_f32(st_ctx_t *c, const st_tensor_info_t *ti) {
    if (!ti) return NULL;
    int64_t n = 0;
    return wubumm_st_get_f32(c, ti->name, &n);
}
static float *st_tensor_to_f32_scaled(st_ctx_t *c, const st_tensor_info_t *ti) {
    if (!ti) return NULL;
    int64_t n = 0;
    float *w = wubumm_st_get_f32(c, ti->name, &n);
    if (!w) return NULL;
    if (ti->dtype == ST_DTYPE_I8) {
        char sname[256];
        snprintf(sname, sizeof(sname), "%s_scale", ti->name);
        int64_t sn = 0;
        float *sc = wubumm_st_get_f32(c, sname, &sn);
        if (sc) {
            int64_t row = 1;
            for (int d = 1; d < ti->ndim; d++) row *= ti->shape[d];
            for (int64_t i = 0; i < n; i++) {
                int64_t k = (sn == ti->shape[0]) ? (i / row) : (i % sn);
                w[i] *= sc[k];
            }
            free(sc);
        }
    }
    return w;
}

#define HIDDEN     5376
#define HEADS      56
#define HEAD_DIM   128
#define INNER_DIM  (HEADS * HEAD_DIM)
#define FFN_DIM    14336
#define TEMB_DIM   8
#ifndef SEQ_LEN
#define SEQ_LEN    4
#endif
#define MAX_BLOCKS 52

typedef struct {
    float *to_q, *to_k, *to_v, *to_out;
    float *norm_q, *norm_k;
    float *ff1, *ff2, *ffgate;
    float *adaln_w, *adaln_b;
    float *norm1, *norm2;
} Weights;

static st_ctx_t *g_ctx;
static int g_total_blocks;

static void load_block(st_ctx_t *ctx, int b, Weights *w) {
    char name[256];
    snprintf(name, sizeof(name), "blocks.%d.attn.qkv_proj.weight", b);
    float *qkv = st_tensor_to_f32_scaled(ctx, st_find_tensor(ctx, name));
    w->to_q = malloc((size_t)INNER_DIM * HIDDEN * sizeof(float));
    w->to_k = malloc((size_t)INNER_DIM * HIDDEN * sizeof(float));
    w->to_v = malloc((size_t)INNER_DIM * HIDDEN * sizeof(float));
    /* Safetensors layout is [3*INNER, HIDDEN] row-major: q rows 0..INNER-1,
     * k rows INNER..2*INNER-1, v rows 2*INNER..3*INNER-1. The old code indexed
     * it as [HIDDEN,3*INNER] (transposed + interleaved), corrupting Q/K/V. */
    for (int j = 0; j < INNER_DIM; j++) {
        memcpy(w->to_q + (size_t)j*HIDDEN, qkv + (size_t)j*HIDDEN, HIDDEN*sizeof(float));
        memcpy(w->to_k + (size_t)j*HIDDEN, qkv + (size_t)(INNER_DIM+j)*HIDDEN, HIDDEN*sizeof(float));
        memcpy(w->to_v + (size_t)j*HIDDEN, qkv + (size_t)(2*INNER_DIM+j)*HIDDEN, HIDDEN*sizeof(float));
    }
    free(qkv);

    snprintf(name, sizeof(name), "blocks.%d.attn.out_proj.weight", b);
    w->to_out = st_tensor_to_f32_scaled(ctx, st_find_tensor(ctx, name));
    snprintf(name, sizeof(name), "blocks.%d.attn.q_norm.weight", b);
    w->norm_q = st_tensor_to_f32(ctx, st_find_tensor(ctx, name));
    snprintf(name, sizeof(name), "blocks.%d.attn.k_norm.weight", b);
    w->norm_k = st_tensor_to_f32(ctx, st_find_tensor(ctx, name));

    snprintf(name, sizeof(name), "blocks.%d.mlp.fc1.weight", b);
    float *fc1 = st_tensor_to_f32_scaled(ctx, st_find_tensor(ctx, name));
    w->ff1 = malloc((size_t)FFN_DIM * HIDDEN * sizeof(float));
    w->ffgate = malloc((size_t)FFN_DIM * HIDDEN * sizeof(float));
    /* mlx/diffusers MLP: fc1 first half is GATE, second half is UP.
     * The old loader assigned them the other way round. */
    for (int i = 0; i < FFN_DIM; i++)
        for (int j = 0; j < HIDDEN; j++) {
            w->ffgate[i*HIDDEN+j] = fc1[i*HIDDEN+j];
            w->ff1[i*HIDDEN+j] = fc1[(i+FFN_DIM)*HIDDEN+j];
        }
    free(fc1);

    snprintf(name, sizeof(name), "blocks.%d.mlp.fc2.weight", b);
    w->ff2 = st_tensor_to_f32_scaled(ctx, st_find_tensor(ctx, name));
    snprintf(name, sizeof(name), "blocks.%d.adaln_proj.linear.weight", b);
    w->adaln_w = st_tensor_to_f32(ctx, st_find_tensor(ctx, name));
    snprintf(name, sizeof(name), "blocks.%d.adaln_proj.linear.bias", b);
    w->adaln_b = st_tensor_to_f32(ctx, st_find_tensor(ctx, name));
    snprintf(name, sizeof(name), "blocks.%d.norm1.weight", b);
    w->norm1 = st_tensor_to_f32(ctx, st_find_tensor(ctx, name));
    snprintf(name, sizeof(name), "blocks.%d.norm2.weight", b);
    w->norm2 = st_tensor_to_f32(ctx, st_find_tensor(ctx, name));
}

static void free_weights(Weights *w) {
    free(w->to_q); free(w->to_k); free(w->to_v); free(w->to_out);
    free(w->norm_q); free(w->norm_k);
    free(w->ff1); free(w->ff2); free(w->ffgate);
    free(w->adaln_w); free(w->adaln_b);
    free(w->norm1); free(w->norm2);
}

typedef struct {
    int block_idx;
    Weights *w;
} LoadArg;

static void *load_thread(void *arg) {
    LoadArg *la = (LoadArg*)arg;
    if (la->block_idx < g_total_blocks)
        load_block(g_ctx, la->block_idx, la->w);
    return NULL;
}

int main(int argc, char **argv) {
    const char *path = argc > 1 ? argv[1]
        : "D:/1aivoice/WuBuMM/models/Kijai-H3/minimax_h3_fastvideo_vsa_datafree_1300step_4step_int8_convrot.safetensors";
    int steps = argc > 2 ? atoi(argv[2]) : 4;
    /* Parity gate: 0.0 => dense attention, matching the reference oracle. */
    float sparsity = 0.9f;
    { const char *sv = getenv("H3_VSA_SPARSITY"); if (sv) sparsity = (float)atof(sv); }

#ifdef __x86_64__
    _mm_setcsr(_mm_getcsr() | (1u << 15) | (1u << 6));
#endif

    g_ctx = st_open(path);
    if (!g_ctx) { printf("FAIL open\n"); return 1; }

    g_total_blocks = 0;
    for (int b = 0; b < MAX_BLOCKS; b++) {
        char name[256];
        snprintf(name, sizeof(name), "blocks.%d.attn.qkv_proj.weight", b);
        if (st_find_tensor(g_ctx, name)) g_total_blocks = b + 1;
        else break;
    }
    printf("Blocks: %d, Steps: %d\n", g_total_blocks, steps);
    int nblocks = g_total_blocks;
    { const char *nb = getenv("H3_NBLOCKS"); if (nb) nblocks = atoi(nb); }
    printf("Using blocks: %d\n", nblocks);

    float *x = calloc((size_t)SEQ_LEN * HIDDEN, sizeof(float));
    srand(42);
    for (int i = 0; i < SEQ_LEN * HIDDEN; i++) x[i] = ((float)rand()/RAND_MAX - 0.5f) * 2.0f;
    float *temb = calloc(TEMB_DIM, sizeof(float));
    int *adaln = (int*)calloc(SEQ_LEN, sizeof(int)); /* one modality index per token */
    float *rc = calloc((size_t)SEQ_LEN * 96, sizeof(float));
    /* Identity rotary is cos=1, sin=0. calloc gave cos=0, which ZEROED half
     * the rotary dimensions and corrupted every block forward. */
    for (long i = 0; i < (long)SEQ_LEN * 96; i++) rc[i] = 1.0f;
    float *rs = calloc((size_t)SEQ_LEN * 96, sizeof(float));
    float *scratch = malloc(((size_t)SEQ_LEN * INNER_DIM * 6 + 1024*1024) * sizeof(float));

    const float sigmas[5] = {1.0f, 0.4672f, 0.2182f, 0.1012f, 0.0f};
    { FILE *f = fopen("build/h3_final_x0.bin", "wb"); if (f) { fwrite(x, 4, (size_t)SEQ_LEN * HIDDEN, f); fclose(f); } }

    printf("\n=== SERIAL BASELINE ===\n");
    double t_s = clock() / (double)CLOCKS_PER_SEC;

    for (int step = 0; step < steps; step++) {
        float sigma = sigmas[step];
        for (int i = 0; i < TEMB_DIM; i++)
            temb[i] = sinf(sigma * powf(10000.0f, -(float)i / TEMB_DIM));

        for (int b = 0; b < nblocks; b++) {
            Weights w;
            load_block(g_ctx, b, &w);
            wubumm_h3block_vsa_t *block = wubumm_h3block_vsa_init(
                HIDDEN, HEADS, HEAD_DIM, FFN_DIM, TEMB_DIM,
                w.to_q, w.to_k, w.to_v, w.to_out,
                w.norm_q, w.norm_k, w.ff1, w.ff2, w.ffgate,
                w.adaln_w, w.adaln_b, w.norm1, w.norm2, 64, sparsity);
            wubumm_h3block_vsa_forward(block, x, temb, adaln, rc, rs, SEQ_LEN, 96, scratch);
            wubumm_h3block_vsa_close(block);
            free_weights(&w);
        }
    }
    double t_s_end = clock() / (double)CLOCKS_PER_SEC;
    double serial_time = t_s_end - t_s;
    printf("Serial: %.2f sec (%.0f ms/block)\n", serial_time, serial_time / (steps * g_total_blocks) * 1000);

    /* Reset x */
    srand(42);
    for (int i = 0; i < SEQ_LEN * HIDDEN; i++) x[i] = ((float)rand()/RAND_MAX - 0.5f) * 2.0f;

    printf("\n=== THREADED + REWEIGHT ===\n");
    double t_t = clock() / (double)CLOCKS_PER_SEC;

    for (int step = 0; step < steps; step++) {
        float sigma = sigmas[step];
        for (int i = 0; i < TEMB_DIM; i++)
            temb[i] = sinf(sigma * powf(10000.0f, -(float)i / TEMB_DIM));

        double t_step = clock() / (double)CLOCKS_PER_SEC;

        /* Load block 0 */
        Weights w_curr;
        load_block(g_ctx, 0, &w_curr);

        /* Create persistent block */
        wubumm_h3block_vsa_t *block = wubumm_h3block_vsa_init(
            HIDDEN, HEADS, HEAD_DIM, FFN_DIM, TEMB_DIM,
            w_curr.to_q, w_curr.to_k, w_curr.to_v, w_curr.to_out,
            w_curr.norm_q, w_curr.norm_k,
            w_curr.ff1, w_curr.ff2, w_curr.ffgate,
            w_curr.adaln_w, w_curr.adaln_b,
            w_curr.norm1, w_curr.norm2, 64, sparsity);

        for (int b = 0; b < nblocks; b++) {
            Weights w_next = {0};
            int has_next = (b + 1 < g_total_blocks);
            pthread_t loader;

            if (has_next) {
                LoadArg la = {.block_idx = b + 1, .w = &w_next};
                pthread_create(&loader, NULL, load_thread, &la);
            }

            /* Forward current */
            wubumm_h3block_vsa_forward(block, x, temb, adaln, rc, rs, SEQ_LEN, 96, scratch);

            /* Wait for loader */
            if (has_next) pthread_join(loader, NULL);

            /* Rewire to next weights */
            if (has_next) {
                wubumm_h3block_vsa_reweight(block,
                    w_next.to_q, w_next.to_k, w_next.to_v, w_next.to_out,
                    w_next.norm_q, w_next.norm_k,
                    w_next.ff1, w_next.ff2, w_next.ffgate,
                    w_next.adaln_w, w_next.adaln_b,
                    w_next.norm1, w_next.norm2);
                free_weights(&w_curr);
                w_curr = w_next;
            }
        }

        wubumm_h3block_vsa_close(block);
        free_weights(&w_curr);

        double t_step_end = clock() / (double)CLOCKS_PER_SEC;
        printf("Step %d/%d: %.2f sec\n", step+1, steps, t_step_end - t_step);
    }

    double t_t_end = clock() / (double)CLOCKS_PER_SEC;
    double thread_time = t_t_end - t_t;
    printf("\nThreaded: %.2f sec (%.0f ms/block)\n", thread_time, thread_time / (steps * g_total_blocks) * 1000);
    printf("Speedup: %.2fx\n", serial_time / thread_time);

    /* FinalLayer: RMSNorm -> AdaLN(video row 0) -> video_out[96] / audio_out[32].
     * All rows are treated as the video segment in this standalone forward. */
    {
        float *fn = st_tensor_to_f32(g_ctx, st_find_tensor(g_ctx, "final_layer.norm.weight"));
        float *faw = st_tensor_to_f32(g_ctx, st_find_tensor(g_ctx, "final_layer.adaln_proj.linear.weight"));
        float *fab = st_tensor_to_f32(g_ctx, st_find_tensor(g_ctx, "final_layer.adaln_proj.linear.bias"));
        float *vow = st_tensor_to_f32(g_ctx, st_find_tensor(g_ctx, "final_layer.video_out.weight"));
        float *vob = st_tensor_to_f32(g_ctx, st_find_tensor(g_ctx, "final_layer.video_out.bias"));
        float *aow = st_tensor_to_f32(g_ctx, st_find_tensor(g_ctx, "final_layer.audio_out.weight"));
        float *aob = st_tensor_to_f32(g_ctx, st_find_tensor(g_ctx, "final_layer.audio_out.bias"));
        if (fn && faw && fab && vow && vob && aow && aob) {
            float *fm = (float*)calloc(2 * HIDDEN, sizeof(float));
            for (int j = 0; j < 2 * HIDDEN; j++) {
                double acc = fab[j];
                for (int t = 0; t < TEMB_DIM; t++) {
                    double tv = temb[t]; double sv = tv / (1.0 + exp(-tv));
                    acc += sv * faw[(size_t)j * TEMB_DIM + t];
                }
                fm[j] = (float)acc;
            }
            float *vh = (float*)calloc((size_t)SEQ_LEN * 96, sizeof(float));
            float *ah = (float*)calloc((size_t)SEQ_LEN * 32, sizeof(float));
            float *hn = (float*)malloc(HIDDEN * sizeof(float));
            for (int q = 0; q < SEQ_LEN; q++) {
                const float *xi = x + (size_t)q * HIDDEN;
                double ss = 0; for (int i = 0; i < HIDDEN; i++) ss += (double)xi[i] * xi[i];
                float inv = (float)(1.0 / sqrt(ss / HIDDEN + 1e-5));
                for (int i = 0; i < HIDDEN; i++)
                    hn[i] = xi[i] * inv * fn[i] * (1.0f + fm[HIDDEN + i]) + fm[i];
                for (int j = 0; j < 96; j++) {
                    double acc = vob[j];
                    for (int i = 0; i < HIDDEN; i++) acc += (double)vow[(size_t)j*HIDDEN+i] * hn[i];
                    vh[(size_t)q*96+j] = (float)acc;
                }
                for (int j = 0; j < 32; j++) {
                    double acc = aob[j];
                    for (int i = 0; i < HIDDEN; i++) acc += (double)aow[(size_t)j*HIDDEN+i] * hn[i];
                    ah[(size_t)q*32+j] = (float)acc;
                }
            }
            FILE *ff = fopen("build/h3_final_video.bin", "wb"); fwrite(vh, 4, (size_t)SEQ_LEN*96, ff); fclose(ff);
            ff = fopen("build/h3_final_audio.bin", "wb"); fwrite(ah, 4, (size_t)SEQ_LEN*32, ff); fclose(ff);
            printf("FINAL_LAYER dumped video[%d,96] audio[%d,32]\n", SEQ_LEN, SEQ_LEN);
            free(vh); free(ah); free(hn); free(fm);
        } else printf("FINAL_LAYER weights missing\n");
        free(fn); free(faw); free(fab); free(vow); free(vob); free(aow); free(aob);
    }
    { FILE *f = fopen("build/h3_final_x.bin", "wb"); if (f) { fwrite(x, 4, (size_t)SEQ_LEN * HIDDEN, f); fclose(f); } }
    free(x); free(temb); free(adaln); free(rc); free(rs); free(scratch);
    st_close(g_ctx);
    return 0;
}
