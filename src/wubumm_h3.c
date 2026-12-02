/* wubumm_h3.c — Implementation of the public H3 API.
 * Exposes h3_init(), h3_denoise(), h3_cleanup() for Python ctypes.
 */
#include "wubumm_h3.h"
#include "wubumm_h3block_q8.h"
#include "wubumm_h3_rope.h"
#include "h3_latent_pin.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

#define H 5376
#define HEADS 56
#define HD 128
#define IH (HEADS*HD)  /* 7168 */
#define FD 14336
#define TE 8
#define MOD 3
#define LAYERS 50

/* Weight cache */
typedef struct {
    int8_t *q, *k, *v, *out, *ff1, *ffg, *ff2;
    float *sq, *sk, *sv, *sout, *sff1, *sffg, *sff2;
    float *nq_w, *nk_w, *ada_w, *ada_b, *norm1_w, *norm2_w;
} cached_block_t;

static cached_block_t block_cache[LAYERS];
static int initialized = 0;
static char weights_dir[1024] = "build/h3_q8_weights";

/* Final layer weights */
static float *final_norm_weight;
static float *final_video_out_weight;
static float *final_video_out_bias;

static void *load_file(const char *name, size_t expected) {
    char path[2048];
    snprintf(path, 2048, "%s/%s", weights_dir, name);
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "FAIL: %s\n", path); exit(1); }
    void *buf = malloc(expected);
    fread(buf, 1, expected, f);
    fclose(f);
    return buf;
}

static void load_all_weights() {
    size_t wq_n = (size_t)IH*H, wo_n = (size_t)H*IH, wf_n = (size_t)FD*H, wf2_n = (size_t)H*FD;
    
    for (int bl = 0; bl < LAYERS; bl++) {
        cached_block_t *b = &block_cache[bl];
        char name[256];
        #define LOAD_CACHED(buf, fmt, sz) { snprintf(name, 256, fmt, bl); buf = load_file(name, sz); }
        LOAD_CACHED(b->q, "block_%d_q.i8", wq_n);
        LOAD_CACHED(b->k, "block_%d_k.i8", wq_n);
        LOAD_CACHED(b->v, "block_%d_v.i8", wq_n);
        LOAD_CACHED(b->out, "block_%d_out.i8", wo_n);
        LOAD_CACHED(b->ff1, "block_%d_ff1.i8", wf_n);
        LOAD_CACHED(b->ffg, "block_%d_ffg.i8", wf_n);
        LOAD_CACHED(b->ff2, "block_%d_ff2.i8", wf2_n);
        LOAD_CACHED(b->sq, "block_%d_q.scale", IH*sizeof(float));
        LOAD_CACHED(b->sk, "block_%d_k.scale", IH*sizeof(float));
        LOAD_CACHED(b->sv, "block_%d_v.scale", IH*sizeof(float));
        LOAD_CACHED(b->sout, "block_%d_out.scale", H*sizeof(float));
        LOAD_CACHED(b->sff1, "block_%d_ff1.scale", FD*sizeof(float));
        LOAD_CACHED(b->sffg, "block_%d_ffg.scale", FD*sizeof(float));
        LOAD_CACHED(b->sff2, "block_%d_ff2.scale", H*sizeof(float));
        LOAD_CACHED(b->nq_w, "block_%d_nq_w.f32", HD*sizeof(float));
        LOAD_CACHED(b->nk_w, "block_%d_nk_w.f32", HD*sizeof(float));
        LOAD_CACHED(b->ada_w, "block_%d_adaln_w.f32", 6*MOD*H*TE*sizeof(float));
        LOAD_CACHED(b->ada_b, "block_%d_adaln_b.f32", 6*MOD*H*sizeof(float));
        LOAD_CACHED(b->norm1_w, "block_%d_norm1_w.f32", H*sizeof(float));
        LOAD_CACHED(b->norm2_w, "blocks.%d_norm2_w.f32", H*sizeof(float));
        #undef LOAD_CACHED
    }
}

int h3_init(const char *dir) {
    if (initialized) return 0;
    if (dir) strncpy(weights_dir, dir, 1023);
    load_all_weights();
    initialized = 1;
    fprintf(stderr, "H3 engine ready (%.1f GB weights cached)\n",
        ((double)(size_t)IH*H*3 + (size_t)H*IH + (size_t)FD*H*2 + (size_t)H*FD) * 1e-9);
    
    /* Load final layer weights */
    final_norm_weight = load_file("final_layer_norm_weight.f32", H * sizeof(float));
    final_video_out_weight = load_file("final_layer_video_out_weight.f32", 96 * H * sizeof(float));
    final_video_out_bias = load_file("final_layer_video_out_bias.f32", 96 * sizeof(float));
    
    return 0;
}

static void forward_transformer(float *x, int tokens, float *temb) {
    /* Load or generate RoPE tables */
    char path[2048];
    float *rot_cos = (float*)malloc(tokens * 96 * sizeof(float));
    float *rot_sin = (float*)malloc(tokens * 96 * sizeof(float));

    /*
     * Reference-faithful rotary basis.
     *
     * The packed layout gives every row a float64 (t, h, w): the text length offsets the media
     * clock and the temporal axis advances 5/3 per pixel frame. When a take writes those rows
     * (<weights_dir>/positions.txt) plus the checkpoint's own rope.inv_freq, the tables come from
     * them. The fallback below rotates by TOKEN INDEX on a single axis, which is not the model:
     * spatial rows share a rotation they should not share and the fractional clock is dropped.
     * H3_ROPE_PACKED=1 makes a missing or mismatched file a hard error, so a run billed as
     * reference-faithful can never silently take the fallback.
     */
    const char *rope_env = getenv("H3_ROPE_PACKED");
    const int rope_required = rope_env && rope_env[0] && rope_env[0] != '0';
    int packed = wubumm_h3_rope_tables_from_dir(weights_dir, tokens, rot_cos, rot_sin, rope_required);
    if (packed < 0) {
        fprintf(stderr, "h3: aborting instead of running on the legacy token-index rotary basis\n");
        exit(2);
    }

    FILE *rf = NULL;
    if (!packed) {
    snprintf(path, 2048, "%s/inp_rot_cos.f32", weights_dir);
    rf = fopen(path, "rb");
    if (rf) {
        size_t nread = fread(rot_cos, sizeof(float), tokens * 96, rf);
        fclose(rf);
        if (nread != (size_t)(tokens * 96)) {
            /* File too small — regenerate */
            for (int p = 0; p < tokens; p++)
                for (int d = 0; d < 48; d++) {
                    float freq = 1.0f / powf(10000.0f, (float)(2*d) / 96.0f);
                    float angle = p * freq;
                    rot_cos[p*96+d] = cosf(angle);
                    rot_cos[p*96+d+48] = cosf(angle);
                }
        }
    } else {
        /* Generate RoPE tables */
        for (int p = 0; p < tokens; p++)
            for (int d = 0; d < 48; d++) {
                float freq = 1.0f / powf(10000.0f, (float)(2*d) / 96.0f);
                float angle = p * freq;
                rot_cos[p*96+d] = cosf(angle);
                rot_cos[p*96+d+48] = cosf(angle);
            }
    }
    
    snprintf(path, 2048, "%s/inp_rot_sin.f32", weights_dir);
    rf = fopen(path, "rb");
    if (rf) {
        size_t nread = fread(rot_sin, sizeof(float), tokens * 96, rf);
        fclose(rf);
        if (nread != (size_t)(tokens * 96)) {
            for (int p = 0; p < tokens; p++)
                for (int d = 0; d < 48; d++) {
                    float freq = 1.0f / powf(10000.0f, (float)(2*d) / 96.0f);
                    float angle = p * freq;
                    rot_sin[p*96+d] = sinf(angle);
                    rot_sin[p*96+d+48] = sinf(angle);
                }
        }
    } else {
        for (int p = 0; p < tokens; p++)
            for (int d = 0; d < 48; d++) {
                float freq = 1.0f / powf(10000.0f, (float)(2*d) / 96.0f);
                float angle = p * freq;
                rot_sin[p*96+d] = sinf(angle);
                rot_sin[p*96+d+48] = sinf(angle);
            }
    }
    }  /* !packed */
    int *adaln_idx = (int*)malloc(tokens * sizeof(int));
    snprintf(path, 2048, "%s/inp_adaln_idx.i32", weights_dir);
    rf = fopen(path, "rb");
    if (rf) { fread(adaln_idx, sizeof(int), tokens, rf); fclose(rf); }
    else { memset(adaln_idx, 0, tokens * sizeof(int)); }

    /* Block function manages its own memory via declarative graph */

    wubumm_h3block_q8_t blk;
    for (int bl = 0; bl < LAYERS; bl++) {
        cached_block_t *b = &block_cache[bl];
        wubumm_h3block_q8_init(&blk, H, HEADS, HD, FD, TE);
        blk.q_q = b->q; blk.q_k = b->k; blk.q_v = b->v; blk.q_out = b->out;
        blk.q_ff1 = b->ff1; blk.q_ffg = b->ffg; blk.q_ff2 = b->ff2;
        blk.row_scales_q = b->sq; blk.row_scales_k = b->sk; blk.row_scales_v = b->sv;
        blk.row_scales_out = b->sout; blk.row_scales_ff1 = b->sff1;
        blk.row_scales_ffg = b->sffg; blk.row_scales_ff2 = b->sff2;
        blk.nq_w = b->nq_w; blk.nk_w = b->nk_w;
        blk.ada_w = b->ada_w; blk.ada_b = b->ada_b;
        blk.norm1_w = b->norm1_w; blk.norm2_w = b->norm2_w;

        int ret = wubumm_h3block_q8_forward(&blk, x, temb, adaln_idx, rot_cos, rot_sin, tokens, 96, NULL, 0);
        if (ret != 0) {
            break;
        }
    }

    free(rot_cos); free(rot_sin); free(adaln_idx);
}

/* Final layer: LayerNorm + Video projection */
static void final_layer_forward(float *x, int tokens) {
    /* LayerNorm */
    for (int s = 0; s < tokens; s++) {
        float *xi = x + s * H;
        /* Compute mean and variance */
        double mean = 0, var = 0;
        for (int i = 0; i < H; i++) mean += xi[i];
        mean /= H;
        for (int i = 0; i < H; i++) { float d = xi[i] - mean; var += d * d; }
        var /= H;
        float inv_std = 1.0f / sqrtf(var + 1e-5f);
        /* Normalize and scale */
        for (int i = 0; i < H; i++)
            xi[i] = (xi[i] - mean) * inv_std * final_norm_weight[i];
    }
    
    /* Video projection: [tokens, H] -> [tokens, 96] */
    float *out = (float*)malloc(tokens * 96 * sizeof(float));
    for (int s = 0; s < tokens; s++) {
        for (int o = 0; o < 96; o++) {
            float sum = final_video_out_bias[o];
            for (int i = 0; i < H; i++)
                sum += x[s * H + i] * final_video_out_weight[o * H + i];
            out[s * 96 + o] = sum;
        }
    }
    
    /* Copy back (in-place, 96 < H so it fits) */
    for (int i = 0; i < tokens * 96; i++)
        x[i] = out[i];
    free(out);
}



int h3_run_block(float *x, int tokens, float *temb, int block_idx) {
    if (!initialized) h3_init(NULL);
    if (block_idx < 0 || block_idx >= LAYERS) return -1;
    
    /* Load RoPE tables */
    char path[2048];
    snprintf(path, 2048, "%s/inp_rot_cos.f32", weights_dir);
    float *rot_cos = (float*)malloc(tokens * 96 * sizeof(float));
    if (!rot_cos) { fprintf(stderr, "MALLOC rot_cos FAILED!\n"); return -1; }
    FILE *rf = fopen(path, "rb");
    if (rf) { fread(rot_cos, sizeof(float), tokens * 96, rf); fclose(rf); }
    else { for (int i = 0; i < tokens * 96; i++) rot_cos[i] = 1.0f; }
    
    snprintf(path, 2048, "%s/inp_rot_sin.f32", weights_dir);
    float *rot_sin = (float*)malloc(tokens * 96 * sizeof(float));
    rf = fopen(path, "rb");
    if (rf) { fread(rot_sin, sizeof(float), tokens * 96, rf); fclose(rf); }
    else { memset(rot_sin, 0, tokens * 96 * sizeof(float)); }
    int *adaln_idx = (int*)malloc(tokens * sizeof(int));
    snprintf(path, 2048, "%s/inp_adaln_idx.i32", weights_dir);
    rf = fopen(path, "rb");
    if (rf) { fread(adaln_idx, sizeof(int), tokens, rf); fclose(rf); }
    else { memset(adaln_idx, 0, tokens * sizeof(int)); }
    
    cached_block_t *b = &block_cache[block_idx];
    wubumm_h3block_q8_t blk;
    wubumm_h3block_q8_init(&blk, H, HEADS, HD, FD, TE);
    blk.q_q = b->q; blk.q_k = b->k; blk.q_v = b->v; blk.q_out = b->out;
    blk.q_ff1 = b->ff1; blk.q_ffg = b->ffg; blk.q_ff2 = b->ff2;
    blk.row_scales_q = b->sq; blk.row_scales_k = b->sk; blk.row_scales_v = b->sv;
    blk.row_scales_out = b->sout; blk.row_scales_ff1 = b->sff1;
    blk.row_scales_ffg = b->sffg; blk.row_scales_ff2 = b->sff2;
    blk.nq_w = b->nq_w; blk.nk_w = b->nk_w;
    blk.ada_w = b->ada_w; blk.ada_b = b->ada_b;
    blk.norm1_w = b->norm1_w; blk.norm2_w = b->norm2_w;
    
    /* Block function manages its own memory via declarative graph */
    wubumm_h3block_q8_forward(&blk, x, temb, adaln_idx, rot_cos, rot_sin, tokens, 96, NULL, 0);

    free(rot_cos); free(rot_sin); free(adaln_idx);
    return 0;
}

int h3_transformer_only(float *x, int tokens, float *temb) {
    if (!initialized) h3_init(NULL);
    forward_transformer(x, tokens, temb);
    return 0;
}

int h3_denoise(float *latents, int tokens, int hidden, int num_steps,
               float sigma_max, float sigma_min, int *out_dim) {
    if (!initialized) h3_init(NULL);
    
    float temb[8] = {0};
    
    int n = tokens * hidden;
    float *x_before = (float*)malloc(n * sizeof(float));
    float *velocity = (float*)malloc(n * sizeof(float));

    /* Latent pinning, opt-in via H3_PIN=1 (default OFF so default-path bytes cannot change).
     * Keeps the top band of every frame byte-exact at every step; the sampler drifts it otherwise. */
    h3_pin_t *pin = NULL;
    float *pin_src = NULL;
    {
        const char *e = getenv("H3_PIN");
        if (e && e[0] == '1') {
            const char *sf = getenv("H3_PIN_FRAMES"), *sr = getenv("H3_PIN_ROWS");
            const char *sc = getenv("H3_PIN_COLS"),   *st = getenv("H3_PIN_TOP");
            size_t fr = sf ? (size_t)atoi(sf) : 0, ro = sr ? (size_t)atoi(sr) : 0;
            size_t co = sc ? (size_t)atoi(sc) : 0, tp = st ? (size_t)atoi(st) : 0;
            if (fr && ro && co && tp && fr * ro * co == (size_t)tokens && tp <= ro) {
                pin = h3_pin_create_tokens(fr, ro, co, tp);
                pin_src = pin ? (float*)malloc((size_t)n * sizeof(float)) : NULL;
                if (pin && pin_src) {
                    memcpy(pin_src, latents, (size_t)n * sizeof(float));
                    fprintf(stderr, "H3-PIN: %zux%zux%zu latent, pinning top %zu rows, %.1f%% generated\n",
                            fr, ro, co, tp, 100.0 * h3_pin_generated_fraction(pin));
                } else { h3_pin_destroy(pin); pin = NULL; free(pin_src); pin_src = NULL; }
            } else {
                fprintf(stderr, "H3-PIN: bad geometry (%zux%zux%zu top=%zu) for tokens=%d\n",
                        fr, ro, co, tp, tokens);
            }
        }
    }
    
    for (int step = 0; step < num_steps; step++) {
        float t = (float)step / (num_steps - 1);
        float sigma = sigma_max * (1.0f - t) + sigma_min * t;
        float dt = (step < num_steps - 1) ?
            (sigma_max * (1.0f - (float)(step+1)/(num_steps-1)) + sigma_min * (float)(step+1)/(num_steps-1) - sigma) : 0;
        
        /* Save x before transformer */
        memcpy(x_before, latents, n * sizeof(float));
        
        /* Transformer forward: predicts velocity, modifies latents in-place */
        temb[0] = sigma;
        forward_transformer(latents, tokens, temb);
        
        /* Compute velocity: v = transformer(x) - x */
        for (int i = 0; i < n; i++)
            velocity[i] = latents[i] - x_before[i];
        
        /* Euler step: x = x_before + dt * v */
        for (int i = 0; i < n; i++)
            latents[i] = x_before[i] + dt * velocity[i];

        /* Re-pin every step, after the solver has moved things. Pinning only at step 0 does not work. */
        if (pin) h3_pin_apply_tokens(pin, latents, pin_src, (size_t)hidden);
    }
    h3_pin_destroy(pin);
    free(pin_src);
    
    free(x_before);
    free(velocity);
    
    /* Apply final layer: [tokens, 5376] -> [tokens, 96] for VAE decode */
    final_layer_forward(latents, tokens);
    
    if (out_dim) *out_dim = 96;
    return 0;
}

void h3_cleanup(void) {
    if (!initialized) return;
    for (int bl = 0; bl < LAYERS; bl++) {
        cached_block_t *b = &block_cache[bl];
        free(b->q); free(b->k); free(b->v); free(b->out);
        free(b->ff1); free(b->ffg); free(b->ff2);
        free(b->sq); free(b->sk); free(b->sv); free(b->sout);
        free(b->sff1); free(b->sffg); free(b->sff2);
        free(b->nq_w); free(b->nk_w); free(b->ada_w); free(b->ada_b);
        free(b->norm1_w); free(b->norm2_w);
    }
    initialized = 0;
}
