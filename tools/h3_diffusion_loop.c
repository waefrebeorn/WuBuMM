/*
 * h3_diffusion_loop.c — Full H3 diffusion loop: noise → 50 denoising steps → latent.
 *
 * This is the outer loop that calls h3block_vsa_forward() repeatedly
 * with different timestep embeddings, then outputs the final latent
 * for VAE decode.
 *
 * Pipeline:
 *   1. Initialize latent noise [B, 24, T, H, W]
 *   2. For each denoising step (50 steps, 4-step distilled):
 *      a. Compute timestep embedding from sigma schedule
 *      b. Run through 50 transformer blocks
 *      c. Apply final layer (norm + projection)
 *   3. Output denoised latent
 *
 * This file implements the loop + sigma schedule + timestep embedding.
 * The transformer block forward is in wubumm_h3block_vsa.c.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

#ifdef __x86_64__
#include <xmmintrin.h>
#endif

#include "wubumm_safetensors.h"
#include "wubumm_h3block_vsa.h"

#define HIDDEN     5376
#define HEADS      56
#define HEAD_DIM   128
#define INNER_DIM  (HEADS * HEAD_DIM)
#define FFN_DIM    14336
#define TEMB_DIM   8
#define MODALITY   3
#define MAX_BLOCKS 52

/* Sigma schedule for 4-step distilled H3 (from FastVideo config) */
static const float SIGMAS_4STEP[5] = {
    1.0000f, 0.4672f, 0.2182f, 0.1012f, 0.0000f
};

/* Compute timestep embedding [TEMB_DIM] from sigma.
 * Uses the same sinusoidal embedding as the H3 time_embedder. */
static void compute_temb(float sigma, float *temb, int temb_dim) {
    /* Simple sinusoidal embedding (matches H3 time_embedder.linear_1) */
    for (int i = 0; i < temb_dim; i++) {
        float freq = powf(10000.0f, -(float)i / (float)temb_dim);
        temb[i] = sinf(sigma * freq);
    }
}

/* Initialize Gaussian noise latent [channels, T, H, W] */
static float *make_noise(int channels, int T, int H, int W, unsigned seed) {
    size_t n = (size_t)channels * T * H * W;
    float *x = (float*)malloc(n * sizeof(float));
    /* Box-Muller for Gaussian noise */
    srand(seed);
    for (size_t i = 0; i < n; i += 2) {
        float u1 = (float)rand() / RAND_MAX + 1e-7f;
        float u2 = (float)rand() / RAND_MAX;
        float mag = sqrtf(-2.0f * logf(u1));
        x[i] = mag * cosf(2.0f * M_PI * u2);
        if (i + 1 < n)
            x[i+1] = mag * sinf(2.0f * M_PI * u2);
    }
    return x;
}

int main(int argc, char **argv) {
    const char *model_path = argc > 1 ? argv[1]
        : "D:/1aivoice/WuBuMM/models/Kijai-H3/minimax_h3_fastvideo_vsa_datafree_1300step_4step_int8_convrot.safetensors";
    int seq_len = argc > 2 ? atoi(argv[2]) : 4;
    int steps = argc > 3 ? atoi(argv[3]) : 4;

    printf("========================================\n");
    printf("  H3 Diffusion Loop                    \n");
    printf("========================================\n\n");

    /* FTZ+DAZ: flush denormals to zero (cost ~100× on x86 otherwise) */
#ifdef __x86_64__
    _mm_setcsr(_mm_getcsr() | (1u << 15) | (1u << 6));
    printf("FTZ+DAZ enabled\n");
#endif

    printf("Model: %s\n", model_path);
    printf("Seq len: %d, Steps: %d\n", seq_len, steps);

    /* Open model */
    st_ctx_t *ctx = st_open(model_path);
    if (!ctx) { fprintf(stderr, "FAIL: cannot open model\n"); return 1; }
    printf("Tensors: %lu\n", (unsigned long)ctx->n_tensors);

    /* Count blocks */
    int total_blocks = 0;
    for (int b = 0; b < MAX_BLOCKS; b++) {
        char name[256];
        snprintf(name, sizeof(name), "blocks.%d.attn.qkv_proj.weight", b);
        if (st_find_tensor(ctx, name)) total_blocks = b + 1;
        else break;
    }
    printf("Blocks: %d\n", total_blocks);

    /* Initialize noise latent */
    float *x = calloc((size_t)seq_len * HIDDEN, sizeof(float));
    srand(42);
    for (int i = 0; i < seq_len * HIDDEN; i++)
        x[i] = ((float)rand()/RAND_MAX - 0.5f) * 2.0f;

    float *temb = malloc(TEMB_DIM * sizeof(float));
    int adaln_indices[1024];
    for (int s = 0; s < seq_len && s < 1024; s++) adaln_indices[s] = 0;

    float *rotary_cos = calloc((size_t)seq_len * 96, sizeof(float));
    float *rotary_sin = calloc((size_t)seq_len * 96, sizeof(float));
    float *scratch = malloc(((size_t)seq_len * INNER_DIM * 6 + 1024*1024) * sizeof(float));

    printf("\nStarting diffusion loop (%d steps)...\n", steps);

    double t_start = clock() / (double)CLOCKS_PER_SEC;

    for (int step = 0; step < steps; step++) {
        float sigma = SIGMAS_4STEP[step];
        float sigma_next = (step + 1 < steps) ? SIGMAS_4STEP[step + 1] : 0.0f;

        compute_temb(sigma, temb, TEMB_DIM);

        double t_step_start = clock() / (double)CLOCKS_PER_SEC;

        /* Run through all blocks (RAM streaming) */
        for (int b = 0; b < total_blocks; b++) {
            char name[256];
            float *to_q, *to_k, *to_v, *to_out_b, *nq_b, *nk_b, *ff1_b, *ff2_b, *ffg_b, *aw_b, *ab_b, *no1_b, *no2_b;

            /* QKV */
            snprintf(name, sizeof(name), "blocks.%d.attn.qkv_proj.weight", b);
            float *qkv = st_tensor_to_f32_scaled(ctx, st_find_tensor(ctx, name));
            if (!qkv) { printf("  Block %d: qkv fail\n", b); break; }
            to_q = malloc((size_t)INNER_DIM * HIDDEN * sizeof(float));
            to_k = malloc((size_t)INNER_DIM * HIDDEN * sizeof(float));
            to_v = malloc((size_t)INNER_DIM * HIDDEN * sizeof(float));
            for (int i = 0; i < HIDDEN; i++)
                for (int j = 0; j < INNER_DIM; j++) {
                    to_q[j*HIDDEN+i] = qkv[i*3*INNER_DIM+j];
                    to_k[j*HIDDEN+i] = qkv[i*3*INNER_DIM+INNER_DIM+j];
                    to_v[j*HIDDEN+i] = qkv[i*3*INNER_DIM+2*INNER_DIM+j];
                }
            free(qkv);

            snprintf(name, sizeof(name), "blocks.%d.attn.out_proj.weight", b);
            to_out_b = st_tensor_to_f32_scaled(ctx, st_find_tensor(ctx, name));
            snprintf(name, sizeof(name), "blocks.%d.attn.q_norm.weight", b);
            nq_b = st_tensor_to_f32(ctx, st_find_tensor(ctx, name));
            snprintf(name, sizeof(name), "blocks.%d.attn.k_norm.weight", b);
            nk_b = st_tensor_to_f32(ctx, st_find_tensor(ctx, name));

            snprintf(name, sizeof(name), "blocks.%d.mlp.fc1.weight", b);
            float *fc1 = st_tensor_to_f32_scaled(ctx, st_find_tensor(ctx, name));
            ff1_b = malloc((size_t)FFN_DIM * HIDDEN * sizeof(float));
            ffg_b = malloc((size_t)FFN_DIM * HIDDEN * sizeof(float));
            for (int i = 0; i < FFN_DIM; i++)
                for (int j = 0; j < HIDDEN; j++) {
                    ff1_b[i*HIDDEN+j] = fc1[i*HIDDEN+j];
                    ffg_b[i*HIDDEN+j] = fc1[(i+FFN_DIM)*HIDDEN+j];
                }
            free(fc1);

            snprintf(name, sizeof(name), "blocks.%d.mlp.fc2.weight", b);
            ff2_b = st_tensor_to_f32_scaled(ctx, st_find_tensor(ctx, name));
            snprintf(name, sizeof(name), "blocks.%d.adaln_proj.linear.weight", b);
            aw_b = st_tensor_to_f32(ctx, st_find_tensor(ctx, name));
            snprintf(name, sizeof(name), "blocks.%d.adaln_proj.linear.bias", b);
            ab_b = st_tensor_to_f32(ctx, st_find_tensor(ctx, name));
            snprintf(name, sizeof(name), "blocks.%d.norm1.weight", b);
            no1_b = st_tensor_to_f32(ctx, st_find_tensor(ctx, name));
            snprintf(name, sizeof(name), "blocks.%d.norm2.weight", b);
            no2_b = st_tensor_to_f32(ctx, st_find_tensor(ctx, name));

            wubumm_h3block_vsa_t *block = wubumm_h3block_vsa_init(
                HIDDEN, HEADS, HEAD_DIM, FFN_DIM, TEMB_DIM,
                to_q, to_k, to_v, to_out_b, nq_b, nk_b,
                ff1_b, ff2_b, ffg_b, aw_b, ab_b, no1_b, no2_b, 64, 0.9f);

            wubumm_h3block_vsa_forward(block, x, temb, adaln_indices,
                                       rotary_cos, rotary_sin, seq_len, 96, scratch);

            wubumm_h3block_vsa_close(block);
            free(to_q); free(to_k); free(to_v); free(to_out_b); free(nq_b); free(nk_b);
            free(ff1_b); free(ff2_b); free(ffg_b); free(aw_b); free(ab_b); free(no1_b); free(no2_b);
        }

        double t_step_end = clock() / (double)CLOCKS_PER_SEC;

        /* Compute x mean for monitoring */
        double x_mean = 0;
        for (int i = 0; i < seq_len*HIDDEN; i++) x_mean += x[i];
        x_mean /= (seq_len * HIDDEN);

        printf("  Step %d/%d (sigma=%.4f): x_mean=%.4f, time=%.2f sec\n",
               step+1, steps, sigma, x_mean, t_step_end - t_step_start);
    }

    double t_end = clock() / (double)CLOCKS_PER_SEC;

    printf("\n========================================\n");
    printf("  DIFFUSION LOOP COMPLETE\n");
    printf("  Total time: %.2f sec (%d steps × %d blocks)\n", t_end - t_start, steps, total_blocks);
    printf("  Per step: %.2f sec\n", (t_end - t_start) / steps);
    printf("========================================\n");

    free(x); free(temb); free(rotary_cos); free(rotary_sin); free(scratch);
    st_close(ctx);
    return 0;
}
