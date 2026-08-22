/*
 * tools/rvq_quantizer_main.c - Test harness for wubumm_rvq_quantizer.
 *
 * If no codebook file is given, generates a synthetic one, then exercises
 * quantize/dequantize and reports roundtrip RMSE.
 */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <string.h>
#include "wubumm_rvq_quantizer.h"

/* Write a synthetic codebook file (random unit vectors) for testing. */
static int make_test_codebook(const char *path) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;

    rvq_file_header_t hdr = {
        .magic = RVQ_MAGIC,
        .version = RVQ_VERSION,
        .num_layers = RVQ_NUM_LAYERS,
        .dim = RVQ_DIM,
        .codebook_sizes = { RVQ_CODES_LAYER0, RVQ_CODES_REST, RVQ_CODES_REST,
                            RVQ_CODES_REST, RVQ_CODES_REST, RVQ_CODES_REST,
                            RVQ_CODES_REST, RVQ_CODES_REST }
    };
    fwrite(&hdr, sizeof(hdr), 1, f);

    srand(42);
    float *buf = (float *)malloc((size_t)RVQ_CODES_LAYER0 * RVQ_DIM * sizeof(float));

    for (int l = 0; l < RVQ_NUM_LAYERS; l++) {
        int nc = hdr.codebook_sizes[l];
        for (int i = 0; i < nc * RVQ_DIM; i++)
            buf[i] = ((float)rand() / RAND_MAX - 0.5f) * 2.0f;
        fwrite(buf, sizeof(float), (size_t)nc * RVQ_DIM, f);
        printf("  wrote layer %d: %d codes x %d dim\n", l, nc, RVQ_DIM);
    }

    free(buf);
    fclose(f);
    return 0;
}

int main(int argc, char **argv) {
    const char *path = "build/rvq_codebooks/rvq_codebooks.bin";

    if (argc > 1)
        path = argv[1];
    else {
        printf("[test] No codebook given, generating synthetic test file...\n");
        if (make_test_codebook(path) != 0) {
            fprintf(stderr, "Failed to create test codebook\n");
            return 1;
        }
    }

    rvq_quantizer_t rq;
    memset(&rq, 0, sizeof(rq));
    if (rvq_load_codebook(&rq, path) != 0)
        return 1;

    /* --- Single-vector roundtrip test --- */
    printf("\n[test] Single-vector roundtrip:\n");
    float latent[RVQ_DIM];
    srand(123);
    for (int d = 0; d < RVQ_DIM; d++)
        latent[d] = ((float)rand() / RAND_MAX - 0.5f) * 4.0f;

    int codes[RVQ_NUM_LAYERS];
    float recon[RVQ_DIM];

    rvq_quantize(&rq, latent, codes);
    rvq_dequantize(&rq, codes, recon);

    printf("  codes: [%d", codes[0]);
    for (int l = 1; l < RVQ_NUM_LAYERS; l++)
        printf(", %d", codes[l]);
    printf("]\n");

    /* Validate code ranges */
    int valid = 1;
    if (codes[0] < 0 || codes[0] >= RVQ_CODES_LAYER0) {
        printf("  ERROR: layer0 code %d out of range [0,%d)\n", codes[0], RVQ_CODES_LAYER0);
        valid = 0;
    }
    for (int l = 1; l < RVQ_NUM_LAYERS; l++) {
        if (codes[l] < 0 || codes[l] >= RVQ_CODES_REST) {
            printf("  ERROR: layer%d code %d out of range [0,%d)\n", l, codes[l], RVQ_CODES_REST);
            valid = 0;
        }
    }
    printf("  Code ranges: %s\n", valid ? "OK" : "FAILED");

    /* Compute RMSE */
    float mse = 0;
    for (int d = 0; d < RVQ_DIM; d++) {
        float diff = latent[d] - recon[d];
        mse += diff * diff;
    }
    mse /= RVQ_DIM;
    printf("  Roundtrip RMSE: %.6f\n", sqrtf(mse));

    /* --- Batch test (T=100) --- */
    printf("\n[test] Batch roundtrip (T=100):\n");
    int T = 100;
    float *latents = (float *)malloc((size_t)T * RVQ_DIM * sizeof(float));
    int *all_codes = (int *)malloc((size_t)T * RVQ_NUM_LAYERS * sizeof(int));
    float *recons = (float *)malloc((size_t)T * RVQ_DIM * sizeof(float));

    for (int i = 0; i < T * RVQ_DIM; i++)
        latents[i] = ((float)rand() / RAND_MAX - 0.5f) * 4.0f;

    clock_t t0 = clock();
    rvq_quantize_batch(&rq, latents, all_codes, T);
    clock_t t1 = clock();
    rvq_dequantize_batch(&rq, all_codes, recons, T);
    clock_t t2 = clock();

    float batch_mse = 0;
    for (int i = 0; i < T * RVQ_DIM; i++) {
        float diff = latents[i] - recons[i];
        batch_mse += diff * diff;
    }
    batch_mse /= (T * RVQ_DIM);
    printf("  Batch RMSE: %.6f\n", sqrtf(batch_mse));

    double q_ms = (double)(t1 - t0) / CLOCKS_PER_SEC * 1000.0;
    double dq_ms = (double)(t2 - t1) / CLOCKS_PER_SEC * 1000.0;
    printf("  Quantize:  %.2f ms (%.3f ms/frame)\n", q_ms, q_ms / T);
    printf("  Dequantize: %.2f ms (%.3f ms/frame)\n", dq_ms, dq_ms / T);

    /* --- Layer contribution analysis --- */
    printf("\n[test] Per-layer residual reduction:\n");
    float residual[RVQ_DIM];
    memcpy(residual, latent, RVQ_DIM * sizeof(float));
    for (int l = 0; l < RVQ_NUM_LAYERS; l++) {
        float rnorm_in = 0;
        for (int d = 0; d < RVQ_DIM; d++)
            rnorm_in += residual[d] * residual[d];
        rnorm_in = sqrtf(rnorm_in / RVQ_DIM);

        const float *cb = rq.codebook[l] + (size_t)codes[l] * RVQ_DIM;
        for (int d = 0; d < RVQ_DIM; d++)
            residual[d] -= cb[d];

        float rnorm_out = 0;
        for (int d = 0; d < RVQ_DIM; d++)
            rnorm_out += residual[d] * residual[d];
        rnorm_out = sqrtf(rnorm_out / RVQ_DIM);

        printf("  Layer %d: |residual| %.4f -> %.4f (code=%d)\n",
               l, rnorm_in, rnorm_out, codes[l]);
    }

    free(latents);
    free(all_codes);
    free(recons);
    rvq_free(&rq);

    printf("\n[test] DONE\n");
    return 0;
}