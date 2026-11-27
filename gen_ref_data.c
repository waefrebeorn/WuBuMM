/**
 * Generate reference data for pipeline verification.
 * Uses C rand() with seed 42 to match the pipeline exactly.
 * Saves: patches, gemm_output (before bias), patch_output (after bias)
 */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#define NUM_PATCHES 784
#define H 5376
#define VIDEO_CH 96
#define LATENT_C 24
#define LATENT_T 7
#define LATENT_H 16
#define LATENT_W 28

int main() {
    printf("=== Generating Reference Data (C rand) ===\n");

    /* Create latent with C rand (same as pipeline) */
    size_t latent_elems = LATENT_C * LATENT_T * LATENT_H * LATENT_W;
    float *latent = (float*)malloc(latent_elems * sizeof(float));
    srand(42);
    for (size_t i = 0; i < latent_elems; i++)
        latent[i] = ((float)rand() / RAND_MAX - 0.5f) * 2.0f;

    printf("Latent: %zu elems, mean=%.6f, std=%.6f\n", latent_elems, 0.0, 0.0);

    /* Patchify (same as pipeline) */
    float *patches = (float*)malloc((size_t)NUM_PATCHES * VIDEO_CH * sizeof(float));
    int pidx = 0;
    for (int t = 0; t < LATENT_T; t++)
        for (int h = 0; h < LATENT_H; h += 2)
            for (int w = 0; w < LATENT_W; w += 2) {
                int idx = 0;
                for (int c = 0; c < LATENT_C; c++)
                    for (int dh = 0; dh < 2; dh++)
                        for (int dw = 0; dw < 2; dw++)
                            patches[pidx * VIDEO_CH + idx++] = latent[((size_t)c * LATENT_T + t) * LATENT_H * LATENT_W + (h+dh) * LATENT_W + (w+dw)];
                pidx++;
            }
    printf("Patches: %d\n", pidx);

    /* Load weight */
    float *weight = (float*)malloc((size_t)H * VIDEO_CH * sizeof(float));
    float *bias = (float*)malloc(H * sizeof(float));
    FILE *f = fopen("build/h3_q8_weights/video_patch_proj_weight.f32", "rb");
    fread(weight, 1, (size_t)H * VIDEO_CH * sizeof(float), f);
    fclose(f);
    f = fopen("build/h3_q8_weights/video_patch_proj_bias.f32", "rb");
    fread(bias, 1, H * sizeof(float), f);
    fclose(f);

    /* CPU GEMM */
    printf("Computing GEMM...\n");
    size_t output_elems = (size_t)NUM_PATCHES * H;
    float *gemm_out = (float*)malloc(output_elems * sizeof(float));
    float *patch_out = (float*)malloc(output_elems * sizeof(float));

    for (int row = 0; row < NUM_PATCHES; row++) {
        for (int col = 0; col < H; col++) {
            float sum = 0;
            for (int k = 0; k < VIDEO_CH; k++)
                sum += patches[row * VIDEO_CH + k] * weight[col * VIDEO_CH + k];
            gemm_out[row * H + col] = sum;
            patch_out[row * H + col] = sum + bias[col];
        }
    }

    printf("GEMM done: [0,0]=%.6f, [0,1]=%.6f\n", gemm_out[0], gemm_out[1]);

    /* Save */
    f = fopen("build/ref_gemm_c.bin", "wb");
    int dims[2] = {NUM_PATCHES, H};
    fwrite(dims, sizeof(int), 2, f);
    fwrite(gemm_out, sizeof(float), output_elems, f);
    fclose(f);

    f = fopen("build/ref_patch_c.bin", "wb");
    fwrite(dims, sizeof(int), 2, f);
    fwrite(patch_out, sizeof(float), output_elems, f);
    fclose(f);

    f = fopen("build/ref_patches.bin", "wb");
    int pdims[2] = {NUM_PATCHES, VIDEO_CH};
    fwrite(pdims, sizeof(int), 2, f);
    fwrite(patches, sizeof(float), (size_t)NUM_PATCHES * VIDEO_CH, f);
    fclose(f);

    printf("Saved: ref_gemm_c.bin, ref_patch_c.bin, ref_patches.bin\n");

    free(latent); free(patches); free(weight); free(bias);
    free(gemm_out); free(patch_out);
    return 0;
}
