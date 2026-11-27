/*
 * h3_cache_weights.c — Pre-dequantize int8 VSA model to F32 raw files.
 *
 * Reads the Kijai int8 model, dequantizes all weights to F32, and writes
 * them to raw binary files for fast mmap loading on subsequent runs.
 *
 * Usage: h3_cache_weights.exe [model.safetensors] [output_dir]
 *
 * Output: One .bin file per weight tensor, named by tensor name.
 * A manifest.txt lists all files with their shapes.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "wubumm_safetensors.h"

int main(int argc, char **argv) {
    const char *model_path = argc > 1 ? argv[1]
        : "D:/1aivoice/WuBuMM/models/Kijai-H3/minimax_h3_fastvideo_vsa_datafree_1300step_4step_int8_convrot.safetensors";
    const char *out_dir = argc > 2 ? argv[2]
        : "D:/1aivoice/WuBuMM/models/Kijai-H3/cached_f32";

    st_ctx_t *ctx = st_open(model_path);
    if (!ctx) { printf("FAIL open\n"); return 1; }

    printf("Model: %s\n", model_path);
    printf("Tensors: %lu\n", (unsigned long)ctx->n_tensors);
    printf("Output: %s\n", out_dir);

    /* Create output dir */
#ifdef _WIN32
    mkdir(out_dir);
#else
    mkdir(out_dir, 0755);
#endif

    /* Open manifest */
    char manifest_path[1024];
    snprintf(manifest_path, sizeof(manifest_path), "%s/manifest.txt", out_dir);
    FILE *manifest = fopen(manifest_path, "w");
    if (!manifest) { printf("FAIL create manifest\n"); return 1; }

    int count = 0;
    for (uint64_t i = 0; i < ctx->n_tensors; i++) {
        const st_tensor_info_t *t = &ctx->tensors[i];

        /* Skip non-weight tensors (norms, biases, etc. are small) */
        /* Only cache the big weight matrices */
        if (t->n_elements < 1000000) continue; /* Skip < 1M elements */

        /* Dequantize to F32 */
        float *f32 = st_tensor_to_f32_scaled(ctx, t);
        if (!f32) {
            printf("  SKIP (dequant failed): %s\n", t->name);
            continue;
        }

        /* Write to file */
        char fname[512];
        /* Replace dots and slashes with underscores for filename */
        int j = 0;
        for (int k = 0; t->name[k] && j < 500; k++) {
            if (t->name[k] == '.' || t->name[k] == '/')
                fname[j++] = '_';
            else
                fname[j++] = t->name[k];
        }
        fname[j] = '\0';

        char fpath[1024];
        snprintf(fpath, sizeof(fpath), "%s/%s.bin", out_dir, fname);

        /* Skip if already cached */
        struct stat st;
        if (stat(fpath, &st) == 0) {
            free(f32);
            continue;
        }

        FILE *f = fopen(fpath, "wb");
        if (!f) { free(f32); continue; }
        fwrite(f32, sizeof(float), t->n_elements, f);
        fclose(f);

        /* Write to manifest: name dims filename */
        fprintf(manifest, "%s", t->name);
        for (int d = 0; d < t->n_dims; d++)
            fprintf(manifest, " %lu", (unsigned long)t->dims[d]);
        fprintf(manifest, " %s.bin\n", fname);

        free(f32);
        count++;

        if (count % 10 == 0)
            printf("  Cached %d tensors...\n", count);
    }

    fclose(manifest);
    st_close(ctx);

    printf("\nDone! Cached %d tensors to %s\n", count, out_dir);
    printf("Manifest: %s\n", manifest_path);
    return 0;
}
