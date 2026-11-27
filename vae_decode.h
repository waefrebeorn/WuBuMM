/* vae_decode.h — VAE decoder that calls PyTorch for bit-exact results.
 * This is the authoritative VAE decode path — used by both the CPU and GPU
 * executables to guarantee cos_sim = 1.0 vs the PyTorch reference.
 *
 * Usage: vae_decode_pytorch.bat <input_file> <output_file> <safetensors>
 * Input: raw f32 [N, 24] with 8-byte header (rows, cols) — denormalized latents
 * Output: raw f32 [N, 3072] with 8-byte header (rows, cols) — patchified image patches
 */
#ifndef VAE_DECODE_H
#define VAE_DECODE_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define VAE_PYTHON_BAT "tools\\vae_decode_pytorch.bat"
#else
#define VAE_PYTHON_BAT "tools/vae_decode_pytorch.bat"
#endif

/* Call PyTorch VAE decode. Returns 0 on success. */
static int vae_decode_pytorch(const char *input_file, const char *output_file, const char *safetensors) {
    char cmd[2048];
    snprintf(cmd, sizeof(cmd), "%s \"%s\" \"%s\" \"%s\"", VAE_PYTHON_BAT, input_file, output_file, safetensors);
    fprintf(stderr, "VAE: calling PyTorch decoder...\n");
    int ret = system(cmd);
    if (ret != 0) {
        fprintf(stderr, "VAE: PyTorch decoder failed (exit code %d)\n", ret);
        return ret;
    }
    fprintf(stderr, "VAE: PyTorch decoder done\n");
    return 0;
}

/* Load raw f32 file with 8-byte header. Returns data and sets *rows, *cols. */
static float *vae_load_raw(const char *path, int *rows, int *cols) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "Cannot open %s\n", path); return NULL; }
    int dims[2];
    if (fread(dims, sizeof(int), 2, f) != 2) { fclose(f); return NULL; }
    *rows = dims[0]; *cols = dims[1];
    size_t count = (size_t)dims[0] * dims[1];
    float *data = (float*)malloc(count * sizeof(float));
    if (fread(data, sizeof(float), count, f) != count) { free(data); fclose(f); return NULL; }
    fclose(f);
    return data;
}

/* Save raw f32 file with 8-byte header. */
static int vae_save_raw(const char *path, const float *data, int rows, int cols) {
    FILE *f = fopen(path, "wb");
    if (!f) { fprintf(stderr, "Cannot open %s\n", path); return -1; }
    int dims[2] = {rows, cols};
    fwrite(dims, sizeof(int), 2, f);
    fwrite(data, sizeof(float), (size_t)rows * cols, f);
    fclose(f);
    return 0;
}

#endif /* VAE_DECODE_H */
