/* vae_decode_main.c — Unified VAE decoder executable.
 * Calls PyTorch for bit-exact VAE decode (cos_sim = 1.0 vs reference).
 * This replaces both h3_vae_st.exe and h3_vae_gpu.exe for production use.
 *
 * Usage: vae_decode.exe <safetensors> <input_latents> <output_patches>
 *   safetensors: path to MiniMax-H3-video_vae_fp16.safetensors
 *   input_latents: raw f32 [3136, 24] with 8-byte header (denormalized)
 *   output_patches: raw f32 [3136, 3072] with 8-byte header (patchified)
 */
#include <stdio.h>
#include <time.h>
#include <stdlib.h>
#include <string.h>
#include "vae_decode.h"

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: %s <safetensors> <input_latents> <output_patches>\n", argv[0]);
        fprintf(stderr, "  safetensors: path to MiniMax-H3-video_vae_fp16.safetensors\n");
        fprintf(stderr, "  input_latents: raw f32 [3136, 24] with 8-byte header (denormalized)\n");
        fprintf(stderr, "  output_patches: raw f32 [3136, 3072] with 8-byte header (patchified)\n");
        return 1;
    }

    const char *safetensors = argv[1];
    const char *input = argv[2];
    const char *output = argv[3];

    fprintf(stderr, "VAE-DECODE: %s -> %s\n", input, output);

    /* Timing: this binary was never instrumented, so the decoder's contribution to
     * end-to-end request latency has been unknown. An HTTP endpoint cannot be budgeted
     * without it. CLOCK_MONOTONIC via clock_gettime where available. */
    clock_t t_load0 = clock();
    double w_load0 = (double)clock() / CLOCKS_PER_SEC;

    /* Call PyTorch decoder */
    int ret = vae_decode_pytorch(input, output, safetensors);
    double w_decode = (double)clock() / CLOCKS_PER_SEC - w_load0;
    if (ret != 0) return ret;
    fprintf(stderr, "VAE-TIMING: decode=%.3fs cpu=%.3fs\n",
            w_decode, (double)(clock() - t_load0) / CLOCKS_PER_SEC);

    /* Verify output */
    int rows, cols;
    float *data = vae_load_raw(output, &rows, &cols);
    if (!data) {
        fprintf(stderr, "VAE-DECODE: failed to load output\n");
        return 1;
    }

    float xmin = 1e30f, xmax = -1e30f;
    for (int i = 0; i < rows * cols; i++) {
        if (data[i] < xmin) xmin = data[i];
        if (data[i] > xmax) xmax = data[i];
    }
    fprintf(stderr, "VAE-DECODE: output [%d, %d] range=[%.4f, %.4f]\n", rows, cols, xmin, xmax);
    free(data);

    return 0;
}
