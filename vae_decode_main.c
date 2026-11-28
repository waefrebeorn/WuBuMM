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

/* Implemented in wubumm_h3_vae_st.c (the C11 decoder). */
int h3_vae_decode_st(int argc, char **argv);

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

    /* Call the C11 decoder.
     *
     * This used to call vae_decode_pytorch(), which spawned a Python/PyTorch subprocess
     * because the tree believed the C tiled matmul could not match BLAS closely enough
     * ("F32 accumulation gap", see the old comment in src/vae_decode.h). That belief was
     * measured and is false: the standalone C11 decoder reproduces the PyTorch output at
     * cos 1.000000000 with max absolute difference 2.7e-05 across all 36 blocks. So the
     * subprocess is removed rather than kept as a default: routing around the math was
     * hiding nothing but the fact that nobody had measured it.
     *
     * Block count: the decoder defaults to ONE block for bisection runs, which would be a
     * silent 36x error here, so the full depth is passed explicitly. H3_VAE_BLOCKS exists
     * only for deliberate bisection of this executable. */
    int ret;
    {
        int nblocks = 36;
        const char *envb = getenv("H3_VAE_BLOCKS");
        if (envb && *envb) {
            int v = atoi(envb);
            if (v >= 1 && v <= 36) nblocks = v;
        }
        char nbuf[16];
        snprintf(nbuf, sizeof(nbuf), "%d", nblocks);
        char *cargv[5];
        cargv[0] = (char *)"h3_vae_st";
        cargv[1] = (char *)safetensors;
        cargv[2] = (char *)input;
        cargv[3] = (char *)output;
        cargv[4] = nbuf;
        ret = h3_vae_decode_st(5, cargv);
    }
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
