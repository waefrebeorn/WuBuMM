/*
 * VAE decode wrapper — calls PyTorch subprocess for bit-exact Wan2GP output.
 * Avoids F32 accumulation gap from C tiled matmul vs PyTorch BLAS.
 */
#ifndef VAE_DECODE_H
#define VAE_DECODE_H

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Read raw f32 binary with 8-byte header (2 x int32: rows, cols) */
static float* vae_load_raw(const char* path, int* rows, int* cols) {
    FILE* f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "Cannot open %s\n", path); return NULL; }
    int32_t header[2];
    if (fread(header, sizeof(int32_t), 2, f) != 2) {
        fprintf(stderr, "Cannot read header from %s\n", path);
        fclose(f); return NULL;
    }
    *rows = header[0]; *cols = header[1];
    size_t count = (size_t)(*rows) * (*cols);
    float* data = (float*)malloc(count * sizeof(float));
    if (!data) { fclose(f); return NULL; }
    size_t nread = fread(data, sizeof(float), count, f);
    fclose(f);
    if (nread != count) {
        fprintf(stderr, "Read %zu of %zu floats from %s\n", nread, count, path);
        free(data); return NULL;
    }
    return data;
}

/* Write raw f32 binary with 8-byte header */
static int vae_save_raw(const char* path, const float* data, int rows, int cols) {
    FILE* f = fopen(path, "wb");
    if (!f) { fprintf(stderr, "Cannot create %s\n", path); return -1; }
    int32_t header[2] = {rows, cols};
    fwrite(header, sizeof(int32_t), 2, f);
    fwrite(data, sizeof(float), (size_t)rows * cols, f);
    fclose(f);
    return 0;
}

/*
 * VAE decode via PyTorch subprocess (bit-exact Wan2GP reference).
 * input_path: raw f32 [3136, 24] DiT output
 * output_path: raw f32 [3136, 3072] VAE decoded patches
 * safetensors_path: path to VAE weights
 * Returns 0 on success, -1 on failure.
 */
static int vae_decode_pytorch(const char* input_path, const char* output_path,
                               const char* safetensors_path) {
    const char* python_exe = "C:\\Users\\eman5\\AppData\\Local\\hermes\\hermes-agent\\venv\\Scripts\\python.exe";
    const char* py_script = "tools/vae_decode_pytorch.py";

    char cmd[4096];
    /* Clear PYTHONPATH to avoid Hermes venv shadowing */
    snprintf(cmd, sizeof(cmd),
             "set PYTHONPATH= && set HOME=C:\\Users\\eman5 && set USERPROFILE=C:\\Users\\eman5 && "
             "\"%s\" \"%s\" \"%s\" \"%s\" 2>&1",
             python_exe, py_script, input_path, output_path, safetensors_path);

    fprintf(stderr, "Running PyTorch VAE decode...\n");
    int ret = system(cmd);
    if (ret != 0) {
        fprintf(stderr, "VAE decode failed (exit %d)\n", ret);
        return -1;
    }
    return 0;
}

/*
 * Full pipeline: VAE decode -> unpatchify -> denormalize -> raw video.
 * Output: raw RGB uint8 [T, H, W, C] written to output_path.
 * Returns 0 on success.
 */
static int vae_to_video(const char* vae_output, const char* video_output,
                         int* out_frames, int* out_height, int* out_width) {
    int rows, cols;
    float* data = vae_load_raw(vae_output, &rows, &cols);
    if (!data) return -1;

    /* Unpatchify: [3136, 3072] -> [3, 28, 256, 448] */
    const int C = 3, pt = 4, ph = 16, pw = 16;
    const int T = 7, H = 16, W = 28;
    const int out_T = T * pt, out_H = H * ph, out_W = W * pw;

    /* Use numpy-like logic in C */
    /* patches[T,H,W,C,pt,ph,pw] -> video[C,T*pt,H*ph,W*pw] */
    float* video = (float*)calloc((size_t)C * out_T * out_H * out_W, sizeof(float));
    if (!video) { free(data); return -1; }

    /* Transpose: [T,H,W,C,pt,ph,pw] -> [C,T*pt,H*ph,W*pw] */
    for (int t = 0; t < T; t++)
        for (int h = 0; h < H; h++)
            for (int w = 0; w < W; w++) {
                int patch_idx = t * (H * W) + h * W + w;
                float* patch = data + patch_idx * (C * pt * ph * pw);
                for (int c = 0; c < C; c++)
                    for (int dt = 0; dt < pt; dt++)
                        for (int dh = 0; dh < ph; dh++)
                            for (int dw = 0; dw < pw; dw++) {
                                /* Source: patch[c, dt, dh, dw] at offset c*pt*ph*pw + dt*ph*pw + dh*pw + dw */
                                float val = patch[c * (pt * ph * pw) + dt * (ph * pw) + dh * pw + dw];
                                /* Dest: video[c, t*dt + dt, h*dh + dh, w*dw + dw] */
                                video[((c * out_T + t * pt + dt) * out_H + h * ph + dh) * out_W + w * pw + dw] = val;
                            }
            }

    /* ImageNet denormalize: x = x * std + mean */
    float mean[3] = {0.485f, 0.456f, 0.406f};
    float std[3] = {0.229f, 0.224f, 0.225f};
    uint8_t* frames = (uint8_t*)malloc((size_t)out_T * out_H * out_W * 3);
    if (!frames) { free(data); free(video); return -1; }

    for (int c = 0; c < C; c++)
        for (int i = 0; i < out_T * out_H * out_W; i++) {
            float val = video[(size_t)c * out_T * out_H * out_W + i] * std[c] + mean[c];
            val = val < 0 ? 0 : (val > 1 ? 1 : val);
            frames[i * 3 + c] = (uint8_t)(val * 255.0f);
        }

    /* Write as [T, H, W, C] */
    FILE* f = fopen(video_output, "wb");
    if (!f) { free(data); free(video); free(frames); return -1; }
    fwrite(frames, 1, (size_t)out_T * out_H * out_W * 3, f);
    fclose(f);

    *out_frames = out_T;
    *out_height = out_H;
    *out_width = out_W;

    free(data);
    free(video);
    free(frames);
    return 0;
}

#endif /* VAE_DECODE_H */
