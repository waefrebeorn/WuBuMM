/* quantize_dit_weights.c — Quantize FP16 DiT weights to INT8 for GPU shaders.
 *
 * Reads FP16 weights from safetensors, quantizes to INT8 with per-row scaling,
 * and saves as a binary file that can be loaded by the DiT pipeline.
 *
 * Usage: quantize_dit_weights.exe <safetensors> <output_dir>
 *
 * Output format per weight:
 *   - scale[N] float32 (per-row dequant scale)
 *   - packed_weights[(N*K+3)/4] uint32 (4 INT8 values packed per uint32)
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

/* Forward decls from wubumm_safetensors.h */
typedef struct wubumm_st_t wubumm_st_t;
wubumm_st_t *wubumm_st_open(const char *path);
void wubumm_st_close(wubumm_st_t *st);
int wubumm_st_get_f16_as_f32(wubumm_st_t *st, const char *key, float *dst, int count);

#define H 5376
#define IH 7168
#define FD 14336
#define VIDEO_CH 96
#define LAYERS 50

/* Quantize a single weight matrix [N, K] from FP32 to INT8 */
/* Returns packed data and per-row scales */
int quantize_weight_matrix(
    const float *fp32_weights, int N, int K,
    float **scale_out, uint32_t **packed_out, int *packed_count)
{
    /* Compute per-row scale: scale[i] = max(abs(row_i)) / 127.0 */
    float *scales = (float*)malloc(N * sizeof(float));
    for (int i = 0; i < N; i++) {
        float max_abs = 0.0f;
        for (int k = 0; k < K; k++) {
            float v = fabsf(fp32_weights[i * K + k]);
            if (v > max_abs) max_abs = v;
        }
        scales[i] = max_abs / 127.0f;
        if (scales[i] == 0.0f) scales[i] = 1.0f;  /* avoid div by zero */
    }

    /* Pack INT8 values: 4 per uint32 */
    int words_per_row = (K + 3) / 4;
    int total_words = N * words_per_row;
    uint32_t *packed = (uint32_t*)calloc(total_words, sizeof(uint32_t));

    for (int i = 0; i < N; i++) {
        for (int k = 0; k < K; k++) {
            /* Quantize: val_int8 = round(fp32 / scale) clamped to [-127, 127] */
            float q = fp32_weights[i * K + k] / scales[i];
            int iq = (int)roundf(q);
            if (iq > 127) iq = 127;
            if (iq < -127) iq = -127;

            /* Pack into uint32 */
            int word_idx = i * words_per_row + k / 4;
            int byte_idx = k % 4;
            uint32_t uval = (uint32_t)(iq & 0xFF);
            packed[word_idx] |= (uval << (byte_idx * 8));
        }
    }

    *scale_out = scales;
    *packed_out = packed;
    *packed_count = total_words;
    return 0;
}

/* Save quantized weight to file */
int save_quantized_weight(const char *path, const float *scales, int N,
                          const uint32_t *packed, int packed_count)
{
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    /* Header: N, packed_count */
    int header[2] = {N, packed_count};
    fwrite(header, sizeof(int), 2, f);
    fwrite(scales, sizeof(float), N, f);
    fwrite(packed, sizeof(uint32_t), packed_count, f);
    fclose(f);
    return 0;
}

int main(int argc, char **argv)
{
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <safetensors> <output_dir>\n", argv[0]);
        return 1;
    }

    const char *st_path = argv[1];
    const char *out_dir = argv[2];

    wubumm_st_t *st = wubumm_st_open(st_path);
    if (!st) { fprintf(stderr, "Cannot open %s\n", st_path); return 1; }

    /* Create output dir */
    char cmd[1024];
    snprintf(cmd, sizeof(cmd), "mkdir -p \"%s\"", out_dir);
    system(cmd);

    /* Weight keys to quantize */
    const char *block_keys[] = {
        "transformer_blocks.%d.attn.to_qkv.weight",
        "transformer_blocks.%d.ff.w1.weight",
        "transformer_blocks.%d.ff.w2.weight",
        "transformer_blocks.%d.attn.to_out.weight",
    };
    const int block_dims[][2] = {
        {3*IH, H},   /* QKV: [3*IH, H] -> Q, K, V each [IH, H] */
        {FD, H},     /* FFN w1: [FD, H] */
        {H, FD},     /* FFN w2: [H, FD] */
        {H, IH},     /* Out: [H, IH] */
    };
    const char *block_names[] = {"qkv", "ff_w1", "ff_w2", "out"};
    const int num_weights = 4;

    float *buf = NULL;
    int buf_size = 0;

    for (int bl = 0; bl < LAYERS; bl++) {
        fprintf(stderr, "Block %d/%d...\n", bl+1, LAYERS);
        for (int w = 0; w < num_weights; w++) {
            char key[256];
            snprintf(key, 256, block_keys[w], bl);

            int N = block_dims[w][0];
            int K = block_dims[w][1];
            int count = N * K;

            if (count > buf_size) {
                free(buf);
                buf_size = count;
                buf = (float*)malloc(buf_size * sizeof(float));
            }

            if (wubumm_st_get_f16_as_f32(st, key, buf, count) != 0) {
                fprintf(stderr, "  SKIP %s (not found)\n", key);
                continue;
            }

            /* For QKV, we need to split into Q, K, V and quantize separately */
            if (w == 0) {
                /* QKV: [3*IH, H] -> 3 x [IH, H] */
                const char *qkv_names[] = {"q", "k", "v"};
                for (int qk = 0; qk < 3; qk++) {
                    float *sub = buf + qk * IH * H;
                    float *scales;
                    uint32_t *packed;
                    int packed_count;
                    quantize_weight_matrix(sub, IH, H, &scales, &packed, &packed_count);

                    char path[1024];
                    snprintf(path, 1024, "%s/block_%02d_%s_%s.q8", out_dir, bl, block_names[w], qkv_names[qk]);
                    save_quantized_weight(path, scales, IH, packed, packed_count);
                    free(scales);
                    free(packed);
                }
            } else {
                float *scales;
                uint32_t *packed;
                int packed_count;
                quantize_weight_matrix(buf, N, K, &scales, &packed, &packed_count);

                char path[1024];
                snprintf(path, 1024, "%s/block_%02d_%s.q8", out_dir, bl, block_names[w]);
                save_quantized_weight(path, scales, N, packed, packed_count);
                free(scales);
                free(packed);
            }
        }
    }

    /* Final layer */
    {
        int count = VIDEO_CH * H;
        if (count > buf_size) {
            free(buf);
            buf_size = count;
            buf = (float*)malloc(buf_size * sizeof(float));
        }
        if (wubumm_st_get_f16_as_f32(st, "final_layer.video_out.weight", buf, count) == 0) {
            float *scales;
            uint32_t *packed;
            int packed_count;
            quantize_weight_matrix(buf, VIDEO_CH, H, &scales, &packed, &packed_count);
            char path[1024];
            snprintf(path, 1024, "%s/final_layer.q8", out_dir);
            save_quantized_weight(path, scales, VIDEO_CH, packed, packed_count);
            free(scales);
            free(packed);
        }
    }

    free(buf);
    wubumm_st_close(st);
    fprintf(stderr, "Done! Quantized weights saved to %s\n", out_dir);
    return 0;
}
