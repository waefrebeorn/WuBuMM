/* tools/check_split_basis.c — which basis are the split INT8 block weights in?
 *
 * Dequantizes block_0_{q,ff1} (int8 * per-row scale) from a split weights dir and compares
 * against the fp16 checkpoint tensor rows, both plain and after wubumm_convrot_rotate_rows
 * (the undo the Vulkan loader applies at load). cos >= 0.999 names the basis:
 *   plain cos high  -> weights already in the plain basis; a loader WITHOUT undo is correct.
 *   unrot cos high  -> weights are convrot-rotated; a loader without undo computes W@H @ x,
 *                      a different operator that still renders plausible noise.
 * C11 only. Build: cc -O2 -mavx2 -Isrc tools/check_split_basis.c src/wubumm_safetensors.c \
 *            src/wubumm_convrot.c -lm -o build/check_split_basis.exe
 * Usage: check_split_basis [weights_dir] [fp16_ckpt]
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "wubumm_safetensors.h"
#include "wubumm_convrot.h"

static void *load_bin(const char *path, size_t bytes) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "FAIL open %s\n", path); return NULL; }
    void *b = malloc(bytes);
    if (!b || fread(b, 1, bytes, f) != bytes) { fprintf(stderr, "FAIL read %s\n", path); free(b); fclose(f); return NULL; }
    fclose(f);
    return b;
}

static void cos3(const float *a, const float *b, size_t n, const char *what) {
    double dot = 0, sa = 0, sb = 0;
    for (size_t i = 0; i < n; i++) { dot += (double)a[i] * b[i]; sa += (double)a[i] * a[i]; sb += (double)b[i] * b[i]; }
    printf("  %-34s cos=%.9f rel=%.3e\n", what, dot / sqrt(sa * sb), sqrt((sa + sb - 2 * dot) / sa));
}

int main(int argc, char **argv) {
    const char *dir  = argc > 1 ? argv[1] : "D:/models/h3_q8_engine";
    const char *ckpt = argc > 2 ? argv[2] : "D:/models/h3/minimax_h3_pi4step_f16.safetensors";
    wubumm_st_t *st = wubumm_st_open(ckpt);
    if (!st) { fprintf(stderr, "FAIL open ckpt %s\n", ckpt); return 1; }

    struct { const char *label; const char *filebase; const char *tensor; int row0; int rows; } mats[] = {
        { "q",   "block_0_q",   "blocks.0.attn.qkv_proj.weight",              0,     7168  },
        { "cp",  "condition_proj", "condition_proj.weight",                   0,     5376  },
        { "refb0q", "refiner_b0_q", "token_refiner.blocks.0.attn.qkv_proj.weight", 0, 7168  },
    };
    int rc = 0;
    for (int m = 0; m < 3; m++) {
        const st_tensor_info_t *ti = wubumm_st_find(st, mats[m].tensor);
        if (!ti || ti->ndim < 2) { fprintf(stderr, "FAIL tensor %s\n", mats[m].tensor); return 1; }
        int cols = (int)ti->shape[1];
        int total_rows = (int)ti->shape[0];
        int rows = mats[m].rows;
        size_t n = (size_t)rows * cols;
        char path[1024];
        snprintf(path, sizeof path, "%s/%s.i8", dir, mats[m].filebase);
        int8_t *qi = (int8_t*)load_bin(path, n);
        snprintf(path, sizeof path, "%s/%s.scale", dir, mats[m].filebase);
        float *sc = (float*)load_bin(path, (size_t)rows * sizeof(float));
        if (!qi || !sc) return 1;
        float *dq = malloc(n * sizeof(float));
        for (int r = 0; r < rows; r++)
            for (int c = 0; c < cols; c++)
                dq[(size_t)r * cols + c] = (float)qi[(size_t)r * cols + c] * sc[r];
        float *full = malloc((size_t)total_rows * cols * sizeof(float));
        int64_t gc = 0;
        float *got = wubumm_st_get_f32(st, mats[m].tensor, &gc);
        if (!got || gc < (int64_t)total_rows * cols) {
            fprintf(stderr, "FAIL read tensor %s (gc=%lld)\n", mats[m].tensor, (long long)gc);
            return 1;
        }
        memcpy(full, got, (size_t)total_rows * cols * sizeof(float));
        free(got);
        const float *truth = full + (size_t)mats[m].row0 * cols;
        printf("%s [%dx%d] vs %s rows[%d..%d]:\n", mats[m].label, rows, cols, mats[m].tensor,
               mats[m].row0, mats[m].row0 + rows);
        cos3(dq, truth, n, "dequant plain");
        float *un = malloc(n * sizeof(float));
        memcpy(un, dq, n * sizeof(float));
        wubumm_convrot_rotate_rows(un, rows, cols);
        cos3(un, truth, n, "dequant + convrot undo");
        free(un); free(full); free(dq); free(qi); free(sc);
    }
    wubumm_st_close(st);
    printf("done rc=%d\n", rc);
    return rc;
}
