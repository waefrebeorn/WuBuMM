/* check_convrot_dequant.c — dump a ConvRot INT8 linear's dequantized weight.
 *
 * Purpose: one-to-one check of the C11 dequant path (raw INT8 * per-row scale,
 * then Hadamard-256 un-rotate) against comfy_kitchen's authoritative
 * dequantizer for the SAME tensor.
 *
 * Build (gcc):
 *   gcc -O2 -std=c11 -fopenmp -I src -o build/check_convrot_dequant.exe \
 *       tools/check_convrot_dequant.c src/wubumm_safetensors.c src/wubumm_convrot.c -lm
 * Usage:
 *   check_convrot_dequant.exe <safetensors> <tensor_prefix> <out.f32>
 *   (reads "<prefix>.weight" INT8 and "<prefix>.weight_scale" F32 [rows])
 * Output: 8-byte header (rows, cols) + f32 row-major W = (q*scale) @ H
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "wubumm_convrot.h"
#include "wubumm_safetensors.h"

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s <safetensors> <tensor_prefix> <out.f32>\n", argv[0]);
        return 1;
    }
    wubumm_st_t *st = wubumm_st_open(argv[1]);
    if (!st) { fprintf(stderr, "cannot open %s\n", argv[1]); return 1; }

    char wname[512], sname[512];
    snprintf(wname, sizeof(wname), "%s.weight", argv[2]);
    snprintf(sname, sizeof(sname), "%s.weight_scale", argv[2]);

    const st_tensor_info_t *ti = wubumm_st_find(st, wname);
    const st_tensor_info_t *si = wubumm_st_find(st, sname);
    if (!ti) { fprintf(stderr, "missing %s\n", wname); return 2; }
    if (!si) { fprintf(stderr, "missing %s\n", sname); return 2; }
    if (ti->dtype != ST_DTYPE_I8) { fprintf(stderr, "%s not INT8 (dtype %d)\n", wname, ti->dtype); return 2; }

    int64_t rows = ti->shape[0], cols = ti->shape[1];
    int64_t count = rows * cols;
    if (count != ti->size) { fprintf(stderr, "size mismatch %lld vs %lld\n", (long long)count, (long long)ti->size); return 2; }

    const int8_t *raw = (const int8_t *)(st->data + st->data_offset + ti->offset);
    float *scale = malloc((size_t)rows * sizeof(float));
    if (wubumm_st_get_f32_direct(st, sname, scale, rows) != 0) { fprintf(stderr, "scale read failed\n"); return 2; }

    float *w = malloc((size_t)count * sizeof(float));
    for (int64_t r = 0; r < rows; r++)
        for (int64_t c = 0; c < cols; c++)
            w[r * cols + c] = (float)raw[r * cols + c] * scale[r];
    wubumm_convrot_rotate_rows(w, rows, cols);

    FILE *o = fopen(argv[3], "wb");
    if (!o) { fprintf(stderr, "cannot write %s\n", argv[3]); return 3; }
    int dims[2] = { (int)rows, (int)cols };
    fwrite(dims, sizeof(int), 2, o);
    fwrite(w, sizeof(float), (size_t)count, o);
    fclose(o);
    fprintf(stderr, "wrote %s [%lld, %lld] (convrot un-rotated)\n", argv[3], (long long)rows, (long long)cols);

    free(scale); free(w);
    wubumm_st_close(st);
    return 0;
}
