/* test_safetensors.c — test the safetensors loader */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "wubumm_safetensors.h"

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <file.safetensors>\n", argv[0]);
        return 1;
    }
    
    wubumm_st_t *st = wubumm_st_open(argv[1]);
    if (!st) {
        fprintf(stderr, "FAILED to open %s\n", argv[1]);
        return 1;
    }
    
    fprintf(stderr, "OK: loaded %d tensors\n", st->num_tensors);
    
    /* List first 10 tensors */
    int count = st->num_tensors < 10 ? st->num_tensors : 10;
    for (int i = 0; i < count; i++) {
        st_tensor_info_t *ti = &st->tensors[i];
        fprintf(stderr, "  %s: dtype=%d shape=[", ti->name, ti->dtype);
        for (int d = 0; d < ti->ndim; d++) {
            if (d > 0) fprintf(stderr, ",");
            fprintf(stderr, "%lld", (long long)ti->shape[d]);
        }
        fprintf(stderr, "] size=%lld\n", (long long)ti->size);
    }
    
    /* Try to load a known tensor */
    const st_tensor_info_t *ti = wubumm_st_find(st, "condition_proj.weight");
    if (ti) {
        fprintf(stderr, "\\nFound condition_proj.weight: dtype=%d shape=[", ti->dtype);
        for (int d = 0; d < ti->ndim; d++) {
            if (d > 0) fprintf(stderr, ",");
            fprintf(stderr, "%lld", (long long)ti->shape[d]);
        }
        fprintf(stderr, "]\n");
        
        int64_t elems = 1;
        for (int d = 0; d < ti->ndim; d++) elems *= ti->shape[d];
        
        float *data = wubumm_st_get_f32(st, "condition_proj.weight", &elems);
        if (data) {
            double sum = 0, sum2 = 0;
            for (int64_t i = 0; i < elems; i++) { sum += data[i]; sum2 += data[i]*data[i]; }
            fprintf(stderr, "  Loaded %lld floats: mean=%.6f std=%.6f\n", 
                    (long long)elems, sum/elems, sqrt(sum2/elems - (sum/elems)*(sum/elems)));
            free(data);
        } else {
            fprintf(stderr, "  FAILED to load as f32\n");
        }
    }
    
    /* Try INT8 tensor */
    ti = wubumm_st_find(st, "blocks.0.attn.qkv_proj.weight");
    if (ti) {
        fprintf(stderr, "\\nFound blocks.0.attn.qkv_proj.weight: dtype=%d\n", ti->dtype);
        int64_t elems = 1;
        for (int d = 0; d < ti->ndim; d++) elems *= ti->shape[d];
        float *data = wubumm_st_get_f32(st, "blocks.0.attn.qkv_proj.weight", &elems);
        if (data) {
            double sum = 0;
            float vmin = 1e30, vmax = -1e30;
            for (int64_t i = 0; i < elems; i++) {
                sum += data[i];
                if (data[i] < vmin) vmin = data[i];
                if (data[i] > vmax) vmax = data[i];
            }
            fprintf(stderr, "  Loaded %lld floats: mean=%.6f range=[%.2f, %.2f]\n",
                    (long long)elems, sum/elems, vmin, vmax);
            free(data);
        }
    }
    
    /* Try token_refiner */
    ti = wubumm_st_find(st, "token_refiner.blocks.0.attn.qkv_proj.weight");
    if (ti) {
        fprintf(stderr, "\\nFound token_refiner.blocks.0.attn.qkv_proj.weight: dtype=%d shape=[", ti->dtype);
        for (int d = 0; d < ti->ndim; d++) {
            if (d > 0) fprintf(stderr, ",");
            fprintf(stderr, "%lld", (long long)ti->shape[d]);
        }
        fprintf(stderr, "]\n");
    } else {
        fprintf(stderr, "\\nWARNING: token_refiner not found!\n");
    }
    
    wubumm_st_close(st);
    fprintf(stderr, "\\nPASS\\n");
    return 0;
}
