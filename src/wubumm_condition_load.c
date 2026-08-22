/*
 * wubumm_condition_load.c — Load condition encoder weights from raw binary.
 */
#include "wubumm_condition.h"
#include <stdio.h>
#include <stdlib.h>

float *load_bin(const char *dir, const char *name, size_t n) {
    char path[1024];
    snprintf(path, sizeof(path), "%s/%s", dir, name);
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "FAIL: open %s\n", path); return NULL; }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if ((size_t)sz != n * sizeof(float)) {
        fprintf(stderr, "FAIL: %s size %ld != %zu\n", path, sz, n * sizeof(float));
        fclose(f); return NULL;
    }
    float *buf = (float *)malloc(sz);
    if (!buf) { fclose(f); return NULL; }
    fread(buf, 1, sz, f);
    fclose(f);
    return buf;
}

wubumm_condition_t *wubumm_condition_load(const char *weight_dir) {
    float *proj_w = load_bin(weight_dir, "proj_weight.bin", 2048 * 4096 * 3);
    float *proj_b = load_bin(weight_dir, "proj_bias.bin", 2048);
    float *scale_arr = load_bin(weight_dir, "layer_scale.bin", 1);
    
    if (!proj_w || !proj_b || !scale_arr) {
        fprintf(stderr, "FAIL: condition encoder weights\n");
        return NULL;
    }
    
    float scale = scale_arr[0];
    free(scale_arr);
    
    return wubumm_condition_create(proj_w, proj_b, scale);
}
