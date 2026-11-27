/* h3_weight_loader.c — Load converted H3 weights from binary files into wubumm_h3model_t.
 * Build: gcc -O2 -I src h3_weight_loader.c src/wubumm_h3model.c src/wubumm_h3block.c src/wubumm_matmul.c src/wubumm_rmsnorm.c src/wubumm_folded.c src/wubumm_nf4.c -o h3_weight_loader.exe -lm
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "wubumm_h3model.h"

static float* load_bin(const char *path, size_t expected_count) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "FAIL: open %s\n", path); return NULL; }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    size_t count = sz / sizeof(float);
    if (count != expected_count) {
        fprintf(stderr, "WARN: %s expected %zu floats, got %zu\n", path, expected_count, count);
    }
    float *buf = (float*)malloc(sz);
    if (!buf) { fclose(f); return NULL; }
    if (fread(buf, 1, sz, f) != (size_t)sz) {
        fprintf(stderr, "FAIL: read %s\n", path); free(buf); fclose(f); return NULL;
    }
    fclose(f);
    return buf;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <weights_dir>\n", argv[0]);
        return 1;
    }
    const char *dir = argv[1];
    char path[1024];
    
    const int H = 5376, HEADS = 56, HD = 128, FD = 14336, TE = 2688;
    const int IH = HEADS * HD;
    const int MOD = 3;
    const int LAYERS = 50;
    
    printf("Loading H3 weights from %s...\n", dir);
    
    /* Load projection weights */
    snprintf(path, sizeof path, "%s/proj_in_w.bin", dir);
    float *proj_in_w = load_bin(path, (size_t)H * 24 * 1 * 2 * 2);  /* video_patch_dim = 24*1*2*2 = 96 */
    snprintf(path, sizeof path, "%s/proj_in_b.bin", dir);
    float *proj_in_b = load_bin(path, H);
    
    /* Load 50 blocks */
    wubumm_h3block_t **blocks = (wubumm_h3block_t**)calloc(LAYERS, sizeof(*blocks));
    int loaded = 0;
    
    for (int bl = 0; bl < LAYERS; bl++) {
        snprintf(path, sizeof path, "%s/block_%d_to_q.bin", dir, bl);
        float *to_q = load_bin(path, (size_t)IH * H);
        snprintf(path, sizeof path, "%s/block_%d_to_k.bin", dir, bl);
        float *to_k = load_bin(path, (size_t)IH * H);
        snprintf(path, sizeof path, "%s/block_%d_to_v.bin", dir, bl);
        float *to_v = load_bin(path, (size_t)IH * H);
        snprintf(path, sizeof path, "%s/block_%d_to_out.bin", dir, bl);
        float *to_out = load_bin(path, (size_t)H * IH);
        snprintf(path, sizeof path, "%s/block_%d_nq_w.bin", dir, bl);
        float *nq_w = load_bin(path, HD);
        snprintf(path, sizeof path, "%s/block_%d_nk_w.bin", dir, bl);
        float *nk_w = load_bin(path, HD);
        snprintf(path, sizeof path, "%s/block_%d_ff1.bin", dir, bl);
        float *ff1 = load_bin(path, (size_t)FD * H);
        snprintf(path, sizeof path, "%s/block_%d_ff2.bin", dir, bl);
        float *ff2 = load_bin(path, (size_t)H * FD);
        snprintf(path, sizeof path, "%s/block_%d_ffg.bin", dir, bl);
        float *ffg = load_bin(path, (size_t)FD * H);
        snprintf(path, sizeof path, "%s/block_%d_adaln_w.bin", dir, bl);
        float *ada_w = load_bin(path, (size_t)6 * MOD * H * TE);
        snprintf(path, sizeof path, "%s/block_%d_adaln_b.bin", dir, bl);
        float *ada_b = load_bin(path, (size_t)6 * MOD * H);
        snprintf(path, sizeof path, "%s/block_%d_norm1_w.bin", dir, bl);
        float *n1w = load_bin(path, H);
        snprintf(path, sizeof path, "%s/block_%d_norm2_w.bin", dir, bl);
        float *n2w = load_bin(path, H);
        
        if (!to_q || !to_k || !to_v || !to_out) {
            fprintf(stderr, "Block %d: missing weights, stopping\n", bl);
            break;
        }
        
        blocks[bl] = wubumm_h3block_init(H, HEADS, HD, FD, TE,
            to_q, to_k, to_v, to_out, nq_w, nk_w, ff1, ff2, ffg, ada_w, ada_b, n1w, n2w);
        if (!blocks[bl]) {
            fprintf(stderr, "Block %d: init failed\n", bl);
            break;
        }
        loaded++;
        if (bl % 10 == 0) printf("  Block %d loaded\n", bl);
    }
    
    printf("Loaded %d/%d blocks\n", loaded, LAYERS);
    
    if (loaded == LAYERS) {
        printf("SUCCESS: All H3 blocks loaded into C11 engine\n");
    }
    
    /* Cleanup */
    for (int i = 0; i < loaded; i++) wubumm_h3block_close(blocks[i]);
    free(blocks);
    return (loaded == LAYERS) ? 0 : 1;
}
