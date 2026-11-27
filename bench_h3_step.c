/* Benchmark: time for one full H3 forward (50 blocks) on CPU */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "wubumm_h3block.h"

#define H 5376
#define HEADS 56
#define HD 128
#define FD 14336
#define TE 8
#define IH (HEADS * HD)
#define MOD 3
#define LAYERS 50
#define SEQ 4

/* mmap-based load */
#ifdef _WIN32
#include <windows.h>
static float* load_bin(const char *dir, const char *name, size_t expected) {
    char path[1024]; snprintf(path, sizeof path, "%s/%s.bin", dir, name);
    size_t nb = (size_t)expected * sizeof(float);
    HANDLE h = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (h == INVALID_HANDLE_VALUE) return NULL;
    HANDLE hmap = CreateFileMapping(h, NULL, PAGE_READONLY, 0, 0, NULL); CloseHandle(h);
    if (!hmap) return NULL;
    float *ptr = (float*)MapViewOfFile(hmap, FILE_MAP_READ, 0, 0, nb);
    CloseHandle(hmap);
    return ptr;
}
static void free_bin(float *p) { if (p) UnmapViewOfFile(p); }
#else
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>
static float* load_bin(const char *dir, const char *name, size_t expected) {
    char path[1024]; snprintf(path, sizeof path, "%s/%s.bin", dir, name);
    size_t nb = (size_t)expected * sizeof(float);
    int fd = open(path, O_RDONLY); if (fd < 0) return NULL;
    float *ptr = (float*)mmap(NULL, nb, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd); return ptr;
}
static void free_bin(float *p) { (void)p; /* munmap on demand */ }
#endif

int main(int argc, char **argv) {
    const char *dir = argc > 1 ? argv[1] : "build/h3_test_block";
    float *inp_x = load_bin(dir, "inp_x", (size_t)SEQ * H);
    float *temb = load_bin(dir, "w_temb", TE);
    float *rot_cos = load_bin(dir, "inp_rot_cos", (size_t)SEQ * 96);
    float *rot_sin = load_bin(dir, "inp_rot_sin", (size_t)SEQ * 96);
    int *adaln_idx = (int*)calloc(SEQ, sizeof(int));
    
    float *x = (float*)malloc((size_t)SEQ * H * sizeof(float));
    memcpy(x, inp_x, (size_t)SEQ * H * sizeof(float));
    size_t scratch_sz = (size_t)SEQ * IH * 4 + (size_t)HEADS * SEQ * SEQ;
    float *scratch = (float*)malloc(scratch_sz * sizeof(float));
    
    /* Warmup: run 3 blocks */
    for (int warmup = 0; warmup < 3; warmup++) {
        for (int bl = 0; bl < 3; bl++) {
            char names[13][64]; size_t exp[13] = {(size_t)IH*H,(size_t)IH*H,(size_t)IH*H,(size_t)H*IH,HD,HD,(size_t)FD*H,(size_t)H*FD,(size_t)FD*H,(size_t)6*MOD*H*TE,(size_t)6*MOD*H,H,H};
            float *w[13];
            for (int i = 0; i < 13; i++) { snprintf(names[i], 64, "block_%d_%s", bl, (const char*[]){"to_q","to_k","to_v","to_out","nq_w","nk_w","ff1","ff2","ffg","adaln_w","adaln_b","norm1_w","norm2_w"}[i]); w[i] = load_bin(dir, names[i], exp[i]); }
            wubumm_h3block_t *blk = wubumm_h3block_init(H, HEADS, HD, FD, TE, w[0],w[1],w[2],w[3],w[4],w[5],w[6],w[7],w[8],w[9],w[10],w[11],w[12]);
            wubumm_h3block_forward(blk, x, temb, adaln_idx, rot_cos, rot_sin, SEQ, 96, scratch);
            wubumm_h3block_close(blk);
            for (int i = 0; i < 13; i++) free_bin(w[i]);
        }
    }
    
    /* Benchmark: time for one full 50-block forward */
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    
    for (int bl = 0; bl < LAYERS; bl++) {
        char names[13][64]; size_t exp[13] = {(size_t)IH*H,(size_t)IH*H,(size_t)IH*H,(size_t)H*IH,HD,HD,(size_t)FD*H,(size_t)H*FD,(size_t)FD*H,(size_t)6*MOD*H*TE,(size_t)6*MOD*H,H,H};
        float *w[13];
        for (int i = 0; i < 13; i++) { snprintf(names[i], 64, "block_%d_%s", bl, (const char*[]){"to_q","to_k","to_v","to_out","nq_w","nk_w","ff1","ff2","ffg","adaln_w","adaln_b","norm1_w","norm2_w"}[i]); w[i] = load_bin(dir, names[i], exp[i]); }
        wubumm_h3block_t *blk = wubumm_h3block_init(H, HEADS, HD, FD, TE, w[0],w[1],w[2],w[3],w[4],w[5],w[6],w[7],w[8],w[9],w[10],w[11],w[12]);
        wubumm_h3block_forward(blk, x, temb, adaln_idx, rot_cos, rot_sin, SEQ, 96, scratch);
        wubumm_h3block_close(blk);
        for (int i = 0; i < 13; i++) free_bin(w[i]);
    }
    
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double secs = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) / 1e9;
    printf("50 blocks (SEQ=%d): %.3f s (%.1f ms/block)\n", SEQ, secs, secs/LAYERS*1000);
    free(x); free(scratch); free(adaln_idx);
    return 0;
}
