/* h3_streaming_test.c — Stream H3 blocks one at a time through C11 engine.
 * Uses VirtualAlloc on Windows to bypass heap fragmentation.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <windows.h>
#endif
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

static float* load_bin(const char *dir, const char *name, size_t expected) {
    char path[1024];
    snprintf(path, sizeof path, "%s/%s.bin", dir, name);
    size_t nb = (size_t)expected * sizeof(float);
#ifdef _WIN32
    /* Memory-map the file — no heap/VirtualAlloc needed */
    HANDLE h = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (h == INVALID_HANDLE_VALUE) { fprintf(stderr, "FAIL open: %s\n", path); return NULL; }
    LARGE_INTEGER sz;
    GetFileSizeEx(h, &sz);
    if ((size_t)sz.QuadPart < nb) { fprintf(stderr, "FAIL size: %s (%lld < %zu)\n", path, sz.QuadPart, nb); CloseHandle(h); return NULL; }
    HANDLE hmap = CreateFileMapping(h, NULL, PAGE_READONLY, 0, 0, NULL);
    CloseHandle(h);
    if (!hmap) { fprintf(stderr, "FAIL map: %s\n", path); return NULL; }
    float *ptr = (float*)MapViewOfFile(hmap, FILE_MAP_READ, 0, 0, nb);
    CloseHandle(hmap);
    if (!ptr) { fprintf(stderr, "FAIL view: %s\n", path); return NULL; }
    return ptr;
#else
    int fd = open(path, O_RDONLY);
    if (fd < 0) return NULL;
    float *ptr = (float*)mmap(NULL, nb, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (ptr == MAP_FAILED) return NULL;
    return ptr;
#endif
}

static void free_bin(float *p, size_t expected) {
    if (!p) return;
#ifdef _WIN32
    UnmapViewOfFile(p);
#else
    munmap(p, (size_t)expected * sizeof(float));
#endif
}

int main(int argc, char **argv) {
    const char *dir = argc > 1 ? argv[1] : "build/h3_test_block";

    float *inp_x = load_bin(dir, "inp_x", (size_t)SEQ * H);
    float *temb = load_bin(dir, "w_temb", TE);
    float *rot_cos = load_bin(dir, "inp_rot_cos", (size_t)SEQ * 96);
    float *rot_sin = load_bin(dir, "inp_rot_sin", (size_t)SEQ * 96);
    int *adaln_idx = (int*)calloc(SEQ, sizeof(int));

    if (!inp_x || !temb || !rot_cos || !rot_sin) {
        fprintf(stderr, "Missing test inputs\n");
        return 1;
    }

    float *x = (float*)malloc((size_t)SEQ * H * sizeof(float));
    memcpy(x, inp_x, (size_t)SEQ * H * sizeof(float));
    size_t scratch_sz = (size_t)SEQ * IH * 4 + (size_t)HEADS * SEQ * SEQ;
    float *scratch = (float*)malloc(scratch_sz * sizeof(float));

    printf("Streaming %d H3 blocks (SEQ=%d)...\n", LAYERS, SEQ);

    for (int bl = 0; bl < LAYERS; bl++) {
        char names[13][64];
        size_t expecteds[13] = {
            (size_t)IH*H, (size_t)IH*H, (size_t)IH*H,
            (size_t)H*IH,
            HD, HD,
            (size_t)FD*H, (size_t)H*FD, (size_t)FD*H,
            (size_t)6*MOD*H*TE, (size_t)6*MOD*H,
            H, H
        };
        snprintf(names[0], 64, "block_%d_to_q", bl);
        snprintf(names[1], 64, "block_%d_to_k", bl);
        snprintf(names[2], 64, "block_%d_to_v", bl);
        snprintf(names[3], 64, "block_%d_to_out", bl);
        snprintf(names[4], 64, "block_%d_nq_w", bl);
        snprintf(names[5], 64, "block_%d_nk_w", bl);
        snprintf(names[6], 64, "block_%d_ff1", bl);
        snprintf(names[7], 64, "block_%d_ff2", bl);
        snprintf(names[8], 64, "block_%d_ffg", bl);
        snprintf(names[9], 64, "block_%d_adaln_w", bl);
        snprintf(names[10], 64, "block_%d_adaln_b", bl);
        snprintf(names[11], 64, "block_%d_norm1_w", bl);
        snprintf(names[12], 64, "block_%d_norm2_w", bl);

        float *w[13];
        int ok = 1;
        for (int i = 0; i < 13; i++) {
            w[i] = load_bin(dir, names[i], expecteds[i]);
            if (!w[i]) { fprintf(stderr, "  block %d file %d (%s) failed\n", bl, i, names[i]); ok = 0; break; }
        }

        if (!ok) {
            fprintf(stderr, "Block %d: missing weights\n", bl);
            for (int i = 0; i < 13; i++) free_bin(w[i], expecteds[i]);
            break;
        }

        wubumm_h3block_t *block = wubumm_h3block_init(H, HEADS, HD, FD, TE,
            w[0], w[1], w[2], w[3],
            w[4], w[5],
            w[6], w[7], w[8],
            w[9], w[10],
            w[11], w[12]);

        if (!block) {
            fprintf(stderr, "Block %d: init failed\n", bl);
            break;
        }

        wubumm_h3block_forward(block, x, temb, adaln_idx, rot_cos, rot_sin, SEQ, 96, scratch);
        wubumm_h3block_close(block);
        
        /* Unmap weight files for this block */
        for (int i = 0; i < 13; i++) free_bin(w[i], expecteds[i]);

        if (bl % 10 == 0) printf("  Block %d done\n", bl);
    }

    printf("Done. First 8 values: ");
    for (int i = 0; i < 8; i++) printf("%.2f ", x[i]);
    printf("\n");

    FILE *f = fopen("build/h3_streaming_output.bin", "wb");
    fwrite(x, sizeof(float), (size_t)SEQ * H, f);
    fclose(f);
    printf("Output saved to build/h3_streaming_output.bin\n");

    free(x); free(scratch); free(adaln_idx);
    return 0;
}
