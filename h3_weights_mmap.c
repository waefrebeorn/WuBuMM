/*
 * h3_weights_mmap.c — Memory-mapped weight loading for H3 DiT
 * Maps all weight files into virtual address space, OS handles paging.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <Windows.h>

typedef struct {
    HANDLE hFile;
    HANDLE hMap;
    void *data;
    size_t size;
} MmapFile;

static MmapFile mmap_open(const char *path) {
    MmapFile mf = {0};
    mf.hFile = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (mf.hFile == INVALID_HANDLE_VALUE) { fprintf(stderr, "FAIL: %s\n", path); return mf; }
    LARGE_INTEGER sz;
    GetFileSizeEx(mf.hFile, &sz);
    mf.size = (size_t)sz.QuadPart;
    mf.hMap = CreateFileMapping(mf.hFile, NULL, PAGE_READONLY, 0, 0, NULL);
    if (!mf.hMap) { CloseHandle(mf.hFile); mf.hFile = INVALID_HANDLE_VALUE; return mf; }
    mf.data = MapViewOfFile(mf.hMap, FILE_MAP_READ, 0, 0, 0);
    if (!mf.data) { CloseHandle(mf.hMap); CloseHandle(mf.hFile); mf.hFile = INVALID_HANDLE_VALUE; return mf; }
    return mf;
}

static void mmap_close(MmapFile *mf) {
    if (mf->data) UnmapViewOfFile(mf->data);
    if (mf->hMap) CloseHandle(mf->hMap);
    if (mf->hFile != INVALID_HANDLE_VALUE) CloseHandle(mf->hFile);
    memset(mf, 0, sizeof(*mf));
    mf->hFile = INVALID_HANDLE_VALUE;
}

/*
 * Usage: h3_weights_mmap.exe <weights_dir>
 * Tests that all weight files can be mmap'd simultaneously.
 */
int main(int argc, char **argv) {
    const char *dir = argc > 1 ? argv[1] : "build/h3_q8_weights";
    
    /* Try to mmap all weight files for all 50 blocks */
    #define LAYERS 50
    MmapFile mf_q[LAYERS], mf_k[LAYERS], mf_v[LAYERS], mf_out[LAYERS];
    MmapFile mf_fg[LAYERS], mf_f1[LAYERS], mf_f2[LAYERS];
    MmapFile mf_qs[LAYERS], mf_ks[LAYERS], mf_vs[LAYERS], mf_os[LAYERS];
    MmapFile mf_fgs[LAYERS], mf_f1s[LAYERS], mf_f2s[LAYERS];
    
    size_t total_mapped = 0;
    int loaded = 0;
    
    for (int bl = 0; bl < LAYERS; bl++) {
        char path[1024];
        
        snprintf(path, 1024, "%s/block_%d_q.i8", dir, bl);
        mf_q[bl] = mmap_open(path);
        if (mf_q[bl].hFile == INVALID_HANDLE_VALUE) goto cleanup;
        total_mapped += mf_q[bl].size;
        
        snprintf(path, 1024, "%s/block_%d_k.i8", dir, bl);
        mf_k[bl] = mmap_open(path);
        if (mf_k[bl].hFile == INVALID_HANDLE_VALUE) goto cleanup;
        total_mapped += mf_k[bl].size;
        
        snprintf(path, 1024, "%s/block_%d_v.i8", dir, bl);
        mf_v[bl] = mmap_open(path);
        if (mf_v[bl].hFile == INVALID_HANDLE_VALUE) goto cleanup;
        total_mapped += mf_v[bl].size;
        
        snprintf(path, 1024, "%s/block_%d_out.i8", dir, bl);
        mf_out[bl] = mmap_open(path);
        if (mf_out[bl].hFile == INVALID_HANDLE_VALUE) goto cleanup;
        total_mapped += mf_out[bl].size;
        
        snprintf(path, 1024, "%s/block_%d_ffg.i8", dir, bl);
        mf_fg[bl] = mmap_open(path);
        if (mf_fg[bl].hFile == INVALID_HANDLE_VALUE) goto cleanup;
        total_mapped += mf_fg[bl].size;
        
        snprintf(path, 1024, "%s/block_%d_ff1.i8", dir, bl);
        mf_f1[bl] = mmap_open(path);
        if (mf_f1[bl].hFile == INVALID_HANDLE_VALUE) goto cleanup;
        total_mapped += mf_f1[bl].size;
        
        snprintf(path, 1024, "%s/block_%d_ff2.i8", dir, bl);
        mf_f2[bl] = mmap_open(path);
        if (mf_f2[bl].hFile == INVALID_HANDLE_VALUE) goto cleanup;
        total_mapped += mf_f2[bl].size;
        
        snprintf(path, 1024, "%s/block_%d_q.scale", dir, bl);
        mf_qs[bl] = mmap_open(path);
        total_mapped += mf_qs[bl].size;
        
        snprintf(path, 1024, "%s/block_%d_k.scale", dir, bl);
        mf_ks[bl] = mmap_open(path);
        total_mapped += mf_ks[bl].size;
        
        snprintf(path, 1024, "%s/block_%d_v.scale", dir, bl);
        mf_vs[bl] = mmap_open(path);
        total_mapped += mf_vs[bl].size;
        
        snprintf(path, 1024, "%s/block_%d_out.scale", dir, bl);
        mf_os[bl] = mmap_open(path);
        total_mapped += mf_os[bl].size;
        
        snprintf(path, 1024, "%s/block_%d_ffg.scale", dir, bl);
        mf_fgs[bl] = mmap_open(path);
        total_mapped += mf_fgs[bl].size;
        
        snprintf(path, 1024, "%s/block_%d_ff1.scale", dir, bl);
        mf_f1s[bl] = mmap_open(path);
        total_mapped += mf_f1s[bl].size;
        
        snprintf(path, 1024, "%s/block_%d_ff2.scale", dir, bl);
        mf_f2s[bl] = mmap_open(path);
        total_mapped += mf_f2s[bl].size;
        
        loaded++;
    }
    
    printf("Successfully mmap'd %d blocks, total %.1f GB\n", loaded, total_mapped / 1e9);
    
cleanup:
    for (int i = 0; i < loaded; i++) {
        mmap_close(&mf_q[i]); mmap_close(&mf_k[i]); mmap_close(&mf_v[i]); mmap_close(&mf_out[i]);
        mmap_close(&mf_fg[i]); mmap_close(&mf_f1[i]); mmap_close(&mf_f2[i]);
        mmap_close(&mf_qs[i]); mmap_close(&mf_ks[i]); mmap_close(&mf_vs[i]); mmap_close(&mf_os[i]);
        mmap_close(&mf_fgs[i]); mmap_close(&mf_f1s[i]); mmap_close(&mf_f2s[i]);
    }
    return 0;
}
