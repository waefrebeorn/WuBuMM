/* bench_mmap_read.c - is the mmap read 6 GB/s or 2 GB/s when the WHOLE checkpoint is walked?
 *
 * The engine copies 385 MB of weights per block at a uniform 2.1 GB/s (four memcpys, measured per matrix:
 * qkv 55 ms / 115.6 MB, out 18 / 38.5, fc1 71 / 154.1, fc2 34 / 77.0). A single 369 MB slice copy in
 * Python from the same mapping measured 6.0 GB/s. The difference is not the instruction: it is whether the
 * source pages stay hardware-cached while 19.5 GB is walked, versus one 369 MB window reused three times.
 *
 * This tool walks the whole file in block-sized chunks with one reusable destination buffer, so it answers
 * one question only: does the mapping sustain ~6 GB/s across 19.5 GB, or does it fall to ~2 GB/s?
 *
 * build:  gcc -O2 -o build/bench_mmap_read.exe tools/bench_mmap_read.c
 * usage:  bench_mmap_read.exe <checkpoint> [chunk_mb]
 */
#define _WIN32_WINNT 0x0602
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <windows.h>

static double now_s(void) {
    LARGE_INTEGER f, c;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart / (double)f.QuadPart;
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <checkpoint> [chunk_mb]\n", argv[0]); return 2; }
    const size_t chunk = (size_t)(argc > 2 ? atoi(argv[2]) : 369) * 1024u * 1024u;

    HANDLE h = CreateFileA(argv[1], GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING,
                            FILE_ATTRIBUTE_NORMAL, NULL);
    if (h == INVALID_HANDLE_VALUE) { fprintf(stderr, "open failed %lu\n", GetLastError()); return 1; }
    LARGE_INTEGER sz; GetFileSizeEx(h, &sz);
    HANDLE m = CreateFileMappingW(h, NULL, PAGE_READONLY, 0, 0, NULL);
    if (!m) { fprintf(stderr, "map failed %lu\n", GetLastError()); return 1; }
    const unsigned char *base = (const unsigned char *)MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0);
    if (!base) { fprintf(stderr, "view failed %lu\n", GetLastError()); return 1; }

    unsigned char *dst = (unsigned char *)malloc(chunk);
    if (!dst) { fprintf(stderr, "alloc failed\n"); return 1; }

    const double t0 = now_s();
    size_t off = 0, total = 0;
    double acc = 0.0;
    volatile unsigned long long chk = 0;
    int n = 0;
    while (off < (size_t)sz.QuadPart) {
        size_t n_ = chunk;
        if (off + n_ > (size_t)sz.QuadPart) n_ = (size_t)sz.QuadPart - off;
        const double ts = now_s();
        memcpy(dst, base + off, n_);
        const double dt = now_s() - ts;
        /* Force the copy to materialise: without a read of dst, -O2 dead-store-eliminates the memcpy and the
         * benchmark reports 0.0 ms per 369 MB (measured 360,351,562 GB/s, which is how this was caught).
         * Sampling every 64th byte costs 1.5 percent of the bytes and still requires every cache line. */
        for (size_t i = 0; i < n_; i += 64) chk ^= dst[i];
        acc += dt; n++;
        if (n <= 4 || (n % 10) == 0)
            fprintf(stderr, "chunk %3d  %7.1f MB  %7.1f ms  %5.2f GB/s\n",
                    n, n_ / 1048576.0, dt * 1000.0, (n_ / 1073741824.0) / (dt > 0 ? dt : 1e-9));
        total += n_;
        off += n_;
    }
    const double wall = now_s() - t0;
    fprintf(stderr, "TOTAL %zu bytes, %d chunks, sum of copies %.3f s, wall %.3f s, %.2f GB/s\n",
            total, n, acc, wall, (total / 1073741824.0) / (wall > 0 ? wall : 1e-9));
    fprintf(stderr, "checksum %llu (nonzero proves the copies happened)\n", chk);
    fprintf(stderr, "copy-only throughput %.2f GB/s (accounting for the clock around memcpy)\n",
            (total / 1073741824.0) / (acc > 0 ? acc : 1e-9));
    (void)acc;
    return 0;
}
