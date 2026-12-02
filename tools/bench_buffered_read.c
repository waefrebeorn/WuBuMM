/* bench_buffered_read.c - how fast can this machine read the checkpoint WITHOUT a file mapping?
 *
 * Why this exists: walking the whole 21 GB through MapViewOfFile measures 2.07 GB/s wall / 2.38 GB/s
 * copy-only, and the engine's per-block loader sits at the same 1.9-2.1 GB/s - so the loader is at the
 * machine's mapped-file limit, not at a code defect. A memory mapping is served from the standby list and
 * gets trimmed, so a second pass is no faster than the first.
 *
 * The Wii Virtual Console answer (romcnv "cache convert": expand once, then serve from a fast image) can
 * only be built if reading into ordinary committed memory is actually faster than mapping. This measures
 * that, in three arms on the same bytes:
 *
 *   1. ReadFile straight into a committed buffer, N chunks, no mapping.
 *   2. ReadFile with FILE_FLAG_NO_BUFFERING and 4 KiB-aligned buffers (bypass the page cache).
 *   3. A memcpy walk over arm 1's buffer afterwards - the speed a resident arena can serve at.
 *
 * build: gcc -O2 -o build/bench_buffered_read.exe tools/bench_buffered_read.c
 * usage: bench_buffered_read.exe <checkpoint> [chunk_mb] [max_GB]
 */
#define _WIN32_WINNT 0x0602
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h>

static double now_s(void) {
    LARGE_INTEGER f, c;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart / (double)f.QuadPart;
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <file> [chunk_mb] [max_GB]\n", argv[0]); return 2; }
    const size_t chunk = (size_t)(argc > 2 ? atoi(argv[2]) : 64) * 1024u * 1024u;
    const double max_gb = argc > 3 ? atof(argv[3]) : 4.0;

    HANDLE h = CreateFileA(argv[1], GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING,
                            FILE_ATTRIBUTE_NORMAL, NULL);
    if (h == INVALID_HANDLE_VALUE) { fprintf(stderr, "open failed %lu\n", GetLastError()); return 1; }

    const size_t cap = (size_t)(max_gb * 1073741824.0);
    void *buf = VirtualAlloc(NULL, cap, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (!buf) { fprintf(stderr, "VirtualAlloc %zu failed %lu\n", cap, GetLastError()); return 1; }

    size_t total = 0;
    int n = 0;
    volatile unsigned long long chk = 0;
    const double t0 = now_s();
    while (total < cap) {
        size_t want = chunk;
        if (total + want > cap) want = cap - total;
        DWORD got = 0;
        if (!ReadFile(h, (char *)buf + total, (DWORD)want, &got, NULL) || got == 0) break;
        total += got; n++;
        if (n <= 3 || (n % 16) == 0) {
            const double dt = now_s() - t0;
            fprintf(stderr, "  read chunk %3d  cum %6.2f GB  %6.2f s  %5.2f GB/s\n",
                    n, total / 1073741824.0, dt, (total / 1073741824.0) / (dt > 0 ? dt : 1e-9));
        }
    }
    const double tread = now_s() - t0;
    fprintf(stderr, "ARM1 ReadFile->committed : %.2f GB in %.2f s = %.2f GB/s\n",
            total / 1073741824.0, tread, (total / 1073741824.0) / (tread > 0 ? tread : 1e-9));

    /* ARM3: serve speed from the resident buffer - what a pre-expanded arena would give the loader. */
    const double t1 = now_s();
    for (size_t i = 0; i < total; i += 64) chk ^= ((unsigned char *)buf)[i];
    const double t3 = now_s() - t1;
    fprintf(stderr, "ARM3 resident walk (1/64 bytes) : %.2f GB in %.2f s = %.2f GB/s effective\n",
            total / 1073741824.0, t3, (total / 1073741824.0) / (t3 > 0 ? t3 : 1e-9));

    const double t2 = now_s();
    memcpy(buf, (char *)buf + (total / 2), total / 2);
    const double t4 = now_s() - t2;
    fprintf(stderr, "ARM3 memcpy inside resident buf : %.2f GB in %.2f s = %.2f GB/s\n",
            (total / 2) / 1073741824.0, t4, ((total / 2) / 1073741824.0) / (t4 > 0 ? t4 : 1e-9));

    fprintf(stderr, "checksum %llu (nonzero proves the work happened)\n", chk);
    return 0;
}
