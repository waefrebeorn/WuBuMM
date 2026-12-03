/* i8_levels.c — how many distinct values does each I8 weight tensor actually use?
 *
 * Answers one question: can 4-bit storage be LOSSLESS for these weights?
 *   distinct <= 16  -> a per-tensor 4-bit codebook is exact, parity survives
 *   distinct > 16   -> bits were dropped; no register scheme can restore them
 *
 * C11, libc only. Usage:
 *   i8_levels <safetensors> <manifest>
 * manifest lines: name \t dtype \t numel \t off_begin \t off_end
 */
#define _FILE_OFFSET_BITS 64
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#define CHUNK (4u << 20)

static void die(const char *m, const char *a) {
    fprintf(stderr, "i8_levels: %s%s\n", m, a ? a : "");
    exit(1);
}

int main(int argc, char **argv) {
    if (argc < 3) die("usage: i8_levels <safetensors> <manifest>", NULL);

    FILE *fp = fopen(argv[1], "rb");
    if (!fp) die("cannot open ", argv[1]);

    /* safetensors: u64 little-endian header length, then JSON header */
    uint64_t hlen = 0;
    if (fread(&hlen, sizeof hlen, 1, fp) != 1) die("cannot read header length", NULL);
    const uint64_t data_base = 8 + hlen;

    FILE *mf = fopen(argv[2], "r");
    if (!mf) die("cannot open ", argv[2]);

    unsigned char *buf = malloc(CHUNK);
    if (!buf) die("oom", NULL);

    char line[512];
    uint64_t tot_bytes = 0, lossless_bytes = 0, scanned = 0;
    long n_tensors = 0, n_lossless = 0;
    long hist_global[256] = {0};

    printf("%-56s %10s %8s %6s %6s\n", "tensor", "numel", "distinct", "min", "max");

    while (fgets(line, sizeof line, mf)) {
        char name[256], dtype[16];
        unsigned long long numel, b0, b1;
        if (sscanf(line, "%255s\t%15s\t%llu\t%llu\t%llu", name, dtype, &numel, &b0, &b1) != 5)
            continue;
        if (strcmp(dtype, "I8") != 0) continue;

        const uint64_t nbytes = b1 - b0;
        if (fseeko(fp, (off_t)(data_base + b0), SEEK_SET) != 0) die("seek failed ", name);

        long hist[256] = {0};
        uint64_t left = nbytes;
        while (left) {
            size_t want = left > CHUNK ? CHUNK : (size_t)left;
            size_t got = fread(buf, 1, want, fp);
            if (got == 0) die("short read ", name);
            for (size_t i = 0; i < got; i++) hist[buf[i]]++;
            left -= got;
        }

        int distinct = 0, lo = -1, hi = -1;
        for (int v = 0; v < 256; v++) {
            if (hist[v]) {
                distinct++;
                if (lo < 0) lo = v;
                hi = v;
                hist_global[v] += hist[v];
            }
        }
        printf("%-56.56s %10llu %8d %6d %6d%s\n", name, numel, distinct,
               lo - 128, hi - 128, distinct <= 16 ? "  <- 4-bit lossless" : "");

        n_tensors++;
        tot_bytes += nbytes;
        scanned += nbytes;
        if (distinct <= 16) { n_lossless++; lossless_bytes += nbytes; }
    }

    int gdistinct = 0;
    for (int v = 0; v < 256; v++) if (hist_global[v]) gdistinct++;

    printf("\nSUMMARY\n");
    printf("  int8 tensors          %ld\n", n_tensors);
    printf("  bytes scanned         %.2f GB\n", scanned / 1e9);
    printf("  tensors <=16 levels   %ld (%.2f GB, %.1f%% of int8 bytes)\n",
           n_lossless, lossless_bytes / 1e9, tot_bytes ? 100.0 * lossless_bytes / tot_bytes : 0.0);
    printf("  global distinct values across all I8 data: %d\n", gdistinct);
    printf("  verdict: %s\n",
           n_lossless == n_tensors
             ? "4-bit storage is LOSSLESS with a per-tensor codebook"
             : (lossless_bytes * 2 > tot_bytes
                  ? "PARTIAL: 4-bit exact for some tensors, lossy for the rest"
                  : "4-bit storage DROPS INFORMATION — bit-exact parity impossible"));
    free(buf);
    fclose(mf);
    fclose(fp);
    return 0;
}
