/* pack_q6k.c — offline Q6_K packer for the linear weights, keyed by a checkpoint stamp.
 *
 * WHY OFFLINE: the format depends only on (checkpoint, tensor name, shape). Paying the pack cost
 * per run is what made the int4 tier a 43 s cold / 23.9 s warm proposition; the codes belong on
 * disk. Same discipline as H3_I4_CACHE: the stamp comes from the checkpoint's size+mtime, so a
 * stale cache fails closed instead of silently mixing formats.
 *
 * SCOPE: fc1/fc2 are the tensors whose 4-bit tier fails the 0.999 doctrine (0.990 through a full
 * MLP). Q6_K at 6.5625 bits/weight measured 0.99974 there at 82% of int8's bytes. qkv/out_proj are
 * left at whatever the engine already does — do not silently re-encode them here.
 *
 * usage: pack_q6k.exe <checkpoint> <outdir> [nblocks]      (nblocks default: all)
 */
#include "wubumm_safetensors.h"
#include "h3_q6k.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

typedef struct { long long size; long long mtime; } stamp_t;

static stamp_t file_stamp(const char *p) {
    struct _stat64 s;
    stamp_t r = {0, 0};
    if (_stat64(p, &s) == 0) { r.size = (long long)s.st_size; r.mtime = (long long)s.st_mtime; }
    return r;
}

/* pack one tensor; returns bytes written, or -1 */
static long long pack_tensor(wubumm_st_t *st, const char *tname, const char *outdir,
                             const char *stamp, int blk, const char *tag,
                             double *relL2_out) {
    const st_tensor_info_t *ti = wubumm_st_find(st, tname);
    if (!ti || ti->ndim != 2) { fprintf(stderr, "  skip %s (missing/ndim)\n", tname); return -1; }
    long N = (long)ti->shape[0], K = (long)ti->shape[1];
    if (K % H3_Q6K_QK) { fprintf(stderr, "  skip %s (K=%ld not %d-aligned)\n", tname, K, H3_Q6K_QK); return -1; }

    const int8_t *raw = (const int8_t *)wubumm_st_get_raw(st, tname, ST_DTYPE_I8);
    if (!raw) { fprintf(stderr, "  skip %s (not int8)\n", tname); return -1; }

    char sname[256];
    snprintf(sname, sizeof sname, "%s", tname);
    char *dot = strstr(sname, ".weight");
    if (dot) snprintf(dot, sizeof sname - (size_t)(dot - sname), ".weight_scale");
    float *sc = (float *)calloc((size_t)N, sizeof(float));
    if (!sc || wubumm_st_get_f32_direct(st, sname, sc, (int)N) < 0) {
        fprintf(stderr, "  skip %s (no scales)\n", tname); free(sc); return -1;
    }

    size_t row_pk = h3_q6k_packed_bytes((size_t)K);
    uint8_t *pk = (uint8_t *)malloc(row_pk);
    float   *rowf = (float *)malloc((size_t)K * sizeof(float));
    float   *rowq = (float *)malloc((size_t)K * sizeof(float));
    if (!pk || !rowf || !rowq) { fprintf(stderr, "  alloc fail\n"); free(sc); return -1; }

    char path[1024];
    snprintf(path, sizeof path, "%s/q6k_%s_bl%02d_%s.bin", outdir, stamp, blk, tag);
    FILE *f = fopen(path, "wb");
    if (!f) { fprintf(stderr, "  cannot write %s\n", path); free(pk); free(rowf); free(rowq); free(sc); return -1; }

    double num = 0, den = 0;
    for (long r = 0; r < N; r++) {
        for (long c = 0; c < K; c++) rowf[c] = (float)raw[(size_t)r * K + c] * sc[r];
        h3_q6k_pack(rowf, (size_t)K, pk);
        fwrite(pk, 1, row_pk, f);
        if (relL2_out && r < 64) {                    /* verify band on the first 64 rows */
            h3_q6k_unpack(pk, (size_t)K, rowq);
            for (long c = 0; c < K; c++) {
                double e = rowq[c] - (double)rowf[c];
                num += e * e; den += (double)rowf[c] * (double)rowf[c];
            }
        }
    }
    fclose(f);
    if (relL2_out) *relL2_out = den > 0 ? sqrt(num / den) : 0.0;

    long long total = (long long)N * (long long)row_pk;
    printf("  %-28s %5ld x %5ld -> %8.1f MB  (int8 would be %8.1f MB)\n",
           tag, N, K, total / 1048576.0, (double)N * K / 1048576.0);
    free(pk); free(rowf); free(rowq); free(sc);
    return total;
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s <checkpoint> <outdir> [nblocks]\n", argv[0]); return 2; }
    const char *ckpt = argv[1], *outdir = argv[2];
    int nblocks = argc > 3 ? atoi(argv[3]) : -1;

    wubumm_st_t *st = wubumm_st_open(ckpt);
    if (!st) { fprintf(stderr, "FAIL open %s\n", ckpt); return 1; }

    stamp_t s = file_stamp(ckpt);
    char stamp[64];
    snprintf(stamp, sizeof stamp, "%llx%llx", (unsigned long long)s.size, (unsigned long long)s.mtime);

    _mkdir(outdir);
    printf("checkpoint stamp %s  outdir %s\n", stamp, outdir);

    long long total = 0;
    int done = 0;
    for (int b = 0; b < 1024; b++) {
        if (nblocks > 0 && b >= nblocks) break;
        char t1[128], t2[128];
        snprintf(t1, sizeof t1, "blocks.%d.mlp.fc1.weight", b);
        if (!wubumm_st_find(st, t1)) break;           /* stop at the real block count */
        snprintf(t2, sizeof t2, "blocks.%d.mlp.fc2.weight", b);
        double err = 0;
        long long a = pack_tensor(st, t1, outdir, stamp, b, "fc1", done == 0 ? &err : NULL);
        long long c = pack_tensor(st, t2, outdir, stamp, b, "fc2", NULL);
        if (a > 0) total += a;
        if (c > 0) total += c;
        if (done == 0 && a > 0)
            printf("  VERIFY block 0 fc1 first 64 rows: relL2 %.6f (expect ~0.0197)\n", err);
        done++;
        if (nblocks < 0 && (b % 10) == 9) printf("  ... %d blocks, %.2f GB\n", b + 1, total / 1073741824.0);
    }
    printf("DONE %d blocks, %lld bytes = %.2f GB (Q6_K at 6.5625 bits/weight)\n",
           done, total, total / 1073741824.0);
    wubumm_st_close(st);
    return done > 0 ? 0 : 1;
}
