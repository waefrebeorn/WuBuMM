/* bench_i4pack.c — byte-equality harness for h3vk2_i4_pack().
 *
 *   mk_i4pack_case.py  ->  build/i4pack_case.bin   (hdr {N,K,G} u32 | int8 W[N,K] | f32 S[N])
 *   bench_i4pack.exe       ->  build/i4pack_c.bin  (hdr {N,K,NG} u32 | u8 packed[N,K/2] | f32 scale[N,NG])
 *   python compare         ->  asserts the C bytes equal pack_i4.py:quant_rows() exactly.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

#include "h3vk2_i4pack.h"

static void *xread(FILE *f, size_t n)
{
    void *p = malloc(n ? n : 1);
    if (!p) { fprintf(stderr, "oom %zu\n", n); exit(2); }
    if (fread(p, 1, n, f) != n) { fprintf(stderr, "short read %zu\n", n); exit(2); }
    return p;
}

int main(void)
{
    FILE *fi = fopen("build/i4pack_case.bin", "rb");
    if (!fi) { fprintf(stderr, "missing build/i4pack_case.bin (run tools/mk_i4pack_case.py)\n"); return 2; }
    uint32_t h[3];
    if (fread(h, sizeof(uint32_t), 3, fi) != 3) return 2;
    const int N = (int)h[0], K = (int)h[1], G = (int)h[2];
    const int NG = G ? K / G : 1;

    int8_t *W = (int8_t *)xread(fi, (size_t)N * (size_t)K);
    float  *S = (float  *)xread(fi, (size_t)N * sizeof(float));
    fclose(fi);

    uint8_t *packed = (uint8_t *)malloc((size_t)N * (size_t)(K / 2));
    float   *scale  = (float   *)malloc((size_t)N * (size_t)NG * sizeof(float));
    float   *back   = (float   *)malloc((size_t)N * (size_t)K * sizeof(float));
    if (!packed || !scale || !back) return 2;

    h3vk2_i4_pack(W, S, N, K, G, packed, scale);
    const clock_t t_pack = clock();
    fprintf(stderr, "  [timing] pack      %.0f ms\n", 1000.0 * (double)t_pack / CLOCKS_PER_SEC);

    /* round-trip error, reported here so a byte mismatch is not the only signal */
    const clock_t t_un = clock();
    h3vk2_i4_unpack(packed, scale, N, K, G, back);
    fprintf(stderr, "  [timing] unpack    %.0f ms\n", 1000.0 * (double)(clock() - t_un) / CLOCKS_PER_SEC);
    double dot = 0.0, na = 0.0, nb = 0.0, mx = 0.0, amax = 0.0;
    for (size_t i = 0; i < (size_t)N * (size_t)K; i++) {
        const double ref = (double)W[i] * (double)S[i / (size_t)K];
        const double got = (double)back[i];
        const double d = fabs(got - ref);
        if (d > mx) mx = d;
        if (fabs(ref) > amax) amax = fabs(ref);
        dot += got * ref; na += got * got; nb += ref * ref;
    }
    printf("i4pack N=%d K=%d G=%d NG=%d  cos=%.9f  max|d|=%.6g  max|d|/amax=%.4f\n",
           N, K, G, NG, (na > 0 && nb > 0) ? dot / sqrt(na * nb) : 0.0, mx, amax > 0 ? mx / amax : 0.0);

    FILE *fo = fopen("build/i4pack_c.bin", "wb");
    if (!fo) return 2;
    uint32_t oh[3] = { (uint32_t)N, (uint32_t)K, (uint32_t)NG };
    fwrite(oh, sizeof(uint32_t), 3, fo);
    fwrite(packed, 1, (size_t)N * (size_t)(K / 2), fo);
    fwrite(scale, sizeof(float), (size_t)N * (size_t)NG, fo);
    fclose(fo);
    printf("wrote build/i4pack_c.bin (%zu + %zu bytes)\n",
           (size_t)N * (size_t)(K / 2), (size_t)N * (size_t)NG * sizeof(float));
    free(W); free(S); free(packed); free(scale); free(back);
    return 0;
}
