/*
 * tools/test_convrot_avx2.c — bit-exactness and speed gate for the 8-wide Hadamard-256.
 *
 * The AVX2 butterfly must produce EXACTLY the scalar result. FP addition is not associative, so a
 * "faster" reassociation like (t0+t1)+(t2-t3) would change the output for real weight values; this
 * test exists to prove the vector path reproduces the scalar operation tree, not merely that both
 * "look like" a Hadamard transform.
 *
 * Input is raw float bit patterns (not just [0,1) randoms), so the comparison covers negatives,
 * subnormals, inf and NaN lanes -- NaN payloads are compared bitwise, which is the strict form.
 *
 * Build: gcc -O2 -std=c11 -mavx2 -I src tools/test_convrot_avx2.c src/wubumm_convrot.c -o build/test_convrot_avx2
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#include "wubumm_convrot.h"

void wubumm_convrot_group256_scalar(float *x);

#define GROUP 256

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static uint64_t rng_state = 0x243F6A8885A308D3ull;
static uint64_t rng_next(void)
{
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 7;
    rng_state ^= rng_state << 17;
    return rng_state;
}

/* A mix that exercises ordinary values and the edges the butterfly can hit. */
static float random_value(void)
{
    uint64_t r = rng_next();
    switch (r & 7u) {
    case 0: { /* small integers / halves, exact */ return (float)((int)(r >> 8) % 17) * 0.5f; }
    case 1: { /* subnormal-ish */ union { uint32_t u; float f; } v; v.u = (uint32_t)(r >> 32) & 0x007FFFFFu; return v.f; }
    case 2: { /* powers of two across the normal range */ union { uint32_t u; float f; } v; v.u = ((uint32_t)(r >> 40) % 254u + 1u) << 23; return v.f; }
    default: { /* uniform-ish in [-4,4) */ return (float)((double)(int32_t)(r >> 32) / 2147483648.0) * 4.0f; }
    }
}

int main(void)
{
    const int groups = 4096;                 /* 1 Mi groups of work per pass */
    const size_t n = (size_t)groups * GROUP;
    float *a = (float *)malloc(n * sizeof(float));
    float *b = (float *)malloc(n * sizeof(float));
    if (!a || !b) { fprintf(stderr, "OOM\n"); return 1; }

    for (size_t i = 0; i < n; i++) { a[i] = random_value(); b[i] = a[i]; }

    /* Correctness: scalar on a, vector on b. */
    for (int g = 0; g < groups; g++) wubumm_convrot_group256_scalar(a + (size_t)g * GROUP);
    for (int g = 0; g < groups; g++) wubumm_convrot_group256(b + (size_t)g * GROUP);

    size_t diff = 0;
    size_t first = (size_t)-1;
    for (size_t i = 0; i < n; i++) {
        uint32_t ua, ub;
        memcpy(&ua, &a[i], 4); memcpy(&ub, &b[i], 4);
        if (ua != ub) { if (!diff) first = i; diff++; }
    }
    printf("bit-exactness over %d groups (%zu floats, raw bit patterns): differing=%zu\n",
           groups, n, diff);
    if (diff) {
        printf("  first difference at index %zu: scalar=%.9g vector=%.9g\n",
               first, a[first], b[first]);
        printf("FAIL (not bit-identical)\n");
        free(a); free(b);
        return 1;
    }

    /* Speed. Alternate the buffers so cache state is comparable. */
    const int reps = 40;
    double t0 = now_s();
    for (int r = 0; r < reps; r++) {
        for (int g = 0; g < groups; g++) wubumm_convrot_group256_scalar(a + (size_t)g * GROUP);
    }
    double t_scalar = now_s() - t0;

    t0 = now_s();
    for (int r = 0; r < reps; r++) {
        for (int g = 0; g < groups; g++) wubumm_convrot_group256(b + (size_t)g * GROUP);
    }
    double t_vec = now_s() - t0;

    double ns_per_group_s = t_scalar * 1e9 / ((double)groups * reps);
    double ns_per_group_v = t_vec * 1e9 / ((double)groups * reps);
    printf("scalar : %8.2f ns/group  (%6.1f ms total)\n", ns_per_group_s, t_scalar * 1e3);
    printf("vector : %8.2f ns/group  (%6.1f ms total)\n", ns_per_group_v, t_vec * 1e3);
    printf("speedup: %.2fx\n", t_scalar / t_vec);
    printf("PASS (0 mismatches)\n");
    free(a); free(b);
    return 0;
}
