/* wubumm_convrot.c — ComfyUI INT8 ConvRot rotation (see wubumm_convrot.h).
 *
 * H(256) = h4 (x) h4 (x) h4 (x) h4 / 16 with
 *   h4 = [[1,1,1,-1],[1,1,-1,1],[1,-1,1,1],[-1,1,1,1]]
 * symmetric, and orthogonal: H = H^T, H @ H = I.
 *
 * The 4-level Kronecker structure makes x @ H a length-4 radix butterfly:
 * 4 stages x 4-point transform (each x0.5) = 16 multiply-adds per element
 * instead of 256. Index layout of H is base-4 digits (j1,j2,j3,j4) with
 * strides (64,16,4,1).
 */
#include "wubumm_convrot.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const float H4[4][4] = {
    {1.0f, 1.0f, 1.0f, -1.0f},
    {1.0f, 1.0f, -1.0f, 1.0f},
    {1.0f, -1.0f, 1.0f, 1.0f},
    {-1.0f, 1.0f, 1.0f, 1.0f},
};

void wubumm_convrot_group256(float *x) {
    static const int stride[4] = {64, 16, 4, 1};
    for (int s = 0; s < 4; s++) {
        const int st = stride[s];
        const int block = st * 4;
        for (int base = 0; base < WUBUMM_CONVROT_GROUP; base += block) {
            for (int inner = 0; inner < st; inner++) {
                float *p = x + base + inner;
                const float t0 = p[0 * st], t1 = p[1 * st];
                const float t2 = p[2 * st], t3 = p[3 * st];
                p[0 * st] = 0.5f * (t0 + t1 + t2 - t3);
                p[1 * st] = 0.5f * (t0 + t1 - t2 + t3);
                p[2 * st] = 0.5f * (t0 - t1 + t2 + t3);
                p[3 * st] = 0.5f * (-t0 + t1 + t2 + t3);
            }
        }
    }
}

void wubumm_convrot_rotate(float *x, int64_t n) {
    int64_t g;
    if (!x || n <= 0) return;
    if ((n % WUBUMM_CONVROT_GROUP) != 0) return;
    const int64_t groups = n / WUBUMM_CONVROT_GROUP;
    #pragma omp parallel for schedule(static) if (groups > 64)
    for (g = 0; g < groups; g++)
        wubumm_convrot_group256(x + g * WUBUMM_CONVROT_GROUP);
}

void wubumm_convrot_rotate_rows(float *w, int64_t rows, int64_t cols) {
    if (!w || rows <= 0 || cols <= 0) return;
    if ((cols % WUBUMM_CONVROT_GROUP) != 0) return;
    wubumm_convrot_rotate(w, rows * cols);
}

void wubumm_convrot_matrix256(float *h) {
    if (!h) return;
    for (int j = 0; j < WUBUMM_CONVROT_GROUP; j++) {
        const int j1 = j / 64, j2 = (j / 16) % 4, j3 = (j / 4) % 4, j4 = j % 4;
        for (int i = 0; i < WUBUMM_CONVROT_GROUP; i++) {
            const int i1 = i / 64, i2 = (i / 16) % 4, i3 = (i / 4) % 4, i4 = i % 4;
            h[(int64_t)j * WUBUMM_CONVROT_GROUP + i] =
                H4[j1][i1] * H4[j2][i2] * H4[j3][i3] * H4[j4][i4] / 16.0f;
        }
    }
}

int wubumm_convrot_selftest(void) {
    float *h = (float *)malloc((size_t)WUBUMM_CONVROT_GROUP * WUBUMM_CONVROT_GROUP * sizeof(float));
    float *a = (float *)malloc((size_t)WUBUMM_CONVROT_GROUP * sizeof(float));
    float *b = (float *)malloc((size_t)WUBUMM_CONVROT_GROUP * sizeof(float));
    float *c = (float *)malloc((size_t)WUBUMM_CONVROT_GROUP * sizeof(float));
    if (!h || !a || !b || !c) { free(h); free(a); free(b); free(c); return -1; }

    wubumm_convrot_matrix256(h);

    /* orthogonality: H @ H^T == I */
    float worst_orth = 0.0f;
    for (int i = 0; i < 256; i++) {
        for (int k = 0; k < 256; k++) {
            float acc = 0.0f;
            for (int j = 0; j < 256; j++)
                acc += h[i * 256 + j] * h[k * 256 + j];
            const float expect = (i == k) ? 1.0f : 0.0f;
            const float d = fabsf(acc - expect);
            if (d > worst_orth) worst_orth = d;
        }
    }

    /* butterfly vs explicit y = x @ H */
    unsigned seed = 12345u;
    float worst = 0.0f, scale = 0.0f;
    for (int trial = 0; trial < 8; trial++) {
        for (int i = 0; i < 256; i++) {
            seed = seed * 1664525u + 1013904223u;
            a[i] = ((float)((seed >> 8) & 0xFFFF) / 32768.0f) - 1.0f;
            if (fabsf(a[i]) > scale) scale = fabsf(a[i]);
        }
        memcpy(b, a, 256 * sizeof(float));
        wubumm_convrot_group256(b);
        for (int i = 0; i < 256; i++) {
            float acc = 0.0f;
            for (int j = 0; j < 256; j++) acc += a[j] * h[j * 256 + i];
            c[i] = acc;
            const float d = fabsf(acc - b[i]);
            if (d > worst) worst = d;
        }
    }
    /* round trip: rotate twice == identity */
    memcpy(b, a, 256 * sizeof(float));
    wubumm_convrot_group256(b);
    wubumm_convrot_group256(b);
    float worst_rt = 0.0f;
    for (int i = 0; i < 256; i++) {
        const float d = fabsf(a[i] - b[i]);
        if (d > worst_rt) worst_rt = d;
    }

    printf("CONVROT selftest: orthogonality maxdev %.3e, butterfly-vs-matrix %.3e, roundtrip %.3e\n",
           worst_orth, worst, worst_rt);
    free(h); free(a); free(b); free(c);
    const int ok = (worst_orth < 1e-5f) && (worst < 1e-5f) && (worst_rt < 1e-6f);
    return ok ? 0 : 1;
}

#ifdef WUBUMM_CONVROT_MAIN
int main(void) { return wubumm_convrot_selftest(); }
#endif
