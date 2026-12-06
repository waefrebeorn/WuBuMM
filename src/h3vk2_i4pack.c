/* h3vk2_i4pack.c — int8 [N,K] + per-row f32 scale -> int4 group-packed [N,K/2] + f32 [N,NG]
 *
 * This is the C11 twin of tools/pack_i4.py:quant_rows(). It exists so the engine can
 * turn the int8 checkpoint slice it already reads into 4-bit group-packed weights
 * without a second 10.8 GB checkpoint on disk.
 *
 * CONTRACT (must stay bit-identical to pack_i4.py -- verified by tools/bench_i4pack.c):
 *   wf      = (float)w[n][k] * row_scale[n]          (dequantise first: groups are
 *                                                     computed on real weights)
 *   amax    = max |wf| over the G k-elements of the group
 *   s4      = amax > 0 ? amax / 7 : 1                (all-zero group packs to zeros)
 *   q       = clamp(rintf(wf / s4), -8, 7)           round-half-to-EVEN, as np.rint
 *   packed  = (q[even] & 0xF) | ((q[odd] & 0xF) << 4)   LOW nibble = even column
 *
 * No division by 16 anywhere: the shader sign-extends with n - (n >= 8 ? 16 : 0).
 */
#include <math.h>
#include <emmintrin.h>   /* _mm_cvtss_si32: hardware nearest-even rounding */
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "h3vk2_i4pack.h"

void h3vk2_i4_pack(const int8_t *w, const float *row_scale,
                   int N, int K, int G,
                   uint8_t *out_packed, float *out_scale)
{
    const int NG = G ? K / G : 1;
    const int kg = G ? G : K;

    for (int n = 0; n < N; n++) {
        const float rs = row_scale[n];
        for (int g = 0; g < NG; g++) {
            const int8_t *wr = w + (size_t)n * (size_t)K + (size_t)g * (size_t)kg;

            /* pass 1: group amax on dequantised values */
            float amax = 0.0f;
            for (int k = 0; k < kg; k++) {
                const float v = (float)wr[k] * rs;
                const float a = v < 0.0f ? -v : v;
                if (a > amax) amax = a;
            }
            const float s4 = (amax > 0.0f) ? amax / 7.0f : 1.0f;
            out_scale[(size_t)n * (size_t)NG + (size_t)g] = s4;

            /* pass 2: quantise + interleave. kg is even for every legal G (G % 32 == 0)
             * and for the per-row path K is even, so pairs never straddle a group.
             * DIVIDE, do not multiply by 1/s4: numpy divides, and the two round
             * differently on ties (measured: 0.3% of nibbles off by one). */
            uint8_t *dst = out_packed + (size_t)n * (size_t)(K / 2) + (size_t)(g * kg) / 2u;
            for (int k = 0; k < kg; k += 2) {
                /* CVTSS2SI rounds per MXCSR (nearest-even, the default) = np.rint.
                 * Calling rintf() here costs ~130 ns/weight: MSVC still emits a libm
                 * call even under /arch:AVX2, which made a full pack take 21 minutes. */
                int q0 = _mm_cvtss_si32(_mm_set_ss(((float)wr[k] * rs) / s4));
                int q1 = _mm_cvtss_si32(_mm_set_ss(((float)wr[k + 1] * rs) / s4));
                q0 = q0 < -8 ? -8 : (q0 > 7 ? 7 : q0);
                q1 = q1 < -8 ? -8 : (q1 > 7 ? 7 : q1);
                const uint8_t a = (uint8_t)(q0 & 0xF);
                const uint8_t b = (uint8_t)(q1 & 0xF);
                dst[k >> 1] = (uint8_t)(a | (uint8_t)(b << 4));
            }
        }
    }
}

/* Inverse of the shader read path, for the verification harness only. */
void h3vk2_i4_unpack(const uint8_t *packed, const float *scale,
                     int N, int K, int G, float *out)
{
    const int NG = G ? K / G : 1;
    const int kg = G ? G : K;
    for (int n = 0; n < N; n++) {
        for (int g = 0; g < NG; g++) {
            const float s4 = scale[(size_t)n * (size_t)NG + (size_t)g];
            const uint8_t *src = packed + (size_t)n * (size_t)(K / 2) + (size_t)(g * kg) / 2u;
            float *dst = out + (size_t)n * (size_t)K + (size_t)g * (size_t)kg;
            for (int k = 0; k < kg; k += 2) {
                int lo = (int)(src[k >> 1] & 0xF);
                int hi = (int)((src[k >> 1] >> 4) & 0xF);
                lo = lo >= 8 ? lo - 16 : lo;
                hi = hi >= 8 ? hi - 16 : hi;
                dst[k]     = (float)lo * s4;
                dst[k + 1] = (float)hi * s4;
            }
        }
    }
}
