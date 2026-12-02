/* h3vk2_w35.c — W3A8 / W5A8 weight codec. See h3vk2_w35.h for the storage contract.
 *
 * No engine dependencies: bit planes in, float weights out. Kept self-contained so the parity gate
 * (src/h3vk2_w35_parity.c) links nothing but this file and the ConvRot rotation.
 */
#include "h3vk2_w35.h"
#include "wubumm_convrot.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int64_t h3w35_row_bytes(int64_t k, int bits) {
    if (k <= 0) return 0;
    return (k * (int64_t)bits) / 8;
}

int h3w35_bits_from_cols(int64_t k, int64_t cols) {
    if (k <= 0 || cols <= 0) return 0;
    if ((k * 3) % 8 == 0 && (k * 3) / 8 == cols) return 3;
    if ((k * 4) % 8 == 0 && (k * 4) / 8 == cols) return 4;
    if ((k * 5) % 8 == 0 && (k * 5) / 8 == cols) return 5;
    if ((k * 6) % 8 == 0 && (k * 6) / 8 == cols) return 6;
    return 0;
}

float h3w35_fp8_e4m3(uint8_t b) {
    const int sign = (b >> 7) & 1;
    const int exp = (b >> 3) & 0x0F;
    const int mant = b & 0x07;
    float v;
    if (exp == 0) {
        v = ((float)mant / 8.0f) * 0.015625f; /* subnormal: mant/8 * 2^-6 */
    } else if (exp == 15 && mant == 7) {
        v = NAN; /* e4m3fn: only 0x7F / 0xFF are NaN, no infinities */
    } else {
        v = (1.0f + (float)mant / 8.0f) * exp2f((float)(exp - 7));
    }
    return sign ? -v : v;
}

void h3w35_unpack_codes(const uint8_t *qdata, int64_t n, int64_t k, int bits, uint8_t *codes) {
    if (!qdata || !codes || n <= 0 || k <= 0) return;
    const int64_t stride = h3w35_row_bytes(k, bits);

    for (int64_t r = 0; r < n; r++) {
        const uint8_t *row = qdata + r * stride;
        uint8_t *dst = codes + r * k;
        switch (bits) {
        case 3: {
            /* low-2-bit plane (k/4 bytes) then top-bit plane (k/8 bytes) */
            const uint8_t *lo = row;
            const uint8_t *hi = row + k / 4;
            for (int64_t c = 0; c < k; c++) {
                const uint8_t l = (uint8_t)((lo[c >> 2] >> (2 * (c & 3))) & 0x3);
                const uint8_t h = (uint8_t)((hi[c >> 3] >> (c & 7)) & 0x1);
                dst[c] = (uint8_t)(l | (uint8_t)(h << 2));
            }
        } break;
        case 4: {
            /* nibble plane: even column = LOW nibble */
            for (int64_t c = 0; c < k; c++) dst[c] = (uint8_t)((row[c >> 1] >> (4 * (c & 1))) & 0xF);
        } break;
        case 5: {
            /* nibble plane (k/2 bytes) then 1-bit plane (k/8 bytes) = bit 4 */
            const uint8_t *hi = row + k / 2;
            for (int64_t c = 0; c < k; c++) {
                const uint8_t l = (uint8_t)((row[c >> 1] >> (4 * (c & 1))) & 0xF);
                const uint8_t h = (uint8_t)((hi[c >> 3] >> (c & 7)) & 0x1);
                dst[c] = (uint8_t)(l | (uint8_t)(h << 4));
            }
        } break;
        case 6: {
            /* nibble plane (k/2 bytes) then 2-bit plane (k/4 bytes) = bits 4..5 */
            const uint8_t *hi = row + k / 2;
            for (int64_t c = 0; c < k; c++) {
                const uint8_t l = (uint8_t)((row[c >> 1] >> (4 * (c & 1))) & 0xF);
                const uint8_t h = (uint8_t)((hi[c >> 2] >> (2 * (c & 3))) & 0x3);
                dst[c] = (uint8_t)(l | (uint8_t)(h << 4));
            }
        } break;
        default:
            memset(dst, 0, (size_t)k);
            break;
        }
    }
}

void h3w35_int8_grid(const uint8_t *qdata, int64_t n, int64_t k, int bits, int64_t group,
                     const uint8_t *s_rel, const float *codebook, int cb_levels, int8_t *q8) {
    if (!qdata || !s_rel || !q8 || n <= 0 || k <= 0 || group <= 0 || (k % group) != 0) return;
    const int64_t groups = k / group;
    const float zero = (float)(1 << (bits - 1));
    int bad_cb = 0;

    uint8_t *codes = (uint8_t *)malloc((size_t)k);
    if (!codes) return;

    for (int64_t r = 0; r < n; r++) {
        const uint8_t *row = qdata + r * h3w35_row_bytes(k, bits);
        const uint8_t *srow = s_rel + r * groups;
        h3w35_unpack_codes(row, 1, k, bits, codes);
        for (int64_t g = 0; g < groups; g++) {
            const float s = h3w35_fp8_e4m3(srow[g]);
            const int64_t base = g * group;
            for (int64_t j = 0; j < group; j++) {
                const int code = codes[base + j];
                float v;
                if (codebook) {
                    if (code >= cb_levels) {
                        ++bad_cb;
                        v = 0.0f;
                    } else {
                        v = codebook[code];
                    }
                } else {
                    v = (float)code - zero;
                }
                const float x = v * s;
                long qv = 0;
                if (x == x) qv = lrintf(x); /* NaN cannot come from a finite codebook entry */
                if (qv > 127) qv = 127;
                if (qv < -127) qv = -127;
                q8[r * k + base + j] = (int8_t)qv;
            }
        }
    }
    free(codes);
    if (bad_cb) fprintf(stderr, "W3W5-WARN: %d codes outside the %d-entry codebook\n", bad_cb, cb_levels);
}

void h3w35_dequant(const uint8_t *qdata, int64_t n, int64_t k, int bits, int64_t group,
                   const uint8_t *s_rel, const float *s_channel, const float *codebook,
                   int cb_levels, int convrot, float *out) {
    if (!out || !s_channel) return;
    int8_t *q8 = (int8_t *)malloc((size_t)(n * k));
    if (!q8) return;
    h3w35_int8_grid(qdata, n, k, bits, group, s_rel, codebook, cb_levels, q8);
    for (int64_t r = 0; r < n; r++) {
        const float sc = s_channel[r];
        for (int64_t c = 0; c < k; c++) out[r * k + c] = (float)q8[r * k + c] * sc;
    }
    free(q8);
    if (convrot >= WUBUMM_CONVROT_GROUP && (convrot % WUBUMM_CONVROT_GROUP) == 0)
        wubumm_convrot_rotate_rows(out, n, k);
}

int h3w35_selftest(void) {
    int fails = 0;
    /* fp8 e4m3fn landmarks: 0x38 = 1.0, 0x40 = 2.0, 0xB8 = -1.0, 0x01 = 2^-9 (subnormal) */
    struct {
        uint8_t b;
        float want;
    } fp8[] = {{0x38, 1.0f}, {0x40, 2.0f}, {0xB8, -1.0f}, {0x01, 0.001953125f}, {0x2E, 0.4375f}};
    for (size_t i = 0; i < sizeof(fp8) / sizeof(fp8[0]); i++) {
        const float got = h3w35_fp8_e4m3(fp8[i].b);
        if (!(fabsf(got - fp8[i].want) <= 1e-7f * (fabsf(fp8[i].want) + 1.0f))) {
            fprintf(stderr, "W3W5-SELFTEST: fp8 0x%02X -> %g, want %g\n", fp8[i].b, got, fp8[i].want);
            ++fails;
        }
    }
    /* bits recovery: k=256 -> 3b:96, 4b:128, 5b:160, 6b:192 */
    const struct {
        int bits;
        int64_t cols;
    } geo[] = {{3, 96}, {4, 128}, {5, 160}, {6, 192}};
    for (size_t i = 0; i < sizeof(geo) / sizeof(geo[0]); i++) {
        if (h3w35_bits_from_cols(256, geo[i].cols) != geo[i].bits) {
            fprintf(stderr, "W3W5-SELFTEST: cols %lld did not resolve to %d bits\n",
                    (long long)geo[i].cols, geo[i].bits);
            ++fails;
        }
    }
    /* round-trip a known code pattern through each plane layout */
    for (int bits = 3; bits <= 6; bits++) {
        enum { K = 256 };
        uint8_t q[K], codes[K];
        uint8_t packed[K];
        memset(q, 0, sizeof(q));
        memset(packed, 0, sizeof(packed));
        for (int c = 0; c < K; c++) codes[c] = (uint8_t)((c * 7 + bits) % (1 << bits));
        /* pack exactly as comfy-kitchen's _pack_codes does */
        if (bits == 3) {
            for (int c = 0; c < K; c++) {
                packed[c >> 2] |= (uint8_t)((codes[c] & 0x3) << (2 * (c & 3)));
                packed[K / 4 + (c >> 3)] |= (uint8_t)(((codes[c] >> 2) & 1) << (c & 7));
            }
        } else if (bits == 4) {
            for (int c = 0; c < K; c++) packed[c >> 1] |= (uint8_t)((codes[c] & 0xF) << (4 * (c & 1)));
        } else if (bits == 5) {
            for (int c = 0; c < K; c++) {
                packed[c >> 1] |= (uint8_t)((codes[c] & 0xF) << (4 * (c & 1)));
                packed[K / 2 + (c >> 3)] |= (uint8_t)(((codes[c] >> 4) & 1) << (c & 7));
            }
        } else {
            for (int c = 0; c < K; c++) {
                packed[c >> 1] |= (uint8_t)((codes[c] & 0xF) << (4 * (c & 1)));
                packed[K / 2 + (c >> 2)] |= (uint8_t)(((codes[c] >> 4) & 0x3) << (2 * (c & 3)));
            }
        }
        h3w35_unpack_codes(packed, 1, K, bits, q);
        if (memcmp(q, codes, K) != 0) {
            fprintf(stderr, "W3W5-SELFTEST: %d-bit plane round-trip mismatch\n", bits);
            ++fails;
        }
    }
    printf("W35 SELFTEST: %s (%d failures)\n", fails ? "FAIL" : "PASS", fails);
    return fails;
}
