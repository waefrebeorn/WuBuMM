/*
 * wubumm_nf4.c — NF4 (Normal Float 4) dequantization for WuBuMM.
 *
 * Self-contained C11. 16 NF4 levels are the inverse CDF of the standard
 * normal distribution evaluated at (2j+1)/32 for j=0..15 — the exact same
 * values used by bitsandbytes 'nf4' quantization.
 *
 * Ripped from wubuwizard (wubu_dequant_nf4) into the WuBuMM native path.
 */
#include "wubumm_nf4.h"

/* ── NF4 inverse-CDF levels (16 entries) ──────────────────────────────
 * Computed as Φ^{-1}((2j+1)/32) for j=0..15.
 * Cross-checked against scipy.stats.norm.ppf((arange(16)+0.5)/16).
 */
static const float nf4_levels[16] = {
    -2.716777f,  // j=0:  Φ^{-1}(0.5/16)
    -2.326348f,  // j=1:  Φ^{-1}(1.5/16)
    -2.021329f,  // j=2:  Φ^{-1}(2.5/16)
    -1.750686f,  // j=3:  Φ^{-1}(3.5/16)
    -1.513346f,  // j=4:  Φ^{-1}(4.5/16)
    -1.302350f,  // j=5:  Φ^{-1}(5.5/16)
    -1.115163f,  // j=6:  Φ^{-1}(6.5/16)
    -0.947420f,  // j=7:  Φ^{-1}(7.5/16)
    -0.795728f,  // j=8:  Φ^{-1}(8.5/16)
    -0.657596f,  // j=9:  Φ^{-1}(9.5/16)
    -0.531329f,  // j=10: Φ^{-1}(10.5/16)
    -0.415593f,  // j=11: Φ^{-1}(11.5/16)
    -0.309225f,  // j=12: Φ^{-1}(12.5/16)
    -0.211034f,  // j=13: Φ^{-1}(13.5/16)
    -0.120077f,  // j=14: Φ^{-1}(14.5/16)
    -0.034988f,  // j=15: Φ^{-1}(15.5/16)
};

void wubumm_nf4_dequantize_row(const unsigned char *src, float *out,
                               float scale, long n) {
    for (long i = 0; i < n; i++) {
        unsigned char byte = src[i >> 1];  /* 2 codes per byte */
        unsigned char code = (i & 1) ? (byte & 0x0F) : ((byte >> 4) & 0x0F);
        out[i] = nf4_levels[code] * scale;
    }
}

long wubumm_nf4_row_bytes(long n) {
    return (n + 1) / 2;
}
