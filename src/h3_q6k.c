/* h3_q6k.c — see h3_q6k.h. Pure integer bit work for the codes; the only float maths is the
 * per-tile amax and the quantisation divide, both done once per 16 weights. */
#include "h3_q6k.h"
#include "h3vk2_f16.h"   /* f2h: the repo's proven f32 -> binary16 encoder */

#include <math.h>
#include <string.h>

#define NTILE   (H3_Q6K_QK / H3_Q6K_TILE)          /* 16 */
#define QMAX    31                                  /* 6-bit two's complement: -32..31 */
#define NCODE   (H3_Q6K_QK * 6 / 8)                 /* 192 bytes */

/* binary16 -> float, exact for every finite pattern (subnormals via ldexpf, which is exact here
 * because the mantissa is an integer below 2^10). Kept local: the repo has f2h but no h2f, and a
 * second divergent copy of this conversion is exactly the class of bug the register-stacking
 * doctrine exists to prevent. */
static float h2f(uint16_t h) {
    int s = (h >> 15) & 1, e = (h >> 10) & 0x1F, m = h & 0x3FF;
    float v;
    if (e == 0)      v = ldexpf((float)m, -24);                       /* zero + subnormal */
    else if (e == 31) v = m ? NAN : INFINITY;
    else              v = ldexpf(1.0f + (float)m / 1024.0f, e - 15);
    return s ? -v : v;
}

static void put6(uint8_t *buf, int idx, int v6) {
    unsigned bit = (unsigned)idx * 6u;
    uint32_t val = (uint32_t)(v6 & 0x3F);
    for (int i = 0; i < 6; i++) {
        unsigned b = bit + (unsigned)i;
        if ((val >> i) & 1u) buf[b >> 3] |= (uint8_t)(1u << (b & 7));
        else                 buf[b >> 3] &= (uint8_t)~(1u << (b & 7));
    }
}

static int get6(const uint8_t *buf, int idx) {
    unsigned bit = (unsigned)idx * 6u;
    uint32_t val = 0;
    for (int i = 0; i < 6; i++) {
        unsigned b = bit + (unsigned)i;
        if ((buf[b >> 3] >> (b & 7)) & 1u) val |= (1u << i);
    }
    /* sign-extend from 6 bits */
    return (val & 0x20u) ? (int)val - 64 : (int)val;
}

void h3_q6k_pack_block(const float *x, uint8_t out[H3_Q6K_BYTES]) {
    float tile_scale[NTILE];
    float dsuper = 0.0f;

    for (int t = 0; t < NTILE; t++) {
        float amax = 0.0f;
        for (int i = 0; i < H3_Q6K_TILE; i++) {
            float a = fabsf(x[t * H3_Q6K_TILE + i]);
            if (a > amax) amax = a;
        }
        tile_scale[t] = amax / (float)QMAX;
        if (tile_scale[t] > dsuper) dsuper = tile_scale[t];
    }
    /* the super-scale is stored as f16, so quantise the tile scales against the ROUNDED value:
     * comparing them to the unrounded one would make pack/unpack disagree by one step. */
    dsuper = dsuper > 0.0f ? dsuper / 127.0f : 0.0f;
    uint16_t dh = f2h(dsuper);
    float d = h2f(dh);
    out[0] = (uint8_t)(dh & 0xFF);
    out[1] = (uint8_t)(dh >> 8);

    int8_t *scales = (int8_t *)(out + 2);
    uint8_t codes[NCODE];
    memset(codes, 0, sizeof codes);

    for (int t = 0; t < NTILE; t++) {
        int sq = 0;
        if (d > 0.0f) {
            sq = (int)lrintf(tile_scale[t] / d);
            if (sq > 127) sq = 127;
            if (sq < -127) sq = -127;
        }
        scales[t] = (int8_t)sq;
        float step = (float)sq * d;
        for (int i = 0; i < H3_Q6K_TILE; i++) {
            int q = 0;
            if (step != 0.0f) {
                q = (int)lrintf(x[t * H3_Q6K_TILE + i] / step);
                if (q > QMAX) q = QMAX;
                if (q < -QMAX - 1) q = -QMAX - 1;
            }
            put6(codes, t * H3_Q6K_TILE + i, q);
        }
    }
    memcpy(out + 2 + NTILE, codes, NCODE);
}

void h3_q6k_unpack_block(const uint8_t in[H3_Q6K_BYTES], float out[H3_Q6K_QK]) {
    uint16_t dh = (uint16_t)(in[0] | ((uint16_t)in[1] << 8));
    float d = h2f(dh);
    const int8_t *scales = (const int8_t *)(in + 2);
    const uint8_t *codes = in + 2 + NTILE;
    for (int t = 0; t < NTILE; t++) {
        float step = (float)scales[t] * d;
        for (int i = 0; i < H3_Q6K_TILE; i++)
            out[t * H3_Q6K_TILE + i] = (float)get6(codes, t * H3_Q6K_TILE + i) * step;
    }
}

size_t h3_q6k_packed_bytes(size_t n_elems) {
    return (n_elems / H3_Q6K_QK) * (size_t)H3_Q6K_BYTES;
}

void h3_q6k_pack(const float *x, size_t n, uint8_t *out) {
    for (size_t b = 0; b + H3_Q6K_QK <= n; b += H3_Q6K_QK)
        h3_q6k_pack_block(x + b, out + h3_q6k_packed_bytes(b));
}

void h3_q6k_unpack(const uint8_t *in, size_t n, float *out) {
    for (size_t b = 0; b + H3_Q6K_QK <= n; b += H3_Q6K_QK)
        h3_q6k_unpack_block(in + h3_q6k_packed_bytes(b), out + b);
}
