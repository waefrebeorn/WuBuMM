/* h3vk2_f16.c — see h3vk2_f16.h. Extracted from h3vk2_safetensors_v2.c. */
#include "h3vk2_f16.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

uint16_t f2h(float f) {
    uint32_t x; memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t man = x & 0x7FFFFFu;
    if (((x >> 23) & 0xFFu) == 0xFFu) return (uint16_t)(sign | 0x7C00u);
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        man |= 0x800000u;
        return (uint16_t)(sign | (man >> (14 - exp)));
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    man += 0x1000u;
    if (man & 0x800000u) { man = 0u; exp++; if (exp >= 31) return (uint16_t)(sign | 0x7C00u); }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (man >> 13));
}

uint16_t *sim_i8_roundtrip_f16(const uint16_t *w, int rows, int cols) {
    uint16_t *out = (uint16_t *)malloc((size_t)rows * cols * sizeof(uint16_t));
    if (!out) return NULL;
    for (int r = 0; r < rows; r++) {
        const uint16_t *wr = w + (size_t)r * cols;
        uint16_t *orow = out + (size_t)r * cols;
        float mx = 0.0f;
        for (int c = 0; c < cols; c++) {
            uint32_t u = wr[c];
            int sg = (u >> 15) & 1, ex = (u >> 10) & 0x1F, mn = u & 0x3FF;
            float v;
            if (ex == 0) v = (mn / 1024.0f) * ldexpf(1.0f, -14);
            else if (ex == 31) v = 0.0f;
            else v = (1.0f + mn / 1024.0f) * ldexpf(1.0f, (int)ex - 15);
            if (sg) v = -v;
            if (fabsf(v) > mx) mx = fabsf(v);
        }
        const float scale = (mx > 0.0f) ? mx / 127.0f : 1.0f;
        for (int c = 0; c < cols; c++) {
            uint32_t u = wr[c];
            int sg = (u >> 15) & 1, ex = (u >> 10) & 0x1F, mn = u & 0x3FF;
            float v;
            if (ex == 0) v = (mn / 1024.0f) * ldexpf(1.0f, -14);
            else if (ex == 31) v = 0.0f;
            else v = (1.0f + mn / 1024.0f) * ldexpf(1.0f, (int)ex - 15);
            if (sg) v = -v;
            float q = rintf(v / scale);
            if (q > 127.0f) q = 127.0f;
            if (q < -127.0f) q = -127.0f;
            orow[c] = f2h(q * scale);   /* same rounding the GPU dequant_i8_f16 performs */
        }
    }
    return out;
}
