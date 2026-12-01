/* h3vk2_f16.c — see h3vk2_f16.h. Extracted from h3vk2_safetensors_v2.c. */
#include "h3vk2_f16.h"
#include "wubu_f16_bits_compat.h"  /* MSVC shim for __builtin_clz; must precede the vendored header */
#include "wubu_f16_bits.h"   /* one owner for f16<->f32 bit work (waefrebeorn/wubu-f16-bits) */

#include <math.h>
#include <stdlib.h>
#include <string.h>

uint16_t f2h(float f) {
    uint32_t x; memcpy(&x, &f, 4);
    /* Delegate to the proven implementation: round-to-nearest-EVEN, overflow saturates to inf.
     * The previous hand-rolled version rounded half-away (man += 0x1000) and disagreed with
     * wubu_f16_bits_from_f32 on exact midpoints -- i.e. the CPU simulator and the reference
     * disagreed about the same cast, which is exactly what the one-owner header exists to stop. */
    return wubu_f16_bits_from_f32(x);
}

uint16_t *sim_i8_roundtrip_f16(const uint16_t *w, int rows, int cols) {
    uint16_t *out = (uint16_t *)malloc((size_t)rows * cols * sizeof(uint16_t));
    if (!out) return NULL;
    for (int r = 0; r < rows; r++) {
        const uint16_t *wr = w + (size_t)r * cols;
        uint16_t *orow = out + (size_t)r * cols;
        float mx = 0.0f;
        for (int c = 0; c < cols; c++) {
            /* one owner: same decode the rest of the tree uses (was a hand-rolled copy) */
            float v = wubu_f16_to_f32(wr[c]);
            if (!isfinite(v)) v = 0.0f;   /* inf/NaN had no representation in the i8 simulator */
            if (fabsf(v) > mx) mx = fabsf(v);
        }
        const float scale = (mx > 0.0f) ? mx / 127.0f : 1.0f;
        for (int c = 0; c < cols; c++) {
            /* one owner: same decode the rest of the tree uses (was a hand-rolled copy) */
            float v = wubu_f16_to_f32(wr[c]);
            if (!isfinite(v)) v = 0.0f;   /* inf/NaN had no representation in the i8 simulator */
            float q = rintf(v / scale);
            if (q > 127.0f) q = 127.0f;
            if (q < -127.0f) q = -127.0f;
            orow[c] = f2h(q * scale);   /* same rounding the GPU dequant_i8_f16 performs */
        }
    }
    return out;
}
