#include <stdio.h>
#include <stdint.h>
#include <math.h>
#include <string.h>
#include <stdlib.h>

static inline float f16_to_f32(uint16_t bits) {
    uint32_t sign = bits >> 15;
    uint32_t exp = (bits >> 10) & 0x1F;
    uint32_t mant = bits & 0x3FF;
    float w;
    if (exp == 0) w = (float)mant / 1024.0f * 6.1e-5f;
    else if (exp == 31) w = mant ? NAN : (sign ? -1e30f : 1e30f);
    else w = (float)(mant + 1024) / 1024.0f * powf(2.0f, (float)(exp - 15));
    return sign ? -w : w;
}

int main() {
    uint16_t test_vals[] = {0x0000, 0x3C00, 0xBC00, 0x7C00, 0xFC00, 0x0400, 0x8400};
    for (int i = 0; i < 7; i++) {
        float v = f16_to_f32(test_vals[i]);
        printf("  0x%04X -> %f\n", test_vals[i], v);
    }
    
    FILE *f = fopen("build/h3_conditioning_weights/fc1.bias", "rb");
    if (!f) { printf("Cannot open\n"); return 1; }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint16_t *buf = malloc(sz);
    fread(buf, 1, sz, f);
    fclose(f);
    
    int n = sz / 2;
    int inf_count = 0, nan_count = 0;
    for (int i = 0; i < n; i++) {
        float v = f16_to_f32(buf[i]);
        if (isinf(v)) inf_count++;
        if (isnan(v)) nan_count++;
    }
    printf("fc1.bias: %d values, inf=%d, nan=%d\n", n, inf_count, nan_count);
    
    for (int i = 0; i < 10; i++) {
        printf("  [%d] 0x%04X -> %f\n", i, buf[i], f16_to_f32(buf[i]));
    }
    
    free(buf);
    return 0;
}
