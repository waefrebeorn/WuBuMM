#include <stdio.h>
#include <math.h>

static unsigned int _gauss_seed;
static unsigned int _gauss_next(void) {
    _gauss_seed = _gauss_seed * 1103515245u + 12345u;
    return (_gauss_seed >> 16) & 0x7FFF;
}
static float gauss_rand(void) {
    float u1, u2;
    do { u1 = (float)_gauss_next() / 32768.0f; } while (u1 <= 0.0001f);
    u2 = (float)_gauss_next() / 32768.0f;
    return sqrtf(-2.0f * logf(u1)) * cosf(2.0f * 3.14159265f * u2);
}

int main() {
    _gauss_seed = 42;
    for (int i = 0; i < 10; i++) {
        printf("%.6f\n", gauss_rand() * 14.6f);
    }
    return 0;
}
