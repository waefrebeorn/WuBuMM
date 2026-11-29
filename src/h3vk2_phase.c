/* h3vk2_phase.c — see h3vk2_phase.h. Extracted from h3vk2_safetensors_v2.c. */
#include "h3vk2_phase.h"

#include <stdio.h>

#ifdef _WIN32
#include <windows.h>
double h3_now_s(void) {
    LARGE_INTEGER f, c;
    QueryPerformanceFrequency(&f); QueryPerformanceCounter(&c);
    return (double)c.QuadPart / (double)f.QuadPart;
}
#else
#include <time.h>
double h3_now_s(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}
#endif

/* Phase attribution (L218): per-block numbers cannot explain a 21.4 s request, so mark the major
 * boundaries once and print elapsed + cumulative. */
static double g_ph_t0, g_ph_start;

void phase_mark(const char *label) {
    double now = h3_now_s();
    if (g_ph_start == 0.0) { g_ph_start = now; g_ph_t0 = now; }
    fprintf(stderr, "PHASE %-10s %8.1f ms   cum %8.1f ms\n",
            label, (now - g_ph_t0) * 1000.0, (now - g_ph_start) * 1000.0);
    g_ph_t0 = now;
}
