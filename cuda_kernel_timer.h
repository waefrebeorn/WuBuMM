#ifndef CUDA_KERNEL_TIMER_H
#define CUDA_KERNEL_TIMER_H

/* Per-kernel device timing for the CUDA interop path (H3_KERNEL_TIMING=1).
 *
 * Why this exists: the engine's existing "CUDA_INTEROP: attn call X ms" measures HOST-side submit
 * time between two launches, and "ATTN-SYNC: cuda_span" brackets BOTH the qknorm and attention
 * kernels together. Logs show drains of 0.04 ms but a cuda_span of 61 ms around a 31 ms host-side
 * "attn call", so with the old instrumentation it is impossible to say which kernel owns the
 * time. This records CUDA events immediately around a single launch, which is the only honest way
 * to attribute it.
 *
 * IMPORTANT: end() synchronises, so enabling this SERIALISES the stream and changes the very
 * overlap being measured. It is a probe, not a performance mode - never quote a wall-clock from a
 * run with it on.
 */
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

namespace h3kt {

inline int on(void) {
    static int v = -1;
    if (v < 0) v = getenv("H3_KERNEL_TIMING") ? 1 : 0;
    return v;
}

inline cudaEvent_t ev_a(void) {
    static cudaEvent_t e = 0;
    if (!e) cudaEventCreate(&e);
    return e;
}
inline cudaEvent_t ev_b(void) {
    static cudaEvent_t e = 0;
    if (!e) cudaEventCreate(&e);
    return e;
}

inline void begin(void) {
    if (on()) cudaEventRecord(ev_a(), 0);
}

inline void end(const char *name) {
    if (!on()) return;
    cudaEventRecord(ev_b(), 0);
    cudaEventSynchronize(ev_b());
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, ev_a(), ev_b());
    fprintf(stderr, "KERNEL %s %.3f ms\n", name, ms);
}

}  /* namespace h3kt */

#define H3KT_BEGIN() h3kt::begin()
#define H3KT_END(name) h3kt::end(name)

#endif /* CUDA_KERNEL_TIMER_H */
