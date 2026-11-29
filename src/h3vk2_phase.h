/* h3vk2_phase.h — monotonic clock + phase attribution for the H3 DiT pipeline.
 *
 * Extracted from h3vk2_safetensors_v2.c (4,015-line monolith) on 2026-11-29.
 * Self-contained: no project headers, no GPU state. The instrumentation must never
 * touch compute state, so the only storage is a file-local timestamp pair.
 */
#ifndef H3VK2_PHASE_H
#define H3VK2_PHASE_H

/* Seconds from a monotonic clock (QPC on Windows, CLOCK_MONOTONIC elsewhere). */
double h3_now_s(void);

/* Print "PHASE <label> <delta> ms cum <total> ms" to stderr. First call starts the clock. */
void phase_mark(const char *label);

#endif /* H3VK2_PHASE_H */
