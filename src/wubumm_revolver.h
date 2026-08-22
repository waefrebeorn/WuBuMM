/*
 * wubumm_revolver.h — WuBuMM "Revolver": standardized self-diagnostic verifier.
 *
 * This is the cure for the ad-hoc debug-binary sprawl. Instead of hand-writing a
 * new static-linked `dbg_*` / `probe_*` executable every time we hit a silent
 * bug (BF16 shader zero-read that falsely PASSES, FMA-NaN, column-major stride,
 * q-loop bound, sign-flip), EVERY kernel funnels through ONE harness that
 * auto-detects the recurring bug classes:
 *
 *   1. NaN / Inf           (FMA state corruption, div-by-zero)
 *   2. all-zero output     (dead kernel / BF16 zero-read -> false PASS)
 *   3. collapsed variance  (silent failure, "looks fine" but is dead)
 *   4. differential error  (vs a known-correct SCALAR reference: stride,
 *                           loop bound, sign, packing mistakes)
 *   5. BF16 round-trip     (f32<->bf16 loss, weights not all-zero)
 *
 * A kernel test calls wrev_begin(), runs wrev_check()/wrev_autodetect(), then
 * wrev_finish() which returns 1 if ANYTHING failed — so the build gate can fail
 * loud instead of shipping a silent wrong result.
 *
 * Self-contained C11, zero deps. Opaque counters (no file-scope static state
 * leaking into test binaries on purpose).
 */
#ifndef WUBUMM_REVOLVER_H
#define WUBUMM_REVOLVER_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Begin a named suite (resets the running tally). */
void wrev_begin(const char *suite);

/* Tally a single assertion. cond != 0 => PASS, else FAIL (with name). */
void wrev_check(int cond, const char *name);

/* Indented printf passthrough for context lines. */
void wrev_info(const char *fmt, ...);

/* --- scalar statistics helpers (reused by every kernel test) --- */

int   wrev_is_finite(const float *a, long n);
int   wrev_all_zero(const float *a, long n);
/* low variance relative to magnitude => collapsed/dead output */
int   wrev_collapsed(const float *a, long n, float rel_var_thresh);
float wrev_maxabs(const float *a, const float *b, long n);
float wrev_rms(const float *a, const float *b, long n);
float wrev_mean_abs(const float *a, long n);
float wrev_self_maxabs(const float *a, long n);

/* Run the STANDARD auto-detect battery on an array and print it.
 * Returns 0 if clean (finite, not all-zero, not collapsed), 1 otherwise.
 * diff_tol is the max-abs allowed if `ref` is non-NULL (differential mode). */
int wrev_autodetect(const char *label, const float *a, long n,
                    float diff_tol, const float *ref);

void wrev_print_array(const float *a, long n, int max);

/* Finish: prints summary, returns 1 if any check failed (gate fails). */
int wrev_finish(void);

#ifdef __cplusplus
}
#endif
#endif /* WUBUMM_REVOLVER_H */
