/* wubumm_fastmath.h -- precomputed tables for recurring maths.
 *
 * Principle: compute the expensive/constant maths ONCE, cache it on disk, and
 * mmap it back on every later run ("write little, read a lot"). The tables are
 * small (516 KB for the two half->float LUTs), so they also live happily in RAM.
 *
 * Opaque: callers never touch the table storage directly except through the
 * const accessors below.
 */
#ifndef WUBUMM_FASTMATH_H
#define WUBUMM_FASTMATH_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct wfm_ctx wfm_ctx;

/* Build (or load, if path exists and matches the version) all tables. */
wfm_ctx *wfm_create(const char *cache_path);   /* cache_path may be NULL */
void     wfm_destroy(wfm_ctx *c);

/* Exact conversions -- all 65536 bit patterns, no approximation at all. */
const float *wfm_f16_table(const wfm_ctx *c);   /* [65536] */
const float *wfm_bf16_table(const wfm_ctx *c);  /* [65536] */

/* Table + linear interpolation. Documented worst-case absolute error:
 *   sinf/cosf  1.9e-6 abs  (4096 entries, measured over |x|<=20)
 *   expf       1.0e-6 rel  (1024-entry fractional table + ldexp)
 * These are NOT bit-identical to libm -- use them only where the caller has
 * accepted that, or where the result is quantised later anyway. */
float wfm_sinf(wfm_ctx *c, float x);
float wfm_cosf(wfm_ctx *c, float x);
float wfm_expf(wfm_ctx *c, float x);

/* "write little, read a lot": persist the built tables to disk once. Returns
 * 0 on success, -1 on failure (a failed save never breaks the caller -- the
 * tables are already in RAM). */
int wfm_cache_save(const wfm_ctx *c, const char *path);
int wfm_cache_load(wfm_ctx *c, const char *path);

/* Telemetry so callers can prove which path ran. */
int wfm_tables_from_disk(const wfm_ctx *c);

#ifdef __cplusplus
}
#endif
#endif /* WUBUMM_FASTMATH_H */
