/* wubumm_revolver.h — Automatic buffer lifecycle management for compute graphs.
 *
 * "Revolver" = rotates through ops, automatically detecting buffer conflicts.
 * "Hive" = shared scratch arena where buffers are allocated and recycled.
 *
 * Usage:
 *   wubumm_hive_t *hive = wubumm_hive_create(1024*1024*1024);  // 1GB arena
 *
 *   // Declare buffer needs (size, lifetime = which ops use it)
 *   wubumm_buf_t *q = wubumm_hive_alloc(hive, "q", tokens*IH*sizeof(float), 0, 3);  // live for ops 0-3
 *   wubumm_buf_t *up = wubumm_hive_alloc(hive, "up", FD*sizeof(float), 1, 2);  // live for op 1 only
 *   wubumm_buf_t *ffn_res = wubumm_hive_alloc(hive, "ffn_res", tokens*H*sizeof(float), 2, 4);  // live ops 2-4
 *
 *   // Hive automatically detects that 'up' (op 1) doesn't overlap with 'ffn_res' (ops 2-4)
 *   // and can reuse the same memory region
 *
 *   wubumm_hive_destroy(hive);
 */
#ifndef WUBUMM_REVOLVER_H
#define WUBUMM_REVOLVER_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct wubumm_hive wubumm_hive_t;
typedef struct wubumm_buf wubumm_buf_t;

/* Create a hive (scratch arena) with given total size */
wubumm_hive_t *wubumm_hive_create(size_t total_size);

/* Destroy hive and all buffers */
void wubumm_hive_destroy(wubumm_hive_t *hive);

/* Reset hive for reuse (clear all buffer registrations, keep memory) */
void wubumm_hive_reset(wubumm_hive_t *hive);

/* Allocate a buffer in the hive.
 * name: debug label
 * size: bytes needed
 * birth_op: first operation that uses this buffer
 * death_op: last operation that uses this buffer (inclusive)
 *
 * The hive tracks liveness and ensures no two buffers with overlapping
 * lifetimes share the same memory region.
 */
wubumm_buf_t *wubumm_hive_alloc(wubumm_hive_t *hive, const char *name, size_t size, int birth_op, int death_op);

/* Get pointer to buffer data */
void *wubumm_hive_data(wubumm_buf_t *buf);

/* Get buffer size */
size_t wubumm_hive_size(wubumm_buf_t *buf);

/* Print hive layout (for debugging) */
void wubumm_hive_print(wubumm_hive_t *hive);

#ifdef __cplusplus
}
#endif

#endif /* WUBUMM_REVOLVER_H */
