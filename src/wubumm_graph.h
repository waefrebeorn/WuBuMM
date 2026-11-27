/* wubumm_graph.h — Declarative compute graph for H3 blocks.
 *
 * PHILOSOPHY: Declare WHAT to compute, not HOW.
 *
 * The graph engine manages:
 *   - Buffer allocation & lifetime (via hive liveness analysis)
 *   - Memory placement (CPU/GPU — agnostic)
 *   - Execution order (dependency tracking)
 *   - Synchronization (automatic barriers)
 *
 * Same graph code works regardless of where buffers live or how ops are dispatched.
 *
 * Usage:
 *   // Create engine + graph
 *   wubumm_engine_t *eng = wubumm_engine_create();
 *   wubumm_graph_t *g = wubumm_graph_create(eng);
 *
 *   // Declare buffers with lifetimes (birth/death ops)
 *   wubumm_buf_t *x    = wubumm_graph_alloc(g, "x", size, 0, 6);  // live entire block
 *   wubumm_buf_t *adaln = wubumm_graph_alloc(g, "adaln", size, 0, 1);  // op 0-1
 *   wubumm_buf_t *q    = wubumm_graph_alloc(g, "q", size, 1, 2);  // op 1-2
 *   ...
 *
 *   // Declare operations (just ordering + buffer bindings)
 *   wubumm_graph_op(g, "adaln_proj", 0, 1, (wubumm_buf_t*[]){adaln}, 1, (wubumm_buf_t*[]){temb_buf});
 *   wubumm_graph_op(g, "qkv_gemv", 1, 3, (wubumm_buf_t*[]){q,k,v}, 2, (wubumm_buf_t*[]){norm,adaln});
 *   ...
 *
 *   // Execute — engine figures out placement, sync, dispatch
 *   wubumm_graph_execute(g);
 */
#ifndef WUBUMM_GRAPH_H
#define WUBUMM_GRAPH_H

#include "wubumm_revolver.h"
#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct wubumm_graph wubumm_graph_t;

/* Create a graph (uses internal hive for buffer management) */
wubumm_graph_t *wubumm_graph_create(size_t arena_size);

/* Destroy graph */
void wubumm_graph_destroy(wubumm_graph_t *g);

/* Allocate a buffer with given lifetime [birth_op, death_op] */
wubumm_buf_t *wubumm_graph_alloc(wubumm_graph_t *g, const char *name, size_t size, uint16_t birth_op, uint16_t death_op);

/* Get pointer to buffer data */
void *wubumm_graph_data(wubumm_buf_t *buf);

/* Declare an operation.
 * op_id: sequential operation number
 * name: debug label
 * n_outs, outs: number and array of output buffers written
 * n_ins, ins: number and array of input buffers read
 * fn: function to call (CPU backend), NULL for GPU dispatch
 * userdata: passed to fn */
typedef void (*wubumm_op_fn)(void *userdata);

void wubumm_graph_op(wubumm_graph_t *g, const char *name, uint16_t op_id,
                     int n_outs, wubumm_buf_t **outs,
                     int n_ins, wubumm_buf_t **ins,
                     wubumm_op_fn fn, void *userdata);

/* Execute all operations in order */
void wubumm_graph_execute(wubumm_graph_t *g);

/* Print graph layout */
void wubumm_graph_print(wubumm_graph_t *g);

#ifdef __cplusplus
}
#endif

#endif /* WUBUMM_GRAPH_H */
