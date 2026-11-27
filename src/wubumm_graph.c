/* wubumm_graph.c — Declarative compute graph implementation.
 *
 * CPU backend: operations are executed eagerly in order.
 * GPU/Vulkan backend: operations recorded into command buffer, submitted at execute().
 *
 * The graph wraps a hive for liveness-based buffer allocation.
 */
#include "wubumm_graph.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

#define MAX_OPS 32

typedef struct {
    char name[64];
    uint16_t op_id;
    int n_outs, n_ins;
    wubumm_buf_t **outs;
    wubumm_buf_t **ins;
    wubumm_op_fn fn;
    void *userdata;
} graph_op_t;

struct wubumm_graph {
    wubumm_hive_t *hive;
    graph_op_t ops[MAX_OPS];
    int n_ops;
};

wubumm_graph_t *wubumm_graph_create(size_t arena_size) {
    wubumm_graph_t *g = (wubumm_graph_t*)calloc(1, sizeof(*g));
    g->hive = wubumm_hive_create(arena_size);
    return g;
}

void wubumm_graph_destroy(wubumm_graph_t *g) {
    if (!g) return;
    for (int i = 0; i < g->n_ops; i++) {
        free(g->ops[i].outs);
        free(g->ops[i].ins);
    }
    wubumm_hive_destroy(g->hive);
    free(g);
}

wubumm_buf_t *wubumm_graph_alloc(wubumm_graph_t *g, const char *name, size_t size, uint16_t birth_op, uint16_t death_op) {
    return wubumm_hive_alloc(g->hive, name, size, birth_op, death_op);
}

void *wubumm_graph_data(wubumm_buf_t *buf) {
    return wubumm_hive_data(buf);
}

void wubumm_graph_op(wubumm_graph_t *g, const char *name, uint16_t op_id,
                     int n_outs, wubumm_buf_t **outs,
                     int n_ins, wubumm_buf_t **ins,
                     wubumm_op_fn fn, void *userdata) {
    if (!g || g->n_ops >= MAX_OPS) return;
    graph_op_t *op = &g->ops[g->n_ops++];
    strncpy(op->name, name, 63);
    op->name[63] = 0;
    op->op_id = op_id;
    op->n_outs = n_outs;
    op->n_ins = n_ins;
    op->outs = (wubumm_buf_t**)calloc(n_outs, sizeof(wubumm_buf_t*));
    op->ins = (wubumm_buf_t**)calloc(n_ins, sizeof(wubumm_buf_t*));
    for (int i = 0; i < n_outs; i++) op->outs[i] = outs[i];
    for (int i = 0; i < n_ins; i++) op->ins[i] = ins[i];
    op->fn = fn;
    op->userdata = userdata;
}

void wubumm_graph_execute(wubumm_graph_t *g) {
    if (!g) return;
    /* CPU backend: execute operations in order, calling each function */
    for (int i = 0; i < g->n_ops; i++) {
        graph_op_t *op = &g->ops[i];
        if (op->fn) op->fn(op->userdata);
    }
}

void wubumm_graph_print(wubumm_graph_t *g) {
    if (!g) return;
    printf("=== Graph (%d ops) ===\n", g->n_ops);
    for (int i = 0; i < g->n_ops; i++) {
        graph_op_t *op = &g->ops[i];
        printf("  [%02d] %s: outs=%d ins=%d\n", op->op_id, op->name, op->n_outs, op->n_ins);
    }
    wubumm_hive_print(g->hive);
}
