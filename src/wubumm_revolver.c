/* wubumm_revolver.c — Hive-based buffer lifecycle management.
 *
 * The hive tracks which buffers are "alive" at each operation.
 * Buffers with non-overlapping lifetimes share memory (like a register allocator).
 * This eliminates manual scratch layout and prevents buffer overlap bugs.
 */
#include "wubumm_revolver.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

#define MAX_BUFS 640

struct wubumm_buf {
    char name[64];
    size_t size;
    int birth_op;
    int death_op;
    size_t offset;  /* offset within hive memory */
    void *ptr;      /* pointer to actual memory */
};

struct wubumm_hive {
    void *memory;       /* contiguous allocation */
    size_t total_size;  /* total arena size */
    size_t used_size;   /* high-water mark */
    wubumm_buf_t bufs[MAX_BUFS];
    int n_bufs;
};

wubumm_hive_t *wubumm_hive_create(size_t total_size) {
    wubumm_hive_t *h = (wubumm_hive_t*)calloc(1, sizeof(*h));
    h->memory = malloc(total_size);
    h->total_size = total_size;
    h->used_size = 0;
    h->n_bufs = 0;
    if (!h->memory) { free(h); return NULL; }
    return h;
}

void wubumm_hive_destroy(wubumm_hive_t *h) {
    if (!h) return;
    free(h->memory);
    free(h);
}

void wubumm_hive_reset(wubumm_hive_t *h) {
    if (!h) return;
    h->n_bufs = 0;
    h->used_size = 0;
    /* Memory is reused — no need to zero it since all buffers are fully written on each use */
}

wubumm_buf_t *wubumm_hive_alloc(wubumm_hive_t *h, const char *name, size_t size, int birth_op, int death_op) {
    if (!h || h->n_bufs >= MAX_BUFS) return NULL;
    
    /* Align to 64 bytes (cache line) */
    size_t align = 64;
    size_t aligned_size = (size + align - 1) & ~(align - 1);
    
    /* Find the highest offset used by any buffer that overlaps our lifetime */
    size_t my_offset = 0;
    for (int i = 0; i < h->n_bufs; i++) {
        wubumm_buf_t *other = &h->bufs[i];
        /* Check if lifetimes overlap */
        if (birth_op <= other->death_op && death_op >= other->birth_op) {
            /* They overlap — we must be placed after this buffer */
            size_t other_end = other->offset + other->size;
            if (other_end > my_offset) {
                my_offset = other_end;
            }
        }
    }
    
    /* Check if we fit */
    if (my_offset + aligned_size > h->total_size) {
        fprintf(stderr, "HIVE OUT OF MEMORY: need %zu bytes for '%s' (ops %d-%d), "
                "but only %zu available at offset %zu\n",
                aligned_size, name, birth_op, death_op, h->total_size - my_offset, my_offset);
        return NULL;
    }
    
    /* Register the buffer */
    wubumm_buf_t *b = &h->bufs[h->n_bufs++];
    strncpy(b->name, name, 63);
    b->name[63] = 0;
    b->size = aligned_size;
    b->birth_op = birth_op;
    b->death_op = death_op;
    b->offset = my_offset;
    b->ptr = (char*)h->memory + my_offset;
    
    /* Update high-water mark */
    size_t end = my_offset + aligned_size;
    if (end > h->used_size) h->used_size = end;
    
    return b;
}

void *wubumm_hive_data(wubumm_buf_t *buf) {
    return buf ? buf->ptr : NULL;
}

size_t wubumm_hive_size(wubumm_buf_t *buf) {
    return buf ? buf->size : 0;
}

void wubumm_hive_print(wubumm_hive_t *h) {
    if (!h) return;
    printf("=== Hive Layout (used %zu / %zu bytes) ===\n", h->used_size, h->total_size);
    for (int i = 0; i < h->n_bufs; i++) {
        wubumm_buf_t *b = &h->bufs[i];
        printf("  [%04d-%04d] %12s: offset=%6zu size=%6zu\n",
               b->birth_op, b->death_op, b->name, b->offset, b->size);
    }
}
