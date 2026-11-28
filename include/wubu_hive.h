/* wubu_hive.h — ring FIFO of per-block weight slots over one arena.
 *
 * Derived from the NV64 Ring Buffer design (wubuwizard, "CPU/GPU tandem pipeline using ring
 * buffer for continuous compute"). See docs/HIVE_RING_FIFO.md.
 *
 * Why this exists: the block loop used to give every per-block weight tensor its own buffer and
 * its own parity expression, so four buffers each decided independently which half of VRAM they
 * meant. The GPU-widen path and the GEMM disagreed and produced a deterministic wrong latent
 * that did not change across three different fixes. Here the slot is chosen ONCE per block and
 * every tensor address inside it is a constant, so two code paths cannot disagree.
 *
 * This module is pure C11 with no Vulkan dependency: it computes slot geometry and ring state.
 * The caller owns the VkBuffer and adds wubu_hive_base() to its intra-slot offsets.
 */
#ifndef WUBU_HIVE_H
#define WUBU_HIVE_H

#include <stddef.h>

typedef struct wubu_hive wubu_hive_t;   /* opaque */

/* Element offsets of each tensor INSIDE one slot, plus the slot's total element count. */
typedef struct {
    size_t qkv, out, fc1_gate, fc1_up, fc2;
    size_t slot_elems;
} wubu_hive_layout_t;

/* Build the intra-slot layout for the H3 geometry. Returns 0 on success.
 * All values are in ELEMENTS of the element type the caller stores (uint16_t for f16 weights). */
int wubu_hive_layout_h3(wubu_hive_layout_t *out,
                        size_t IH, size_t H, size_t FD);

/* slots >= 1. slots == 1 reproduces single-buffer behaviour exactly, which is the gate that
 * proves the layout is right before any overlap is measured. */
wubu_hive_t *wubu_hive_create(int slots, const wubu_hive_layout_t *lay);
void         wubu_hive_destroy(wubu_hive_t *h);

int    wubu_hive_slots(const wubu_hive_t *h);
size_t wubu_hive_slot_elems(const wubu_hive_t *h);   /* per-slot element count */
size_t wubu_hive_total_elems(const wubu_hive_t *h);  /* slots * slot_elems */

/* Slot index for a monotonically increasing block instance. Call it ONCE per block and pass the
 * result down; never recompute it from a block index inside a helper, which is how the physical
 * vs logical index mix-up happened (docs/LEDGER.md L165). */
int wubu_hive_slot_for(const wubu_hive_t *h, unsigned long long block_instance);

/* Element base of a slot: add this to an intra-slot offset to address the buffer. */
size_t wubu_hive_base(const wubu_hive_t *h, int slot);

/* Reuse guard. A slot is in use from the moment its block is scheduled until the caller reports
 * that block complete. Returns 1 if the slot may be written, 0 if it is still occupied. */
int  wubu_hive_slot_ready(const wubu_hive_t *h, unsigned long long block_instance);
int  wubu_hive_mark_done(wubu_hive_t *h, unsigned long long block_instance);

/* Self-contained checks: layout non-overlap and total, ring cycling, reuse refusal. 0 = pass. */
int wubu_hive_selftest(void);

#endif /* WUBU_HIVE_H */
