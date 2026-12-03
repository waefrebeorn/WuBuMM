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

/* Register packing: the element width IS the memory accounting. A 32-bit word holds
 * 32/bits elements, so the same logical tensor occupies 1/2/4/8 words per element for
 * f32/f16/i8/i4 — that is how the hive knows, before allocating, whether a slot set fits.
 * Counts per word: f32 = 1, f16 = 2, i8 = 4, i4 = 8. Never round an element count down:
 * a partial word is still a word. */
typedef enum {
    WUBU_PACK_F32 = 32,
    WUBU_PACK_F16 = 16,
    WUBU_PACK_I8  = 8,
    WUBU_PACK_I4  = 4
} wubu_pack_t;

size_t wubu_pack_elems_per_word(wubu_pack_t fmt);            /* 1 / 2 / 4 / 8 */
size_t wubu_pack_bytes(size_t elems, wubu_pack_t fmt);       /* word-rounded bytes */
size_t wubu_hive_bytes(const wubu_hive_t *h, wubu_pack_t fmt);/* slots * slot_elems, packed */
/* Largest slot count that fits in `budget_bytes` at that format (0 if not even one fits). */
int    wubu_hive_slots_that_fit(size_t budget_bytes, const wubu_hive_layout_t *lay,
                                wubu_pack_t fmt);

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

/* ---------------------------------------------------------------------------------------------
 * HIVE ARENA + RINGS — the same pattern applied to every other transient buffer.
 *
 * The weight slots above are one ring. The engine also churns staging regions, activations and
 * scratch each block, each currently its own VkBuffer with its own padding. A hive arena carves
 * all of them out of ONE allocation with real alignment, so:
 *   - alignment is done in one place instead of per-call site,
 *   - bloat disappears because a bump allocator only pads to the alignment actually requested,
 *   - a ring is just equally spaced slices of the arena, so the CPU staging ring and the GPU
 *     weight ring can advance in lockstep ("tandem dancing") with no per-buffer bookkeeping.
 *
 * All offsets are byte offsets into the caller's single buffer.
 * ------------------------------------------------------------------------------------------- */

typedef struct wubu_arena wubu_arena_t;   /* opaque */

/* align = the device's minStorageBufferOffsetAlignment (or 1 if unconstrained). */
wubu_arena_t *wubu_arena_create(size_t bytes, size_t align);
void          wubu_arena_destroy(wubu_arena_t *a);
void          wubu_arena_reset(wubu_arena_t *a);
size_t        wubu_arena_cap(const wubu_arena_t *a);
size_t        wubu_arena_used(const wubu_arena_t *a);
size_t        wubu_arena_high_water(const wubu_arena_t *a);   /* peak used, for sizing the buffer */

/* Carve bytes with a requested alignment. Returns the byte offset, or (size_t)-1 if it does not
 * fit. Offsets are always multiples of the requested alignment and never overlap. */
size_t        wubu_arena_alloc(wubu_arena_t *a, size_t bytes, size_t align);

typedef struct wubu_ring wubu_ring_t;     /* opaque */

/* Reserve `slots` equally spaced slot_bytes slices of the arena and make them a ring. */
wubu_ring_t  *wubu_ring_create(wubu_arena_t *a, int slots, size_t slot_bytes);
void          wubu_ring_destroy(wubu_ring_t *r);
int           wubu_ring_slots(const wubu_ring_t *r);
size_t        wubu_ring_slot_bytes(const wubu_ring_t *r);
int           wubu_ring_slot_for(const wubu_ring_t *r, unsigned long long instance);
size_t        wubu_ring_base(const wubu_ring_t *r, int slot);          /* byte offset or (size_t)-1 */
int           wubu_ring_slot_ready(const wubu_ring_t *r, unsigned long long instance);
int           wubu_ring_mark_done(wubu_ring_t *r, unsigned long long instance);

/* Arena + ring checks: alignment honoured, no overlap, ring cycling, reuse guard, exhaustion. */
int wubu_arena_selftest(void);

/* Self-contained checks: layout non-overlap and total, ring cycling, reuse refusal. 0 = pass. */
int wubu_hive_selftest(void);

#endif /* WUBU_HIVE_H */
