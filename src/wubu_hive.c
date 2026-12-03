/* wubu_hive.c — see include/wubu_hive.h and docs/HIVE_RING_FIFO.md */
#include "wubu_hive.h"

#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#define HIVE_FREE (~0ULL)

struct wubu_hive {
    int                  slots;
    wubu_hive_layout_t   lay;
    unsigned long long  *occupant;   /* block instance currently in each slot, or HIVE_FREE */
};

/* ---- register packing: the size table the hive budgets memory with ------------------ */
size_t wubu_pack_elems_per_word(wubu_pack_t fmt) {
    switch (fmt) {
        case WUBU_PACK_F32: return 1;
        case WUBU_PACK_F16: return 2;
        case WUBU_PACK_I8:  return 4;
        case WUBU_PACK_I4:  return 8;
    }
    return 1;
}

size_t wubu_pack_bytes(size_t elems, wubu_pack_t fmt) {
    const size_t epw = wubu_pack_elems_per_word(fmt);
    const size_t words = (elems + epw - 1) / epw;   /* a partial word is still a word */
    return words * sizeof(uint32_t);
}

size_t wubu_hive_bytes(const wubu_hive_t *h, wubu_pack_t fmt) {
    if (!h) return 0;
    return wubu_pack_bytes(wubu_hive_total_elems(h), fmt);
}

int wubu_hive_slots_that_fit(size_t budget_bytes, const wubu_hive_layout_t *lay, wubu_pack_t fmt) {
    if (!lay || !lay->slot_elems) return 0;
    const size_t per_slot = wubu_pack_bytes(lay->slot_elems, fmt);
    if (!per_slot) return 0;
    const size_t n = budget_bytes / per_slot;
    return n > 0x7fffffffUL ? 0x7fffffff : (int)n;
}

int wubu_hive_layout_h3(wubu_hive_layout_t *out, size_t IH, size_t H, size_t FD) {
    if (!out || !IH || !H || !FD) return -1;
    size_t o = 0;
    out->qkv      = o; o += 3 * IH * H;
    out->out      = o; o += H * IH;
    out->fc1_gate = o; o += FD * H;
    out->fc1_up   = o; o += FD * H;
    out->fc2      = o; o += H * FD;
    out->slot_elems = o;
    return 0;
}

wubu_hive_t *wubu_hive_create(int slots, const wubu_hive_layout_t *lay) {
    if (slots < 1 || !lay || !lay->slot_elems) return NULL;
    wubu_hive_t *h = (wubu_hive_t *)calloc(1, sizeof(*h));
    if (!h) return NULL;
    h->slots = slots;
    h->lay = *lay;
    h->occupant = (unsigned long long *)malloc((size_t)slots * sizeof(*h->occupant));
    if (!h->occupant) { free(h); return NULL; }
    for (int i = 0; i < slots; i++) h->occupant[i] = HIVE_FREE;
    return h;
}

void wubu_hive_destroy(wubu_hive_t *h) {
    if (!h) return;
    free(h->occupant);
    free(h);
}

int    wubu_hive_slots(const wubu_hive_t *h)      { return h ? h->slots : 0; }
size_t wubu_hive_slot_elems(const wubu_hive_t *h) { return h ? h->lay.slot_elems : 0; }
size_t wubu_hive_total_elems(const wubu_hive_t *h) {
    return h ? (size_t)h->slots * h->lay.slot_elems : 0;
}

int wubu_hive_slot_for(const wubu_hive_t *h, unsigned long long block_instance) {
    if (!h) return -1;
    return (int)(block_instance % (unsigned long long)h->slots);
}

size_t wubu_hive_base(const wubu_hive_t *h, int slot) {
    if (!h || slot < 0 || slot >= h->slots) return (size_t)-1;
    return (size_t)slot * h->lay.slot_elems;
}

int wubu_hive_slot_ready(const wubu_hive_t *h, unsigned long long block_instance) {
    if (!h) return 0;
    int s = wubu_hive_slot_for(h, block_instance);
    unsigned long long occ = h->occupant[s];
    return (occ == HIVE_FREE || occ == block_instance) ? 1 : 0;
}

int wubu_hive_mark_done(wubu_hive_t *h, unsigned long long block_instance) {
    if (!h) return -1;
    int s = wubu_hive_slot_for(h, block_instance);
    if (h->occupant[s] == block_instance) h->occupant[s] = HIVE_FREE;
    return 0;
}

/* ---------- self-test ---------- */

static int fails;
/* Report the failing line: a bare counter cost a rebuild-and-guess cycle the first time. */
#include <stdio.h>
#define CHECK(c) do { if (!(c)) { fails++; fprintf(stderr, "  FAIL line %d: %s\n", __LINE__, #c); } } while (0)

int wubu_hive_selftest(void) {
    fails = 0;
    const size_t IH = 7168, H = 5376, FD = 14336;

    wubu_hive_layout_t lay;
    CHECK(wubu_hive_layout_h3(&lay, IH, H, FD) == 0);

    /* Offsets contiguous, non-overlapping, and the total is exactly their sum. */
    CHECK(lay.qkv == 0);
    CHECK(lay.out == lay.qkv + 3 * IH * H);
    CHECK(lay.fc1_gate == lay.out + H * IH);
    CHECK(lay.fc1_up == lay.fc1_gate + FD * H);
    CHECK(lay.fc2 == lay.fc1_up + FD * H);
    CHECK(lay.slot_elems == lay.fc2 + H * FD);
    /* Per-slot size sanity: qkv+out+2*fc1+fc2 halfs. */
    CHECK(lay.slot_elems == 3 * IH * H + H * IH + 2 * FD * H + H * FD);

    /* slots == 1 is the identity case: every block lands on base 0. */
    wubu_hive_t *h1 = wubu_hive_create(1, &lay);
    CHECK(h1 != NULL);
    CHECK(wubu_hive_base(h1, wubu_hive_slot_for(h1, 0)) == 0);
    CHECK(wubu_hive_base(h1, wubu_hive_slot_for(h1, 7)) == 0);
    CHECK(wubu_hive_total_elems(h1) == lay.slot_elems);
    wubu_hive_destroy(h1);

    /* Two slots alternate, and a slot is NOT reusable while its block is in flight. */
    wubu_hive_t *h2 = wubu_hive_create(2, &lay);
    CHECK(h2 != NULL);
    CHECK(wubu_hive_slot_for(h2, 0) == 0);
    CHECK(wubu_hive_slot_for(h2, 1) == 1);
    CHECK(wubu_hive_slot_for(h2, 2) == 0);
    CHECK(wubu_hive_base(h2, 0) == 0);
    CHECK(wubu_hive_base(h2, 1) == lay.slot_elems);
    CHECK(wubu_hive_total_elems(h2) == 2 * lay.slot_elems);
    /* block 0 occupies slot 0: block 2 must be refused until block 0 completes */
    CHECK(wubu_hive_slot_ready(h2, 2) == 1);      /* not yet claimed */
    h2->occupant[0] = 0;                          /* claim slot 0 for block 0 */
    CHECK(wubu_hive_slot_ready(h2, 2) == 0);      /* refused: still occupied */
    CHECK(wubu_hive_mark_done(h2, 0) == 0);
    CHECK(wubu_hive_slot_ready(h2, 2) == 1);      /* now reusable */
    /* out-of-range slot base fails loudly rather than aliasing slot 0 */
    CHECK(wubu_hive_base(h2, 2) == (size_t)-1);
    CHECK(wubu_hive_base(h2, -1) == (size_t)-1);
    wubu_hive_destroy(h2);

    /* Degenerate inputs must not crash or produce a bogus hive. */
    CHECK(wubu_hive_create(0, &lay) == NULL);
    CHECK(wubu_hive_create(2, NULL) == NULL);
    wubu_hive_layout_t bad = lay; bad.slot_elems = 0;
    CHECK(wubu_hive_create(2, &bad) == NULL);
    CHECK(wubu_hive_layout_h3(&lay, 0, H, FD) == -1);

    return fails ? fails : 0;
}

/* =============================================================================================
 * Arena + rings
 * =========================================================================================== */

struct wubu_arena {
    size_t cap;        /* bytes */
    size_t align;      /* device offset alignment, >= 1 */
    size_t used;       /* bump cursor, always a multiple of align before an alloc */
    size_t high_water;
};

static size_t align_up(size_t v, size_t a) {
    if (a <= 1) return v;
    size_t rem = v % a;
    return rem ? v + (a - rem) : v;
}

static int is_pow2(size_t v) { return v && !(v & (v - 1)); }

wubu_arena_t *wubu_arena_create(size_t bytes, size_t align) {
    if (!bytes || !is_pow2(align)) return NULL;
    wubu_arena_t *a = (wubu_arena_t *)calloc(1, sizeof(*a));
    if (!a) return NULL;
    a->cap = bytes; a->align = align; a->used = 0; a->high_water = 0;
    return a;
}

void wubu_arena_destroy(wubu_arena_t *a) { free(a); }

void   wubu_arena_reset(wubu_arena_t *a) { if (a) a->used = 0; }
size_t wubu_arena_cap(const wubu_arena_t *a) { return a ? a->cap : 0; }
size_t wubu_arena_used(const wubu_arena_t *a) { return a ? a->used : 0; }
size_t wubu_arena_high_water(const wubu_arena_t *a) { return a ? a->high_water : 0; }

size_t wubu_arena_alloc(wubu_arena_t *a, size_t bytes, size_t align) {
    if (!a || !bytes) return (size_t)-1;
    if (align < 1) align = 1;
    if (!is_pow2(align)) return (size_t)-1;
    size_t eff = align > a->align ? align : a->align;   /* never below the device alignment */
    size_t off = align_up(a->used, eff);
    if (off > a->cap || bytes > a->cap - off) return (size_t)-1;   /* no overflow, no wrap */
    a->used = off + bytes;
    if (a->used > a->high_water) a->high_water = a->used;
    return off;
}

struct wubu_ring {
    size_t slot_bytes;
    size_t base;                    /* byte offset of slot 0 */
    int    slots;
    unsigned long long *occupant;
};

wubu_ring_t *wubu_ring_create(wubu_arena_t *a, int slots, size_t slot_bytes) {
    if (!a || slots < 1 || !slot_bytes) return NULL;
    size_t total = (size_t)slots * slot_bytes;
    if (slots && total / (size_t)slots != slot_bytes) return NULL;   /* overflow */
    size_t base = wubu_arena_alloc(a, total, a->align);
    if (base == (size_t)-1) return NULL;
    wubu_ring_t *r = (wubu_ring_t *)calloc(1, sizeof(*r));
    if (!r) return NULL;
    r->slot_bytes = slot_bytes; r->base = base; r->slots = slots;
    r->occupant = (unsigned long long *)malloc((size_t)slots * sizeof(*r->occupant));
    if (!r->occupant) { free(r); return NULL; }
    for (int i = 0; i < slots; i++) r->occupant[i] = HIVE_FREE;
    return r;
}

void wubu_ring_destroy(wubu_ring_t *r) { if (r) { free(r->occupant); free(r); } }

int    wubu_ring_slots(const wubu_ring_t *r)      { return r ? r->slots : 0; }
size_t wubu_ring_slot_bytes(const wubu_ring_t *r) { return r ? r->slot_bytes : 0; }

int wubu_ring_slot_for(const wubu_ring_t *r, unsigned long long i) {
    return r ? (int)(i % (unsigned long long)r->slots) : -1;
}

size_t wubu_ring_base(const wubu_ring_t *r, int slot) {
    if (!r || slot < 0 || slot >= r->slots) return (size_t)-1;
    return r->base + (size_t)slot * r->slot_bytes;
}

int wubu_ring_slot_ready(const wubu_ring_t *r, unsigned long long i) {
    if (!r) return 0;
    int s = wubu_ring_slot_for(r, i);
    return (r->occupant[s] == HIVE_FREE || r->occupant[s] == i) ? 1 : 0;
}

int wubu_ring_mark_done(wubu_ring_t *r, unsigned long long i) {
    if (!r) return -1;
    int s = wubu_ring_slot_for(r, i);
    if (r->occupant[s] == i) r->occupant[s] = HIVE_FREE;
    return 0;
}

int wubu_arena_selftest(void) {
    fails = 0;
    const size_t A = 256;   /* a typical minStorageBufferOffsetAlignment */

    wubu_arena_t *a = wubu_arena_create(1u << 20, A);
    CHECK(a != NULL);
    CHECK(wubu_arena_cap(a) == (1u << 20));
    CHECK(wubu_arena_used(a) == 0);

    size_t o1 = wubu_arena_alloc(a, 1000, 256);
    size_t o2 = wubu_arena_alloc(a, 1000, 256);
    size_t o3 = wubu_arena_alloc(a, 3, 64);
    CHECK(o1 == 0);
    CHECK(o2 % 256 == 0);            /* aligned */
    CHECK(o3 % 64 == 0);
    CHECK(o2 >= o1 + 1000);          /* no overlap */
    CHECK(o3 >= o2 + 1000);
    CHECK(wubu_arena_used(a) == o3 + 3);
    CHECK(wubu_arena_high_water(a) == o3 + 3);

    /* A sub-alignment request is raised to the device alignment, never below it. */
    size_t o4 = wubu_arena_alloc(a, 10, 1);
    CHECK(o4 % A == 0);

    /* Exhaustion must fail cleanly, not wrap into slot 0. */
    CHECK(wubu_arena_alloc(a, 64u << 20, 256) == (size_t)-1);
    CHECK(wubu_arena_alloc(a, 0, 256) == (size_t)-1);
    CHECK(wubu_arena_alloc(a, 16, 3) == (size_t)-1);    /* non-pow2 alignment rejected */

    /* High water must survive a reset (it is what sizes the real buffer), but it must be the
     * value BEFORE the reset - comparing against o3 + 3 was my test bug: o4 was carved after o3
     * and legitimately raised the mark. */
    size_t hw_before = wubu_arena_high_water(a);
    CHECK(hw_before == o4 + 10);
    wubu_arena_reset(a);
    CHECK(wubu_arena_used(a) == 0);
    CHECK(wubu_arena_high_water(a) == hw_before);
    wubu_arena_destroy(a);

    /* Two rings out of one arena: the CPU staging ring and the GPU weight ring advance in
     * lockstep without either one knowing about the other. */
    wubu_arena_t *b = wubu_arena_create(8u << 20, 256);
    CHECK(b != NULL);
    wubu_ring_t *stg = wubu_ring_create(b, 2, 1u << 20);
    wubu_ring_t *wgt = wubu_ring_create(b, 2, 2u << 20);
    CHECK(stg && wgt);
    CHECK(wubu_ring_base(stg, 0) % 256 == 0);
    CHECK(wubu_ring_base(wgt, 0) % 256 == 0);
    CHECK(wubu_ring_base(wgt, 0) >= wubu_ring_base(stg, 1) + wubu_ring_slot_bytes(stg));
    CHECK(wubu_ring_base(stg, 1) == wubu_ring_base(stg, 0) + wubu_ring_slot_bytes(stg));
    /* Lockstep: both rings pick the same slot index for the same block instance. */
    CHECK(wubu_ring_slot_for(stg, 5) == wubu_ring_slot_for(wgt, 5));
    /* Reuse guard is independent per ring. */
    stg->occupant[1] = 5;
    CHECK(wubu_ring_slot_ready(stg, 7) == 0);
    CHECK(wubu_ring_slot_ready(wgt, 7) == 1);
    CHECK(wubu_ring_mark_done(stg, 5) == 0);
    CHECK(wubu_ring_slot_ready(stg, 7) == 1);
    CHECK(wubu_ring_base(stg, 2) == (size_t)-1);
    wubu_ring_destroy(stg); wubu_ring_destroy(wgt);
    wubu_arena_destroy(b);

    /* Ring that does not fit must fail rather than return a partial ring. */
    wubu_arena_t *c = wubu_arena_create(4096, 256);
    CHECK(wubu_ring_create(c, 4, 4096) == NULL);
    wubu_arena_destroy(c);

    return fails ? fails : 0;
}
