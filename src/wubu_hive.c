/* wubu_hive.c — see include/wubu_hive.h and docs/HIVE_RING_FIFO.md */
#include "wubu_hive.h"

#include <stdlib.h>
#include <string.h>

#define HIVE_FREE (~0ULL)

struct wubu_hive {
    int                  slots;
    wubu_hive_layout_t   lay;
    unsigned long long  *occupant;   /* block instance currently in each slot, or HIVE_FREE */
};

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
#define CHECK(c) do { if (!(c)) { fails++; } } while (0)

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
