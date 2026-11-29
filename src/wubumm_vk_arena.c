/* wubumm_vk_arena.c — persistent arena pool: one real Vulkan allocation, sub-offset slices.
 *
 * Split out of src/wubumm_vk2.c (3,613-line monolith) on 2026-11-29 — module 8 of
 * docs/SPLIT_PLAN_wubumm_vk2.md, the smallest self-contained cut, done first to prove the pattern.
 *
 * A sub-slice shares the arena's VkBuffer/VkDeviceMemory and carries only an offset + size, so handing
 * out thousands of them costs one calloc each and zero vkAllocateMemory. Free slices individually; free
 * the root with wubumm_vk_arena_destroy(), which releases the single real allocation.
 */
#include <stdlib.h>

#include "wubumm_vk2.h"

wubumm_vk_buf_t *wubumm_vk_arena_create(wubumm_vk_ctx_t *ctx, size_t size, int host_visible) {
    wubumm_vk_buf_t *arena = wubumm_vk_buf_create(ctx, size, host_visible);
    if (!arena) return NULL;
    arena->is_arena = 1;
    arena->arena_cursor = 0;
    return arena;
}

/* Hand out [off, off+size) within the arena (offset-aligned). Returns a slice
 * that shares arena->buffer/->memory. Free slices via wubumm_vk_arena_slice_free();
 * free the arena via wubumm_vk_arena_destroy(). */
wubumm_vk_buf_t *wubumm_vk_arena_suballoc(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *arena,
                                          size_t size, size_t align) {
    (void)ctx;
    if (!arena || !arena->is_arena) return NULL;
    if (align < 1) align = 1;
    size_t off = (arena->arena_cursor + align - 1) & ~(align - 1);
    if (off + size > arena->size) return NULL;  /* arena full */
    arena->arena_cursor = off + size;
    wubumm_vk_buf_t *sub = (wubumm_vk_buf_t *)calloc(1, sizeof(*sub));
    if (!sub) return NULL;
    sub->buffer = arena->buffer;
    sub->memory = arena->memory;
    sub->mapped = arena->mapped ? (char *)arena->mapped + off : NULL;
    sub->size = size;
    sub->offset = off;
    sub->is_arena = 0;
    return sub;
}

void wubumm_vk_arena_slice_free(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *slice) {
    (void)ctx;
    if (!slice || slice->is_arena) return;
    free(slice);
}

void wubumm_vk_arena_reset(wubumm_vk_buf_t *arena) {
    if (arena && arena->is_arena) arena->arena_cursor = 0;
}

void wubumm_vk_arena_destroy(wubumm_vk_ctx_t *ctx, wubumm_vk_buf_t *arena) {
    wubumm_vk_buf_destroy(ctx, arena);  /* frees the single real allocation */
}
