/*
 * wubumm_patchembed.h — ViT patch embedding for WuBuMM (MiniMax H3 vision).
 *
 * Self-contained C11 module.
 *   1. Extract p x p patches from the image grid (non-overlapping)
 *   2. Flatten each patch to [in_channels * patch^2]
 *   3. Project to hidden_dim: out = W * x + b
 *   4. Add positional embeddings if present
 *
 * Also provides a conv2d-equivalent grid path (strided patch extraction).
 *
 * Ripped from wubuwizard (wubu_patch_embed) into the WuBuMM native path.
 */
#ifndef WUBUMM_PATCHEMBED_H
#define WUBUMM_PATCHEMBED_H

#ifdef __cplusplus
extern "C" {
#endif

typedef struct wubumm_patchembed wubumm_patchembed_t;

/* proj_w: [hidden_dim, in_channels*patch^2] row-major; pos_emb optional. */
wubumm_patchembed_t *wubumm_patchembed_init(
    int patch_size, int in_channels, int hidden_dim, int image_size,
    const float *proj_w, const float *proj_b, const float *pos_emb);

int wubumm_patchembed_num_patches(const wubumm_patchembed_t *ctx);

/* Full path: img [ch, H, W] -> out [num_patches, hidden_dim]. Returns np. */
int wubumm_patchembed_forward(const wubumm_patchembed_t *ctx,
                              const float *img, float *out);

/* Grid path: patches already extracted [num_patches, patch_flat_dim]. */
int wubumm_patchembed_forward_grid(const wubumm_patchembed_t *ctx,
                                   const float *patches, float *out);

void wubumm_patchembed_close(wubumm_patchembed_t *ctx);

#ifdef __cplusplus
}
#endif

#endif /* WUBUMM_PATCHEMBED_H */
