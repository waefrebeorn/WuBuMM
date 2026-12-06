/*
 * wubumm_vae_tiles.h — spatial tile split for the H3 VAE decoder (opaque, self-contained).
 *
 * Replica of ComfyUI comfy/ldm/minimax/vae.py split_tiles(): pixel-space tiles of
 * tile_size with a minimum overlap, slack distributed in vae_ratio units so every
 * len/start stays a multiple of the latent ratio. Byte-identical spans to the
 * reference and to nihui/h3-ncnn-vulkan split_tiles (latent 16 / overlap 4 / slack).
 *
 * Production H3 VAE decode is ALWAYS tiled this way (reference decode_temporal ->
 * _adaptive_decode -> tiled_decode, and ncnn decode_video): the decoder runs per
 * tile with rope ids normalized by the TILE extents. A single global pass is a
 * different (wrong) semantics — roundtrip-verified grid artifacts.
 */
#ifndef WUBUMM_VAE_TILES_H
#define WUBUMM_VAE_TILES_H

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int start;    /* pixel offset of this tile */
    int len;      /* pixel length of this tile (tile_size, or input_len for a single tile) */
    int overlap;  /* overlap in pixels with the NEXT tile (0 for the last) */
} h3v_tile_span_t;

/* Reference split_tiles(input_len): fills out[] with up to max_tiles spans and
 * returns the tile count, or -1 if max_tiles is too small (caller sizes buffers
 * by len/tile_size + 3 and treats -1 as a hard error). */
int h3v_split_tiles(int input_len, int tile_size, int overlap_min, int vae_ratio,
                    h3v_tile_span_t *out, int max_tiles);

#ifdef __cplusplus
}
#endif
#endif /* WUBUMM_VAE_TILES_H */
