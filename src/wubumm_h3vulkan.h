/* wubumm_h3vulkan.h — WuBuMM H3 DiT model on Vulkan GPU */
#ifndef WUBUMM_H3VULKAN_H
#define WUBUMM_H3VULKAN_H

#ifdef __cplusplus
extern "C" {
#endif

/* Opaque handle */
typedef struct wubumm_h3vulkan wubumm_h3vulkan_t;

/* Initialize the H3 Vulkan engine.
 * weights_dir: path to directory containing converted binary weight files
 * Returns NULL on failure.
 */
wubumm_h3vulkan_t *wubumm_h3vulkan_init(const char *weights_dir);

/* Run one denoising step through all 50 H3 blocks.
 * video_latents: [num_video_tokens, 96] — input video patch embeddings
 * text_embeds:   [num_text_tokens, 5376] — text encoder output
 * timestep:      float — current denoising timestep [0, 1]
 * out_video:     [num_video_tokens, 96] — output video patch embeddings
 * num_video:     number of video tokens
 * num_text:      number of text tokens
 * Returns 0 on success.
 */
int wubumm_h3vulkan_forward(
    wubumm_h3vulkan_t *h3,
    const float *video_latents, int num_video,
    const float *text_embeds, int num_text,
    float timestep,
    float *out_video);

/* Cleanup */
void wubumm_h3vulkan_destroy(wubumm_h3vulkan_t *h3);

#ifdef __cplusplus
}
#endif

#endif /* WUBUMM_H3VULKAN_H */
