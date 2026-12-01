/* h3vk2_dwd.h -- Decoding Without a Decoder (DWD) pixel head, C11.
 *
 * Ported from LakonLab's lakonlab/models/architectures/dwd_head.py (DWDHeadMixin, ConvRefiner,
 * ConvRefinerResidualBlock). The last sampler step runs the denoiser's post-norm features through
 * these heads instead of through the video VAE decoder, which removes the decoder from the graph.
 *
 * Geometry (all from the reference implementation, nothing assumed):
 *   features        (t, h*w, inner_dim)  final-layer tokens for one clip
 *   pixel_patch     [pt, ph, pw]         pixel patch each token covers
 *   first_patch     optional shorter patch used on token frames where
 *                   _is_first_frame(i, first_period) holds (frame 0 when first_period is NULL)
 *   packed pixels   (num_frames, pixel_ch * pt*ph*pw) at the linear head's patch,
 *                   then repatched to the refiner's patch (1 when there is no refiner)
 *   pixels          (pixel_ch, T, H, W)  after the optional refiner and PixelShuffle
 *
 * The head is opaque and owns its weights; it holds no globals, so several can coexist.
 */
#ifndef H3VK2_DWD_H
#define H3VK2_DWD_H

#include <stddef.h>
#include <stdint.h>

typedef struct h3vk2_dwd h3vk2_dwd;

/* Borrowed weight lookup: return a read-only buffer of `*count` floats for `name`, or NULL.
 * The caller keeps ownership; the head never frees it. */
typedef const float *(*dwd_wget)(void *ctx, const char *name, int64_t *count);

typedef struct {
    int      inner_dim;        /* denoiser feature width */
    int      pixel_channels;   /* 3 for RGB */
    int      patch[3];         /* pixel_patch_size, (t,h,w); images are one-frame clips */
    int      first_patch[3];   /* optional, zeros to disable */
    int      first_period;     /* multiples of this use first_patch; 0 means frame 0 only */
    int      linear_head;      /* 1 => dwd_linear_head + optional first_frame_dwd_linear_head */
    /* refiner (ConvRefiner); has_refiner=0 disables */
    int      has_refiner;
    int      proj_channels;    /* default 128 */
    int      channels;         /* default 32 */
    int      num_res_blocks;   /* default 2 */
    int      refiner_patch;    /* ConvRefiner.patch_size, default 2 */
    float    color_mean[3];    /* RGBColorEncoder mean */
    float    color_std[3];     /* RGBColorEncoder std */
} dwd_cfg;

/* Fill cfg with the reference defaults (pixel_channels 3, proj 128, channels 32, 2 res blocks,
 * refiner patch 2, RGB mean (-0.03,-0.088,-0.188), std (0.458,0.448,0.45)). */
void dwd_cfg_defaults(dwd_cfg *cfg);

/* Load every tensor the configured heads need. Missing or misshapen weights are fatal: a DWD head
 * that silently runs unweighted would emit plausible-looking noise. */
int  dwd_init(h3vk2_dwd **out, const dwd_cfg *cfg, dwd_wget get, void *ctx);
void dwd_free(h3vk2_dwd *d);

/* Number of pixel frames a token grid of t frames expands to (first-frame patches may differ). */
int  dwd_num_frames(const h3vk2_dwd *d, int t);

/* features (t*h*w, inner_dim) -> pixels (pixel_channels, frames, H, W).
 * `pixels` must hold pixel_channels * dwd_num_frames(t) * H * W floats, where
 * H = h * ph * refiner_patch, W = w * pw * refiner_patch. */
int  dwd_forward(const h3vk2_dwd *d, const float *features, int t, int h, int w, float *pixels);

/* RGBColorEncoder.decode + the pipeline's final mapping to [0,1]:
 *     v = x * std + mean          ([-1,1] pixel space)
 *     out = (v + 1) * 0.5         (what the sampler hands to the video writer)
 * `n` is the number of pixel elements (channels-major). */
void dwd_color_decode(const h3vk2_dwd *d, const float *x, float *out, size_t n);

/* Pure helpers, exposed for the gate (they are the parts a port gets wrong silently). */
/* (t, h, w) token grid of `channels` values per token -> (t, pt, ph, pw, channels) pixel space. */
void dwd_unpack_repatch(const float *src, int t, int h, int w, int channels,
                        const int patch[3], int dst_patch, float *dst);
/* NCHW pixel shuffle: (n, c*r*r, H, W) -> (n, c, H*r, W*r). */
void dwd_pixel_shuffle(const float *src, int n, int c, int H, int W, int r, float *dst);

#endif /* H3VK2_DWD_H */
