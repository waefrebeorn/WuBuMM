/*
 * wubumm_h3model.h — WuBuMM engine: full MiniMax H3 transformer model.
 *
 * Matches diffusers MiniMaxH3Transformer3DModel:
 *   1. Per-modality input projections (proj_in, audio_proj_in, context_embedder)
 *   2. Token refiner (2 plain transformer blocks for text stream)
 *   3. 50 H3 transformer blocks (AdaLN + QK-norm attn + SwiGLU FFN)
 *   4. Shared output norm (AdaLayerNormOut) + per-modality output heads
 *
 * Packed sequence layout: [video_tokens, audio_tokens, text_tokens] all in one
 * sequence. Modality tags: 0=video, 1=text, 2=audio.
 * adaln_indices = timestep_indices * 3 + token_tags
 *
 * Pure C11, self-contained. Uses wubumm_h3block for the transformer blocks.
 */
#ifndef WUBUMM_H3MODEL_H
#define WUBUMM_H3MODEL_H

#ifdef __cplusplus
extern "C" {
#endif

#include <stdint.h>
#include <stddef.h>

typedef struct wubumm_h3model wubumm_h3model_t;

/* Create the full H3 model. All weights are caller-owned, row-major.
 * Geometry (from config):
 *   hidden=5376, heads=56, head_dim=128, ffn_dim=14336, layers=50
 *   video_channels=24, audio_channels=32, patch_size=(1,2,2)
 *   text_dim=5120, freq_dim=256, time_embed_hidden=5376, time_embed_dim=2688
 *   rope_freq_dim=16, rope_theta=10000
 *
 * Weights needed per block (50 blocks):
 *   to_q,to_k,to_v [inner,hidden], to_out [hidden,inner], norm_q/norm_k [head_dim]
 *   ff_w1 [ffn,hidden], ff_w2 [hidden,ffn], ff_wgate [ffn,hidden]
 *   adaln_w [6*3*hidden, te_dim], adaln_b [6*3*hidden]
 *   norm1_w, norm2_w [hidden]
 *
 * Projection weights:
 *   proj_in_w [hidden, video_patch_dim], proj_in_b [hidden]
 *   audio_proj_in_w [hidden, audio_channels], audio_proj_in_b [hidden]
 *   context_embedder_w [hidden, text_dim], context_embedder_b [hidden]
 *   proj_out_w [video_patch_dim, hidden], proj_out_b [video_patch_dim]
 *   audio_proj_out_w [audio_channels, hidden], audio_proj_out_b [audio_channels]
 *   norm_out_w [hidden], norm_out_linear_w [2*hidden, te_dim], norm_out_linear_b [2*hidden]
 */
wubumm_h3model_t *wubumm_h3model_init(void);

/* Forward one denoise step.
 * video_latents [num_video_tokens, video_patch_dim]
 * audio_latents [num_audio_tokens, audio_channels]
 * text_embeds [num_text_tokens, text_dim] (already encoded by Qwen3-VL)
 * timestep [1] single timestep value in [0,1]
 * token_tags [seq_len] per-row modality tag (0=video,1=text,2=audio)
 * position_ids [seq_len, 3] (t,h,w) rotary coordinates
 * video_indices [num_video_tokens], audio_indices [num_audio_tokens], text_indices [num_text_tokens]
 * seq_len = num_video + num_audio + num_text tokens
 * out_video [num_video_tokens, video_patch_dim], out_audio [num_audio_tokens, audio_channels]
 * scratch_size: recommend (seq_len * inner * 4 + heads*seq_len*seq_len) * sizeof(float) minimum
 */
int wubumm_h3model_forward(
    wubumm_h3model_t *m,
    const float *video_latents, int num_video,
    const float *audio_latents, int num_audio,
    const float *text_embeds, int num_text,
    float timestep,
    const int *token_tags,
    const int *position_ids,  /* [seq_len*3] flattened */
    const int *video_indices, const int *audio_indices, const int *text_indices,
    int seq_len,
    float *out_video, float *out_audio,
    float *scratch, size_t scratch_sz);

void wubumm_h3model_close(wubumm_h3model_t *m);

#ifdef __cplusplus
}
#endif

#endif /* WUBUMM_H3MODEL_H */
