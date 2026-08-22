/*
 * wubumm_rvq_decoder.h — WuBuMM engine: RVQ Depth Decoder (MiniMax-Music3).
 *
 * The depth decoder refines coarse RVQ layer-0 tokens into 7 layers of
 * residual-quantized audio codes. It is a 4-layer Qwen2-style transformer
 * (hidden=4096, 16 heads, head_dim=256, FFN=6144) with:
 *   - audio_embeddings [7168, 4096]: token lookup for layers 1-7
 *   - pos_embedding [16, 4096]: learned positional embeddings
 *   - projection [4096, 4096]: input projection from LLM hidden state
 *   - norm: final LayerNorm
 *   - 7 audio_heads [1024, 4096]: output heads (one per RVQ layer)
 *
 * Input: hidden_state[4096] (LLM conditioning) + layer0_token (RVQ layer 0 code)
 * Output: logits[7][1024] (log-probabilities for each of 7 RVQ layers)
 *
 * All weights are BF16 in the safetensors file; inference is FP32.
 * Self-contained C11, uses the WuBuMM native kernels.
 */
#ifndef WUBUMM_RVQ_DECODER_H
#define WUBUMM_RVQ_DECODER_H

#ifdef __cplusplus
extern "C" {
#endif

#include <stdint.h>

typedef struct wubumm_rvq_decoder wubumm_rvq_decoder_t;

/* Create the depth decoder by loading weights from a safetensors file.
 * path: path to rvq_depth_decoder/diffusion_pytorch_model.safetensors
 * Returns NULL on any failure. */
wubumm_rvq_decoder_t *wubumm_rvq_decoder_create(const char *path);

/* Forward pass.
 * dec: decoder context
 * hidden_state [4096]: LLM conditioning vector (FP32)
 * layer0_token: integer token id (0..7167) from RVQ layer 0
 * logits [7][1024]: output logits (FP32, written row-major)
 *
 * Computes:
 *   1. token_emb = audio_embeddings[layer0_token]  (lookup)
 *   2. pos_emb = pos_embedding[0]  (position 0 — single token)
 *   3. x = projection · (hidden_state + token_emb + pos_emb)
 *   4. 4x Qwen2 transformer blocks (self-attn + SwiGLU FFN)
 *   5. norm(x)
 *   6. logits[i] = audio_heads[i] · x   for i in 0..6
 */
void wubumm_rvq_decoder_forward(wubumm_rvq_decoder_t *dec,
                                const float *hidden_state,
                                int layer0_token,
                                float *logits /* [7][1024] */);

void wubumm_rvq_decoder_destroy(wubumm_rvq_decoder_t *dec);

#ifdef __cplusplus
}
#endif

#endif /* WUBUMM_RVQ_DECODER_H */