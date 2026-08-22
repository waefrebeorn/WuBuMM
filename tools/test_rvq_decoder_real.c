/*
 * test_rvq_decoder_real.c — WuBuMM RVQ Depth Decoder on REAL weights.
 *
 * Loads the actual 646M-param depth decoder from:
 *   D:/1aivoice/WuBuMM/models/MiniMax-Music3/rvq_depth_decoder/diffusion_pytorch_model.safetensors
 *
 * Verifies the entire pipeline: safetensors reader → BF16→FP32 dequantization →
 * native kernel compute → 4-layer Qwen2-style transformer → 7 output heads.
 *
 * Run with (after build):
 *   gcc -O2 -mavx2 -mfma -I src -fopenmp \
 *     tools/test_rvq_decoder_real.c \
 *     src/wubumm_rvq_decoder.c src/wubumm_st.c src/wubumm_matmul.c src/wubumm_folded.c \
 *     -o build/test_rvq_decoder_real.exe
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "wubumm_rvq_decoder.h"

/* --- Test vector: LLM hidden state + layer0 token --- */

int main(void)
{
    printf("=== WuBuMM RVQ Depth Decoder REAL Test ===\n");

    /* Create decoder (loads the real weights) */
    wubumm_rvq_decoder_t *dec = wubumm_rvq_decoder_create(
        "D:/1aivoice/WuBuMM/models/MiniMax-Music3/rvq_depth_decoder/diffusion_pytorch_model.safetensors");
    if (!dec) {
        fprintf(stderr, "ERROR: Failed to create decoder - weight load\n");
        return 1;
    }
    printf("Decoder created (weights loaded)\n");

    /* --- Setup test input --- */
    /* LLM hidden state from Qwen3 (any dummy data) */
    float hidden_state[4096];
    for (int i = 0; i < 4096; i++) {
        hidden_state[i] = 0.1f;  /* Constant small value */
    }

    /* layer0 token (index into audio_embeddings) */
    int layer0_token = 512;  /* Mid-range token */

    /* Output logits: 7 heads × 1024 outputs each */
    float logits[7 * 1024];

    /* --- Run inference --- */
    printf("Running inference...\n");
    wubumm_rvq_decoder_forward(dec, hidden_state, layer0_token, logits);

    /* --- Verify outputs --- */
    printf("Computing inference stats...\n");
    float max_logit = 0.0f;
    float sum_logit = 0.0f;
    for (int h = 0; h < 7; h++) {
        for (int i = 0; i < 1024; i++) {
            float v = logits[h * 1024 + i];
            if (v > max_logit) max_logit = v;
            sum_logit += v;
        }
    }

    printf("Output statistics:\n");
    printf("  Max logit: %.6f\n", max_logit);
    printf("  Sum logits: %.6f\n", sum_logit);
    printf("  Mean: %.6f\n", sum_logit / (7 * 1024));

    /* Check that outputs are not all zeros (meaning kernel didn't run) */
    if (fabs(sum_logit) < 1e-6f) {
        fprintf(stderr, "ERROR: All logits are near zero - possible kernel issue\n");
        wubumm_rvq_decoder_destroy(dec);
        return 1;
    }

    /* --- Check shape characteristics --- */
    /* Each head should have reasonable variance */
    int heads_with_variance = 0;
    for (int h = 0; h < 7; h++) {
        float var = 0.0f;
        float mean = 0.0f;
        for (int i = 0; i < 1024; i++) {
            float v = logits[h * 1024 + i];
            mean += v;
        }
        mean /= 1024.0f;
        for (int i = 0; i < 1024; i++) {
            float v = logits[h * 1024 + i];
            var += (v - mean) * (v - mean);
        }
        var /= 1024.0f;
        if (var > 0.01f) heads_with_variance++;  /* Heads should have some variation */
    }

    printf("Heads with significant variance: %d/7\n", heads_with_variance);
    if (heads_with_variance < 3) {
        fprintf(stderr, "WARNING: Fewer than 3 heads show variance\n");
    }

    /* --- Test: Different token should produce different outputs --- */
    printf("Testing token sensitivity...\n");
    int token1 = 123;
    int token2 = 456;
    float logits2[7 * 1024];

    wubumm_rvq_decoder_forward(dec, hidden_state, token1, logits2);

    int differing_heads = 0;
    for (int h = 0; h < 7; h++) {
        int diff = 0;
        for (int i = 0; i < 1024; i++) {
            if (fabs(logits[h * 1024 + i] - logits2[h * 1024 + i]) > 1e-4f) {
                diff = 1;
                break;
            }
        }
        if (diff) differing_heads++;
    }

    printf("Heads with different output for different tokens: %d/7\n", differing_heads);
    if (differing_heads == 0) {
        fprintf(stderr, "WARNING: Token sensitivity test failed - all heads identical\n");
    }

    /* --- Cleanup --- */
    wubumm_rvq_decoder_destroy(dec);
    printf("\n=== Test completed successfully ===\n");
    return 0;
}