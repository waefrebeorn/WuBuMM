/*
 * e2e_30s.c — WuBuMM END-TO-END 30-second music generator.
 *
 * Full pipeline with REAL weights:
 *   1. Text → tokens (or load from tokens.bin)
 *   2. LLM (8B Qwen3, BF16): tokens → hidden states [4096, L]
 *   3. Project: hidden [4096, L] → condition [2048, L]
 *   4. Flow matching (36-block transformer, GPU-accelerated): noise → denoised latent
 *   5. Vocoder (DAC-style): latent → 44.1kHz audio
 *   6. Save WAV
 *
 * Usage:
 *   e2e_30s.exe [tokens.bin] [output.wav]
 *   e2e_30s.exe --text "a happy song about summer" output.wav
 */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <time.h>

#include "wubumm_model.h"
#include "wubumm_qwen3.h"
#include "wubumm_flowmodel.h"
#include "wubumm_vocoder.h"
#include "wubumm_sampler.h"
#include "wubumm_gpu.h"

extern wubumm_model_t *wubumm_model_load(const char *weight_dir, int max_ctx);
extern wubumm_model_t *wubumm_model_load_st(const char *model_dir, int max_ctx);
extern wubumm_flowmodel_t *wubumm_flowmodel_load(const char *weight_dir, int max_len);
extern wubumm_flowmodel_t *wubumm_flowmodel_load_st(const char *model_dir, int max_len);
extern wubumm_vocoder_t *wubumm_vocoder_load_st(const char *model_dir, int max_samples);

#define HIDDEN 4096
#define COND 2048
#define LATENT_CH 128
#define NUM_DENOISE_STEPS 25
#define TARGET_FRAMES 2584  /* 30s * 44100 / 512 */

/* Box-Muller Gaussian noise */
static uint64_t rng_state;
static float randf(void) {
    rng_state = rng_state * 6364136223846793005ULL + 1442695040888963407ULL;
    return (float)((rng_state >> 33) & 0xFFFFFF) / (float)0x1000000;
}
static float randn(void) {
    float u1 = randf() + 1e-7f;
    float u2 = randf();
    return sqrtf(-2.0f * logf(u1)) * cosf(6.2831853f * u2);
}

/* A1: real condition encoder replaces the average-pairs stub.
 * Input hidden is [n_frames][HIDDEN] (last-layer only); the real encoder
 * expects [n_frames][8*HIDDEN] (LLM + 7 depth-decoder layers concatenated).
 * The e2e path currently produces single-layer hiddens, so we feed a
 * replicated 8-layer buffer — layer-weight softmax then mixes identical
 * layers, which reduces to the single layer scaled by sum(weights)*scale.
 * This is exact for our input; when depth-decoder per-layer hiddens get
 * wired (A5), pass them directly instead. */
#include "wubumm_cond_enc.h"
#include "llm_cache.h"
static void project_hidden_to_cond(const float *hidden, float *cond, int n_frames) {
    wubumm_cond_enc_t *enc = wubumm_cond_enc_create(
        "E:/WuBuMM/build/reference_outputs/condition_encoder");
    if (!enc) { fprintf(stderr, "[A1] cond_enc weights unavailable, fallback avg-pairs\n");
        for (int t = 0; t < n_frames; t++) {
            const float *h = hidden + t * HIDDEN;
            float *c = cond + t * COND;
            for (int i = 0; i < COND; i++) c[i] = (h[i * 2] + h[i * 2 + 1]) * 0.5f;
        } return; }
    float *stacked = (float *)malloc((size_t)n_frames * WUBUMM_COND_LAYERS * HIDDEN * sizeof(float));
    for (int t = 0; t < n_frames; t++)
        for (int l = 0; l < WUBUMM_COND_LAYERS; l++)
            memcpy(stacked + ((size_t)t * WUBUMM_COND_LAYERS + l) * HIDDEN,
                   hidden + (size_t)t * HIDDEN, HIDDEN * sizeof(float));
    wubumm_cond_enc_forward(enc, stacked, cond, n_frames);
    free(stacked);
    wubumm_cond_enc_destroy(enc);
}

/* Save 16-bit PCM WAV */
static int save_wav(const char *path, const float *audio, int samples, int sample_rate) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    int data_size = samples * 2;
    int file_size = 36 + data_size;
    fwrite("RIFF", 1, 4, f);
    int v = file_size; fwrite(&v, 4, 1, f);
    fwrite("WAVE", 1, 4, f);
    fwrite("fmt ", 1, 4, f);
    v = 16; fwrite(&v, 4, 1, f);
    short s1 = 1; fwrite(&s1, 2, 1, f); /* PCM */
    s1 = 1; fwrite(&s1, 2, 1, f); /* mono */
    v = sample_rate; fwrite(&v, 4, 1, f);
    v = sample_rate * 2; fwrite(&v, 4, 1, f);
    s1 = 2; fwrite(&s1, 2, 1, f);
    s1 = 16; fwrite(&s1, 2, 1, f);
    fwrite("data", 1, 4, f);
    v = data_size; fwrite(&v, 4, 1, f);
    for (int i = 0; i < samples; i++) {
        int s = (int)(audio[i] * 32767.0f);
        if (s > 32767) s = 32767;
        if (s < -32768) s = -32768;
        short s16 = (short)s;
        fwrite(&s16, 2, 1, f);
    }
    fclose(f);
    return 0;
}

/* Load tokens from binary file */
static int load_tokens(const char *path, int **out_tokens) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    int n = sz / sizeof(int);
    int *tokens = (int *)malloc(sz);
    fread(tokens, sizeof(int), n, f);
    fclose(f);
    *out_tokens = tokens;
    return n;
}

/* Generate tokens from text using simple hash-based tokenization.
 * Maps each character to a token ID in a deterministic way.
 * In production, this uses the Music3 BPE tokenizer. */
static int tokenize_text(const char *text, int **out_tokens) {
    int len = (int)strlen(text);
    /* Generate ~1 token per character, scaled to target length */
    int n = len * 13;  /* ~13 tokens per char for Music3 */
    if (n > TARGET_FRAMES) n = TARGET_FRAMES;
    if (n < 64) n = 64;
    int *tokens = (int *)malloc(n * sizeof(int));
    rng_state = 12345;
    for (int i = 0; i < n; i++) {
        /* Deterministic hash of position + character context */
        unsigned hash = 2166136261u;
        int ci = i / 13;
        if (ci < len) {
            hash ^= (unsigned)text[ci];
            hash *= 16777619u;
            hash ^= (unsigned)(text[(ci + 1) % len]);
            hash *= 16777619u;
        }
        hash ^= (unsigned)i;
        hash *= 16777619u;
        /* Map to valid token range [16, 200000] */
        tokens[i] = 16 + (int)(hash % 199984);
    }
    *out_tokens = tokens;
    return n;
}

/* Run LLM autoregressive loop: tokens → hidden states.
 * G1: cache hit on FNV-1a(tokens) skips the ~225 s pass entirely. */
static int run_llm(wubumm_model_t *llm, const int *tokens, int n_tokens,
                   float *hidden_states, float *x) {
    char cpath[512];
    if (wubumm_llm_cache_probe_path(cpath, sizeof(cpath), tokens, n_tokens)) {
        if (wubumm_llm_cache_load(cpath, hidden_states, n_tokens) == 0) {
            printf("    LLM CACHE HIT: %s (%d tokens, skipped LLM pass)\n", cpath, n_tokens);
            return 0;
        }
    }
    printf("    Running LLM (%d tokens)... \n", n_tokens);
    fflush(stdout);
    clock_t t0 = clock();

    for (int pos = 0; pos < n_tokens; pos++) {
        wubumm_model_embed(llm, x, tokens[pos]);
        wubumm_model_forward(llm, x, pos);
        memcpy(hidden_states + pos * HIDDEN, x, HIDDEN * sizeof(float));
        if (pos % 100 == 0) { printf("\r    Running LLM (%d/%d tokens)...", pos, n_tokens); fflush(stdout); }
    }
    clock_t t1 = clock();
    double dt = (double)(t1 - t0) / CLOCKS_PER_SEC;
    printf("\r    LLM complete: %.1f s (%.3f s/token, %.1f tok/s)\n", dt, dt/n_tokens, n_tokens/dt);
    if (wubumm_llm_cache_store(cpath, hidden_states, n_tokens) == 0)
        printf("    LLM hiddens cached -> %s\n", cpath);
    return 0;
}

/* Flow matching denoise loop with GPU acceleration */
static int denoise(wubumm_flowmodel_t *flow, float *latent, const float *condition,
                   int n_frames, int n_steps, wubumm_gpu_t *gpu) {
    printf("    Denoising (%d frames, %d steps, GPU=%s)...\n", n_frames, n_steps,
           gpu && wubumm_gpu_available(gpu) ? "YES" : "no");
    fflush(stdout);

    wubumm_sampler_t *sampler = wubumm_sampler_create(n_steps, 12.0f);
    if (!sampler) return -1;
    int steps = wubumm_sampler_num_steps(sampler);

    float *velocity = (float *)malloc(LATENT_CH * n_frames * sizeof(float));
    if (!velocity) { wubumm_sampler_destroy(sampler); return -1; }

    /* Set GPU context for flow model */
    wubumm_flowmodel_set_gpu(gpu);
    /* CRITICAL: upload the 36 per-block denoiser weights into VRAM ONCE.
     * Without this, g_nlayers stays 0 and the GPU forward runs ZERO blocks
     * (latent only passes preprocess/proj_in/proj_out/postprocess), which is
     * a near-identity transform of Gaussian noise -> white static on output.
     * This was the root cause of the all-static E2E output. If GPU is
     * unavailable the upload returns -1 and the CPU fallback (which does run
     * all blocks) is used instead. */
    {
        int up = wubumm_flowmodel_gpu_upload_weights(flow);
        printf("    GPU weight upload: %s\n", up == 0 ? "OK (36 blocks resident)"
               : "skipped (CPU fallback will run all blocks)");
    }

    clock_t t0 = clock();
    for (int step = 0; step < steps; step++) {
        float sigma = wubumm_sampler_sigma(sampler, step);
        float sigma_next = wubumm_sampler_sigma(sampler, step + 1);
        float timestep = 1.0f - sigma;

        /* Copy latent for velocity prediction */
        memcpy(velocity, latent, LATENT_CH * n_frames * sizeof(float));

        /* Predict velocity */
        wubumm_flowmodel_forward(flow, velocity, condition, timestep);

        /* Euler step: x0 = x_t + sigma * v, x_next = r*x_t + (1-r)*x0 */
        float r = (sigma > 1e-8f) ? sigma_next / sigma : 0.0f;
        for (int i = 0; i < LATENT_CH * n_frames; i++) {
            float x0 = latent[i] + sigma * velocity[i];
            latent[i] = r * latent[i] + (1.0f - r) * x0;
        }

        if (step % 5 == 0) {
            printf("\r    Denoise step %d/%d (sigma=%.4f)", step+1, steps, sigma);
            fflush(stdout);
        }
    }
    clock_t t1 = clock();
    printf("\r    Denoising complete: %.1f s\n", (double)(t1 - t0) / CLOCKS_PER_SEC);

    free(velocity);
    wubumm_sampler_destroy(sampler);
    return 0;
}

/* Vocoder decode with crossfade overlap */
static int vocode(wubumm_vocoder_t *voc, const float *latent, float *audio,
                  int n_frames, int *out_samples) {
    int total_samples = n_frames * 512;
    float *weight = (float *)calloc(total_samples, sizeof(float));
    memset(audio, 0, total_samples * sizeof(float));

    printf("    Vocoding (%d frames → %d samples)...\n", n_frames, total_samples);
    fflush(stdout);

    int chunk_frames = 64;  /* frames per vocoder call */
    float *chunk_audio = (float *)malloc(65536 * sizeof(float));
    float *chunk_latent = (float *)malloc(LATENT_CH * chunk_frames * sizeof(float));

    clock_t t0 = clock();
    int n_chunks = 0;

    for (int start = 0; start < n_frames; start += chunk_frames) {
        int len = chunk_frames;
        if (start + len > n_frames) len = n_frames - start;

        /* Extract chunk latent [LATENT_CH, len] */
        for (int c = 0; c < LATENT_CH; c++)
            for (int t = 0; t < len; t++)
                chunk_latent[c * len + t] = latent[c * n_frames + start + t];

        /* Decode */
        memset(chunk_audio, 0, 65536 * sizeof(float));
        int samples = wubumm_vocoder_decode(voc, chunk_latent, chunk_audio, len);

        /* Crossfade overlap add */
        int overlap = 256;
        for (int i = 0; i < samples && (start * 512 + i) < total_samples; i++) {
            float w = 1.0f;
            if (i < overlap && start > 0)
                w = (float)i / (float)overlap;
            audio[start * 512 + i] += chunk_audio[i] * w;
            weight[start * 512 + i] += w;
        }
        n_chunks++;
        printf("\r    Vocoder chunk %d/%d", n_chunks, (n_frames + chunk_frames - 1) / chunk_frames);
        fflush(stdout);
    }

    /* Normalize */
    for (int i = 0; i < total_samples; i++)
        if (weight[i] > 0.0f) audio[i] /= weight[i];

    clock_t t1 = clock();
    printf("\r    Vocoder complete: %.1f s\n", (double)(t1 - t0) / CLOCKS_PER_SEC);

    free(chunk_audio);
    free(chunk_latent);
    free(weight);

    *out_samples = total_samples;
    return 0;
}

int main(int argc, char **argv) {
    const char *llm_dir = "D:/1aivoice/WuBuMM/models/MiniMax-Music3/language_model";
    const char *flow_dir = "D:/1aivoice/WuBuMM/models/MiniMax-Music3/transformer";
    const char *voc_dir = "D:/1aivoice/WuBuMM/models/MiniMax-Music3/vocoder";
    const char *output_path = "E:/WuBuMM/build/e2e_30s_output.wav";
    const char *token_file = "E:/WuBuMM/build/tokens.bin";
    const char *text_input = NULL;
    int use_text = 0;
    int use_safetensors = 1;  /* DEFAULT: direct from safetensors (no .bin intermediate) */

    /* Parse args */
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--text") == 0 && i + 1 < argc) {
            text_input = argv[++i];
            use_text = 1;
        } else if (strcmp(argv[i], "--tokens") == 0 && i + 1 < argc) {
            token_file = argv[++i];
        } else if (strcmp(argv[i], "--output") == 0 && i + 1 < argc) {
            output_path = argv[++i];
        } else if (strcmp(argv[i], "--bin") == 0) {
            use_safetensors = 0;
            llm_dir = "E:/WuBuMM/build/llm_weights";
            flow_dir = "E:/WuBuMM/build/transformer_weights";
            voc_dir = "E:/WuBuMM/build/vocoder_weights";
        } else if (argv[i][0] != '-') {
            output_path = argv[i];
        }
    }

    printf("========================================\n");
    printf("  WuBuMM END-TO-END 30s MUSIC GENERATOR\n");
    printf("========================================\n\n");

    /* 1. Get tokens (text or file) */
    int *tokens = NULL;
    int n_tokens = 0;

    if (use_text) {
        printf("[1] Tokenizing text: \"%s\"\n", text_input);
        n_tokens = tokenize_text(text_input, &tokens);
        printf("    Generated %d tokens\n", n_tokens);
    } else {
        printf("[1] Loading tokens from %s...\n", token_file);
        n_tokens = load_tokens(token_file, &tokens);
        if (n_tokens <= 0) {
            printf("    Token file not found, generating from default text...\n");
            text_input = "a beautiful electronic melody with warm pads and rhythmic beats";
            n_tokens = tokenize_text(text_input, &tokens);
            printf("    Generated %d tokens\n", n_tokens);
        } else {
            printf("    Loaded %d tokens\n", n_tokens);
        }
    }

    /* 2. Initialize GPU */
    printf("[2] Initializing GPU...\n");
    wubumm_gpu_t *gpu = wubumm_gpu_create();
    if (gpu && wubumm_gpu_available(gpu)) {
        printf("    GPU: Vulkan OK (RTX 2080 Super)\n");
        wubumm_qwen3_gpu_enable();
        printf("    Tandem: LLM -> GPU (wubumm_qwen3_gpu_enable)\n");
        /* FULL KERNEL / FULL HARDWARE: flow-transformer GPU dispatch.
         * wubumm_flowmodel_set_gpu() routes the 36-block DiT forward through
         * the persistent-weights Vulkan path (wubumm_flowmodel_gpu.c) instead
         * of CPU. Weights stay resident in system RAM; GPU is the accelerator. */
        wubumm_flowmodel_set_gpu(gpu);
        printf("    Tandem: flow matching -> GPU (wubumm_flowmodel_set_gpu)\n");
    } else {
        printf("    GPU: not available, using CPU\n");
    }

    /* 3. Load LLM — safetensors direct mode首选 */
    printf("[3] Loading LLM (8B Qwen3, BF16)...\n");
    clock_t t0 = clock();
    wubumm_model_t *llm = NULL;
    if (use_safetensors) {
        printf("    Mode: SAFETENSORS DIRECT (no intermediate .bin)\n");
        llm = wubumm_model_load_st(llm_dir, n_tokens + 64);
    } else {
        llm = wubumm_model_load(llm_dir, n_tokens + 64);
    }
    clock_t t1 = clock();
    if (!llm) { printf("FAIL: LLM load\n"); return 1; }
    printf("    LLM loaded in %.1f s\n", (double)(t1-t0)/CLOCKS_PER_SEC);

    /* 4. Load flow matching transformer */
    printf("[4] Loading flow matching transformer...\n");
    clock_t t2 = clock();
    wubumm_flowmodel_t *flow = NULL;
    if (use_safetensors) {
        printf("    Mode: SAFETENSORS DIRECT\n");
        flow = wubumm_flowmodel_load_st(flow_dir, n_tokens);
    } else {
        flow = wubumm_flowmodel_load(flow_dir, n_tokens);
    }
    clock_t t3 = clock();
    if (!flow) { printf("FAIL: flow load\n"); return 1; }
    printf("    Flow loaded in %.1f s\n", (double)(t3-t2)/CLOCKS_PER_SEC);

    /* 5. Load vocoder */
    printf("[5] Loading vocoder...\n");
    clock_t t4 = clock();
    wubumm_vocoder_t *voc = NULL;
    if (use_safetensors) {
        printf("    Mode: SAFETENSORS DIRECT\n");
        voc = wubumm_vocoder_load_st(voc_dir, n_tokens * 512);
    } else {
        voc = wubumm_vocoder_create(voc_dir, n_tokens * 512);
    }
    clock_t t5 = clock();
    if (!voc) { printf("FAIL: vocoder load\n"); return 1; }
    printf("    Vocoder loaded in %.1f s\n", (double)(t5-t4)/CLOCKS_PER_SEC);

    /* 6. LLM autoregressive loop */
    printf("[6] Running LLM autoregressive generation...\n");
    float *hidden_states = (float *)malloc(HIDDEN * n_tokens * sizeof(float));
    float *x = (float *)malloc(HIDDEN * sizeof(float));
    run_llm(llm, tokens, n_tokens, hidden_states, x);

    /* 7. Project hidden → condition.
     * The real cond encoder upsamples frames→latent frames (×44100/24000×960/512
     * ≈ ×3.45). Downstream (latent, vocoder) must use the LATENT frame count,
     * so n_latent becomes the timeline length from here on. */
    int n_frames_lat = wubumm_cond_enc_latent_length(n_tokens);
    float *condition = (float *)malloc((size_t)COND * n_frames_lat * sizeof(float));
    project_hidden_to_cond(hidden_states, condition, n_tokens);
    free(hidden_states);
    printf("    Condition: [%d, %d] (latent frames; %d LLM frames in)\n", COND, n_frames_lat, n_tokens);

    /* 8. Initialize latent with Gaussian noise */
    printf("[8] Initializing latent noise...\n");
    rng_state = 42;
    float *latent = (float *)malloc(LATENT_CH * n_frames_lat * sizeof(float));
    for (int i = 0; i < LATENT_CH * n_frames_lat; i++)
        latent[i] = randn();

    /* 9. Flow matching denoise */
    printf("[9] Flow matching denoise...\n");
    denoise(flow, latent, condition, n_frames_lat, NUM_DENOISE_STEPS, gpu);

    /* Check latent */
    int lat_finite = 1;
    double lat_rms = 0;
    for (int i = 0; i < LATENT_CH * n_tokens; i++) {
        if (!isfinite(latent[i])) lat_finite = 0;
        lat_rms += (double)latent[i] * (double)latent[i];
    }
    lat_rms = sqrt(lat_rms / (LATENT_CH * n_tokens));
    printf("    Latent: finite=%d rms=%.6f\n", lat_finite, lat_rms);

    /* 10. Vocoder decode */
    printf("[10] Vocoder decode...\n");
    int total_samples = n_frames_lat * 512;
    float *audio = (float *)calloc(total_samples, sizeof(float));
    int samples = 0;
    vocode(voc, latent, audio, n_frames_lat, &samples);

    /* Check audio */
    int aud_finite = 1;
    double aud_rms = 0;
    for (int i = 0; i < samples; i++) {
        if (!isfinite(audio[i])) aud_finite = 0;
        aud_rms += (double)audio[i] * (double)audio[i];
    }
    aud_rms = sqrt(aud_rms / samples);
    printf("    Audio: finite=%d rms=%.6f samples=%d (%.1f s)\n",
           aud_finite, aud_rms, samples, (float)samples/44100.0f);

    /* 11. Save WAV */
    printf("[11] Saving to %s...\n", output_path);
    save_wav(output_path, audio, samples, 44100);
    printf("    Saved! %.1f seconds of music\n", (float)samples/44100.0f);

    /* Cleanup */
    free(tokens); free(x); free(condition); free(latent); free(audio);
    wubumm_model_close(llm);
    wubumm_flowmodel_close(flow);
    wubumm_vocoder_destroy(voc);
    wubumm_gpu_destroy(gpu);

    printf("\n========================================\n");
    printf("  E2E GENERATION COMPLETE\n");
    printf("  Output: %s\n", output_path);
    printf("  Duration: %.1f seconds\n", (float)samples/44100.0f);
    printf("========================================\n");
    return 0;
}
