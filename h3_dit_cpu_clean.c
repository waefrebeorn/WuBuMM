/* h3_dit_cpu.c — Clean CPU-only H3 DiT reference implementation.
 * Mirrors Wan2GP transformer.py DiTBlock.forward() exactly.
 * This is the golden reference to verify GPU shaders against.
 *
 * Pipeline per step:
 *   1. Compute time embedding (sinusoidal + linear + silu + linear)
 *   2. For each block:
 *      a. AdaLN: shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp
 *      b. Attention branch:
 *         - norm1(x) -> modulate(shift_msa, scale_msa) -> attention -> gate_msa * out
 *         - x += gated_residual
 *      c. MLP branch:
 *         - norm2(x) -> modulate(shift_mlp, scale_mlp) -> mlp(SwiGLU) -> gate_mlp * out
 *         - x += gated_residual
 *   3. Final layer: norm + modulate + video_out projection
 *   4. Euler step: video += velocity * (sigma - sigma_next)
 *
 * Build: cl /O2 /I../src h3_dit_cpu.c ../src/wubumm_safetensors.c /Fe:build/h3_dit_cpu.exe
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

#define M_PI 3.14159265358979323846

/* ---- Model dimensions (from checkpoint) ---- */
#define H   5376    /* hidden dim */
#define IH  21504   /* 3 * H (interleaved QKV) */
#define FD  14336   /* FFN intermediate */
#define HEADS 56
#define HDIM 128
#define LAYERS 50
#define VIDEO_CH 96  /* 24 * 1 * 2 * 2 */
#define TE  8       /* time embedding dim */

/* ---- Latent dimensions ---- */
#define LATENT_T 7
#define LATENT_H 16
#define LATENT_W 28
#define NUM_PATCHES (LATENT_T * LATENT_H * LATENT_W)  /* = 3136 */

/* ---- Safetensors loader (minimal) ---- */
typedef struct {
    void *data;
    size_t size;
    size_t data_offset;
    /* ... minimal fields ... */
} st_t;

/* We'll use the existing wubumm_safetensors.c for loading */
extern void* load_safetensors(const char *path, size_t *out_size);

/* ---- Helper: GEMM C = A * B^T ---- */
/* A: [M, K], B: [N, K], C: [M, N] */
static void gemm_tp(float *C, const float *A, const float *B, int M, int N, int K) {
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            float sum = 0.0f;
            for (int k = 0; k < K; k++) {
                sum += A[i * K + k] * B[j * K + k];
            }
            C[i * N + j] = sum;
        }
    }
}

/* ---- Helper: RMSNorm ---- */
static void rmsnorm(float *out, const float *x, const float *w, int n, float eps) {
    float sum_sq = 0.0f;
    for (int i = 0; i < n; i++) sum_sq += x[i] * x[i];
    float rms = sqrtf(sum_sq / n + eps);
    for (int i = 0; i < n; i++) out[i] = (x[i] / rms) * w[i];
}

/* ---- Helper: SiLU ---- */
static float silu(float x) { return x / (1.0f + expf(-x)); }

/* ---- Helper: SwiGLU ---- */
static void swiglu(float *out, const float *gate, const float *up, int n) {
    for (int i = 0; i < n; i++) out[i] = silu(gate[i]) * up[i];
}

/* ---- RoPE ---- */
static void apply_rope(float *q, float *k, int seq_len, int heads, int head_dim,
                       const float *cos_sin) {
    /* cos_sin: [seq_len, 2 * head_dim/2] = [seq_len, head_dim] */
    int pairs = head_dim / 2;
    for (int s = 0; s < seq_len; s++) {
        for (int h = 0; h < heads; h++) {
            float *qs = q[s * heads * head_dim + h * head_dim];
            float *ks = k[s * heads * head_dim + h * head_dim];
            const float *cs = cos_sin + s * head_dim;
            for (int p = 0; p < pairs; p++) {
                float cos_val = cs[p];
                float sin_val = cs[p + pairs];
                float q0 = qs[p], q1 = qs[p + pairs];
                float k0 = ks[p], k1 = ks[p + pairs];
                qs[p] = q0 * cos_val - q1 * sin_val;
                qs[p + pairs] = q0 * sin_val + q1 * cos_val;
                ks[p] = k0 * cos_val - k1 * sin_val;
                ks[p + pairs] = k0 * sin_val + k1 * cos_val;
            }
        }
    }
}

/* ---- Attention (per-head scaled dot-product) ---- */
static void attention(float *out, const float *q, const float *k, const float *v,
                      int seq_len, int heads, int head_dim) {
    float scale = 1.0f / sqrtf((float)head_dim);
    for (int h = 0; h < heads; h++) {
        /* Compute QK^T for this head */
        float *attn = (float*)malloc(seq_len * seq_len * sizeof(float));
        for (int i = 0; i < seq_len; i++) {
            for (int j = 0; j < seq_len; j++) {
                float dot = 0.0f;
                for (int d = 0; d < head_dim; d++) {
                    dot += q[i * heads * head_dim + h * head_dim + d] *
                           k[j * heads * head_dim + h * head_dim + d];
                }
                attn[i * seq_len + j] = dot * scale;
            }
        }
        /* Softmax per query */
        for (int i = 0; i < seq_len; i++) {
            float max_val = -1e30f;
            for (int j = 0; j < seq_len; j++) {
                if (attn[i * seq_len + j] > max_val) max_val = attn[i * seq_len + j];
            }
            float sum = 0.0f;
            for (int j = 0; j < seq_len; j++) {
                attn[i * seq_len + j] = expf(attn[i * seq_len + j] - max_val);
                sum += attn[i * seq_len + j];
            }
            for (int j = 0; j < seq_len; j++) attn[i * seq_len + j] /= sum;
        }
        /* Weighted sum of V */
        for (int i = 0; i < seq_len; i++) {
            for (int d = 0; d < head_dim; d++) {
                float sum = 0.0f;
                for (int j = 0; j < seq_len; j++) {
                    sum += attn[i * seq_len + j] *
                           v[j * heads * head_dim + h * head_dim + d];
                }
                out[i * heads * head_dim + h * head_dim + d] = sum;
            }
        }
        free(attn);
    }
}

/* ---- AdaLN modulation ---- */
static void modulate(float *x, const float *shift, const float *scale, int n) {
    for (int i = 0; i < n; i++) {
        x[i] = x[i] * (1.0f + scale[i]) + shift[i];
    }
}

/* ---- Gated residual: x += gate * branch ---- */
static void gated_residual(float *x, const float *gate, const float *branch, int n) {
    for (int i = 0; i < n; i++) {
        x[i] += gate[i] * branch[i];
    }
}

/* ---- Main DiT block (CPU) ---- */
static void dit_block(float *x, const float *temb,
                      const float *w_norm1, const float *w_qkv, const float *w_qk_scale,
                      const float *w_q_norm, const float *w_k_norm,
                      const float *w_out_proj, const float *w_out_scale,
                      const float *w_norm2,
                      const float *w_fc1, const float *w_fc1_scale,
                      const float *w_fc2, const float *w_fc2_scale,
                      const float *w_adaln_w, const float *w_adaln_b,
                      const float *cos_sin, int seq_len) {
    /* Compute AdaLN params from time embedding */
    /* adaln_proj: Linear(TE -> 6*H), then split into 6 params */
    float *adaln = (float*)calloc(6 * H, sizeof(float));
    for (int i = 0; i < 6 * H; i++) {
        float sum = w_adaln_b[i];
        for (int k = 0; k < TE; k++) {
            sum += w_adaln_w[i * TE + k] * temb[k];
        }
        adaln[i] = sum;
    }
    float *shift_msa = adaln;
    float *scale_msa = adaln + H;
    float *gate_msa = adaln + 2 * H;
    float *shift_mlp = adaln + 3 * H;
    float *scale_mlp = adaln + 4 * H;
    float *gate_mlp = adaln + 5 * H;

    /* ---- Attention branch ---- */
    /* norm1 */
    float *normed = (float*)malloc(seq_len * H * sizeof(float));
    for (int s = 0; s < seq_len; s++) {
        rmsnorm(normed + s * H, x + s * H, w_norm1, H, 1e-6f);
    }
    /* Modulate */
    for (int s = 0; s < seq_len; s++) {
        modulate(normed + s * H, shift_msa, scale_msa, H);
    }
    /* QKV projection: [seq_len, IH] = [seq_len, H] * [IH, H] */
    float *qkv = (float*)malloc(seq_len * IH * sizeof(float));
    gemm_tp(qkv, normed, w_qkv, seq_len, IH, H);
    free(normed);

    /* Split Q, K, V (interleaved: [3, H] per token) */
    float *q = (float*)malloc(seq_len * H * sizeof(float));
    float *k = (float*)malloc(seq_len * H * sizeof(float));
    float *v = (float*)malloc(seq_len * H * sizeof(float));
    /* Deinterleave: qkv is [seq_len, 3*H] with interleaved [q0,k0,v0, q1,k1,v1, ...] */
    for (int s = 0; s < seq_len; s++) {
        for (int h = 0; h < HEADS; h++) {
            for (int d = 0; d < HDIM; d++) {
                int qkv_idx = s * IH + h * 3 * HDIM + d;
                q[s * H + h * HDIM + d] = qkv[qkv_idx];
                k[s * H + h * HDIM + d] = qkv[qkv_idx + HDIM];
                v[s * H + h * HDIM + d] = qkv[qkv_idx + 2 * HDIM];
            }
        }
    }
    free(qkv);

    /* QK norm */
    for (int s = 0; s < seq_len; s++) {
        for (int h = 0; h < HEADS; h++) {
            rmsnorm(q + s * H + h * HDIM, q + s * H + h * HDIM, w_q_norm, HDIM, 1e-6f);
            rmsnorm(k + s * H + h * HDIM, k + s * H + h * HDIM, w_k_norm, HDIM, 1e-6f);
        }
    }

    /* RoPE */
    apply_rope(q, k, seq_len, HEADS, HDIM, cos_sin);

    /* Attention */
    float *attn_out = (float*)calloc(seq_len * H, sizeof(float));
    attention(attn_out, q, k, v, seq_len, HEADS, HDIM);
    free(q); free(k); free(v);

    /* Output projection: [seq_len, H] = [seq_len, H] * [H, H] */
    float *o = (float*)malloc(seq_len * H * sizeof(float));
    gemm_tp(o, attn_out, w_out_proj, seq_len, H, H);
    free(attn_out);

    /* Gated residual */
    for (int s = 0; s < seq_len; s++) {
        gated_residual(x + s * H, gate_msa, o + s * H, H);
    }
    free(o);

    /* ---- MLP branch ---- */
    /* norm2 */
    normed = (float*)malloc(seq_len * H * sizeof(float));
    for (int s = 0; s < seq_len; s++) {
        rmsnorm(normed + s * H, x + s * H, w_norm2, H, 1e-6f);
    }
    /* Modulate */
    for (int s = 0; s < seq_len; s++) {
        modulate(normed + s * H, shift_mlp, scale_mlp, H);
    }
    /* FC1: [seq_len, 2*FD] = [seq_len, H] * [2*FD, H] */
    float *fc1_out = (float*)malloc(seq_len * 2 * FD * sizeof(float));
    gemm_tp(fc1_out, normed, w_fc1, seq_len, 2 * FD, H);
    free(normed);

    /* Split gate and up */
    float *gate = (float*)malloc(seq_len * FD * sizeof(float));
    float *up = (float*)malloc(seq_len * FD * sizeof(float));
    for (int s = 0; s < seq_len; s++) {
        for (int i = 0; i < FD; i++) {
            gate[s * FD + i] = fc1_out[s * 2 * FD + i];
            up[s * FD + i] = fc1_out[s * 2 * FD + FD + i];
        }
    }
    free(fc1_out);

    /* SwiGLU */
    float *ff = (float*)malloc(seq_len * FD * sizeof(float));
    for (int s = 0; s < seq_len; s++) {
        swiglu(ff + s * FD, gate + s * FD, up + s * FD, FD);
    }
    free(gate); free(up);

    /* FC2: [seq_len, H] = [seq_len, FD] * [H, FD] */
    o = (float*)malloc(seq_len * H * sizeof(float));
    gemm_tp(o, ff, w_fc2, seq_len, H, FD);
    free(ff);

    /* Gated residual */
    for (int s = 0; s < seq_len; s++) {
        gated_residual(x + s * H, gate_mlp, o + s * H, H);
    }
    free(o);

    free(adaln);
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <checkpoint> <output.bin> [num_steps]\n", argv[0]);
        return 1;
    }
    const char *ckpt = argv[1];
    const char *out_path = argv[2];
    int num_steps = argc > 3 ? atoi(argv[3]) : 1;

    fprintf(stderr, "H3 DiT CPU reference\n");
    fprintf(stderr, "Checkpoint: %s\n", ckpt);
    fprintf(stderr, "Steps: %d\n", num_steps);

    /* TODO: Load weights from checkpoint */
    fprintf(stderr, "ERROR: Weight loading not yet implemented in this skeleton.\n");
    fprintf(stderr, "This is the architecture skeleton — needs safetensors loader integration.\n");
    return 1;
}
