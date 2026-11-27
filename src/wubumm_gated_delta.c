/*
 * wubumm_gated_delta.c — Gated DeltaNet linear attention kernel for Qwen3.5-0.8B.
 *
 * Replaces the KV cache with a fixed-size recurrent state S[h][head_dim][head_dim].
 * Algorithm (per token t, per head h):
 *   1. L2-normalize Q and K
 *   2. alpha = exp(-A_log[h]) * softplus(W_alpha(x) + dt_bias[h])   // decay gate
 *   3. beta  = sigmoid(W_beta(x))                                     // write strength
 *   4. S = S * alpha                                                  // decay old state
 *   5. kv_mem = S^T @ k          (what we already "know" about this key)
 *   6. delta = (v - kv_mem) * beta  (correct the mistake, gated)
 *   7. S = S + k * delta^T          (write the correction, outer product)
 *   8. y = S^T @ q                  (read with query)
 *   9. RMSNorm(y) -> SiLU(gate) -> out_proj
 *
 * Qwen3.5-0.8B config:
 *   hidden=1024, layers=24, full_attention_interval=4
 *   Linear attn layers (18 of 24):
 *     num_key_heads=16, num_value_heads=16, head_dim=128
 *     BUT hidden=1024 -> linear attn projects to kd*kvh + qd*qh + vd*vh + gates
 *   Full attn layers (6 of 24):
 *     num_attention_heads=8, num_key_value_heads=2, head_dim=256
 *
 * For Music3's use case (the 0.8B replaces the 8B Global LLM), we only need
 * the forward pass for inference. Training is done externally.
 */
#include "wubumm_gated_delta.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

/* ---- L2 normalize along last dim ---- */
static void l2norm(float *x, int n, int dim) {
    for (int i = 0; i < n; i++) {
        float sq = 0.0f;
        for (int d = 0; d < dim; d++) sq += x[i*dim+d] * x[i*dim+d];
        float inv = 1.0f / sqrtf(sq + 1e-6f);
        for (int d = 0; d < dim; d++) x[i*dim+d] *= inv;
    }
}

/* ---- RMSNorm (in-place along last dim) ---- */
static void rmsnorm(float *x, const float *weight, int n, int dim, float eps) {
    for (int i = 0; i < n; i++) {
        float sq = 0.0f;
        for (int d = 0; d < dim; d++) sq += x[i*dim+d] * x[i*dim+d];
        float inv = 1.0f / sqrtf(sq / dim + eps);
        for (int d = 0; d < dim; d++) x[i*dim+d] *= inv * weight[d];
    }
}

/* ---- Sigmoid ---- */
static inline float sigmoidf(float x) {
    return 1.0f / (1.0f + expf(-x));
}

/* ---- Softplus ---- */
static inline float softplusf(float x) {
    return logf(1.0f + expf(x));
}

/*
 * gated_delta_forward — process one layer for one token
 *
 * x: [1, hidden_dim] input
 * S: [num_kv_heads, head_dim, head_dim] recurrent state (modified in-place)
 * out: [1, hidden_dim] output
 *
 * Weights (all F32):
 *   wq: [q_dim, hidden]    where q_dim = num_q_heads * qk_head_dim
 *   wk: [kv_dim_qk, hidden] where kv_dim_qk = num_kv_heads * qk_head_dim
 *   wv: [kv_dim_v, hidden]  where kv_dim_v = num_kv_heads * v_head_dim
 *   w_gate: [gate_dim, hidden]
 *   w_beta: [kv_dim_v, hidden]
 *   w_alpha: [num_kv_heads, hidden]
 *   A_log: [num_kv_heads]
 *   dt_bias: [num_kv_heads]
 *   out_proj: [hidden, gate_dim]
 *   norm_weight: [v_head_dim]
 */
void gated_delta_forward(
    const float *x, float *S, float *out,
    /* weights */
    const float *wq, const float *wk, const float *wv,
    const float *w_gate, const float *w_beta, const float *w_alpha,
    const float *A_log, const float *dt_bias,
    const float *out_proj, const float *norm_weight,
    /* scratch (caller allocates) */
    float *q_buf, float *k_buf, float *v_buf,
    float *gate_buf, float *beta_buf,
    /* dims */
    int hidden, int num_kv_heads, int qk_head_dim, int v_head_dim,
    int gate_dim)
{
    /* 1. Project Q, K, V */
    /* q_buf: [num_kv_heads, qk_head_dim] (for simplicity, num_q_heads = num_kv_heads in Qwen3.5-0.8B linear layers) */
    for (int h = 0; h < num_kv_heads; h++) {
        for (int d = 0; d < qk_head_dim; d++) {
            float s = 0.0f;
            for (int i = 0; i < hidden; i++)
                s += wq[(h * qk_head_dim + d) * hidden + i] * x[i];
            q_buf[h * qk_head_dim + d] = s;
        }
    }
    for (int h = 0; h < num_kv_heads; h++) {
        for (int d = 0; d < qk_head_dim; d++) {
            float s = 0.0f;
            for (int i = 0; i < hidden; i++)
                s += wk[(h * qk_head_dim + d) * hidden + i] * x[i];
            k_buf[h * qk_head_dim + d] = s;
        }
    }
    for (int h = 0; h < num_kv_heads; h++) {
        for (int d = 0; d < v_head_dim; d++) {
            float s = 0.0f;
            for (int i = 0; i < hidden; i++)
                s += wv[(h * v_head_dim + d) * hidden + i] * x[i];
            v_buf[h * v_head_dim + d] = s;
        }
    }

    /* 2. Project gates */
    for (int d = 0; d < gate_dim; d++) {
        float s = 0.0f;
        for (int i = 0; i < hidden; i++)
            s += w_gate[d * hidden + i] * x[i];
        gate_buf[d] = s;
    }
    for (int h = 0; h < num_kv_heads; h++) {
        for (int d = 0; d < v_head_dim; d++) {
            float s = 0.0f;
            for (int i = 0; i < hidden; i++)
                s += w_beta[(h * v_head_dim + d) * hidden + i] * x[i];
            beta_buf[h * v_head_dim + d] = sigmoidf(s);
        }
    }

    /* 3. L2 normalize Q and K */
    l2norm(q_buf, num_kv_heads, qk_head_dim);
    l2norm(k_buf, num_kv_heads, qk_head_dim);

    /* 4. Per-head: delta rule update + read */
    /* y accumulates per-head outputs, then gated */
    float *y_buf = out; /* reuse out as scratch for y */

    for (int h = 0; h < num_kv_heads; h++) {
        float *Sh = S + h * v_head_dim * qk_head_dim; /* [v_head_dim, qk_head_dim] */
        float *qh = q_buf + h * qk_head_dim;
        float *kh = k_buf + h * qk_head_dim;
        float *vh = v_buf + h * v_head_dim;
        float *bh = beta_buf + h * v_head_dim;

        /* alpha decay: alpha = exp(-A_log) * softplus(W_alpha(x) + dt_bias) */
        float alpha_proj = 0.0f;
        for (int i = 0; i < hidden; i++)
            alpha_proj += w_alpha[h * hidden + i] * x[i];
        float alpha = expf(-A_log[h]) * softplusf(alpha_proj + dt_bias[h]);

        /* Decay state: S = S * alpha */
        for (int i = 0; i < v_head_dim * qk_head_dim; i++)
            Sh[i] *= alpha;

        /* kv_mem = Sh^T @ kh  -> [v_head_dim] */
        float kv_mem[128]; /* v_head_dim max */
        for (int vd = 0; vd < v_head_dim; vd++) {
            float s = 0.0f;
            for (int kd = 0; kd < qk_head_dim; kd++)
                s += Sh[vd * qk_head_dim + kd] * kh[kd];
            kv_mem[vd] = s;
        }

        /* delta = (v - kv_mem) * beta, then write + read in one pass */
        for (int vd = 0; vd < v_head_dim; vd++) {
            float delta = (vh[vd] - kv_mem[vd]) * bh[vd];
            /* Write: Sh += kh * delta  (outer product column) */
            for (int kd = 0; kd < qk_head_dim; kd++)
                Sh[vd * qk_head_dim + kd] += kh[kd] * delta;
        }

        /* Read: y_h = Sh^T @ qh */
        for (int vd = 0; vd < v_head_dim; vd++) {
            float s = 0.0f;
            for (int kd = 0; kd < qk_head_dim; kd++)
                s += Sh[vd * qk_head_dim + kd] * qh[kd];
            y_buf[h * v_head_dim + vd] = s;
        }
    }

    /* 5. RMSNorm per head on y */
    for (int h = 0; h < num_kv_heads; h++)
        rmsnorm(y_buf + h * v_head_dim, norm_weight, 1, v_head_dim, 1e-6f);

    /* 6. SiLU(gate) * y  — silu(x) = x * sigmoid(x) */
    for (int d = 0; d < gate_dim; d++) {
        float g = gate_buf[d];
        y_buf[d] *= g * sigmoidf(g);
    }

    /* 7. Output projection: out = out_proj @ y */
    for (int i = 0; i < hidden; i++) {
        float s = 0.0f;
        for (int d = 0; d < gate_dim; d++)
            s += out_proj[i * gate_dim + d] * y_buf[d];
        out[i] = s;
    }
}
