// qwen3_gqa_attention.slang — GQA Attention for Qwen3 text encoder
// Each workgroup processes one (query_pos, head) pair
// Uses local_size(128) for parallel reduction over head_dim
//
// Push: [seq_len, q_heads, kv_heads, hd]
// Buffer 0: Q [seq*q_heads*hd] float32
// Buffer 1: K [seq*kv_heads*hd] float32
// Buffer 2: V [seq*kv_heads*hd] float32
// Buffer 3: output [seq*q_heads*hd] float32
//
// Dispatch: (seq * q_heads, 1, 1) with local_size (128, 1, 1)

#version 450

layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;

layout(push_constant) uniform PushConstants {
    uint seq_len;
    uint q_heads;
    uint kv_heads;
    uint hd;
} pc;

layout(binding = 0) readonly buffer Q_BUF { float q[]; };
layout(binding = 1) readonly buffer K_BUF { float k[]; };
layout(binding = 2) readonly buffer V_BUF { float v[]; };
layout(binding = 3) writeonly buffer O_BUF { float oval[]; };

shared float s_scores[128];
shared float s_max[128];
shared float s_sum[128];

void main() {
    uint wg = gl_WorkGroupID.x;
    uint lid = gl_LocalInvocationID.x;
    uint total = pc.seq_len * pc.q_heads;
    if (wg >= total) return;

    uint pos = wg / pc.q_heads;
    uint h = wg % pc.q_heads;
    uint q_per_kv = pc.q_heads / pc.kv_heads;
    uint kv_h = h / q_per_kv;
    uint hd = pc.hd;
    float scale = 1.0 / sqrt(float(hd));

    // Phase 1: Compute attention scores (causal)
    // Each thread computes a subset of the dot products
    float max_score = -1e30;
    uint n_attend = pos + 1;
    if (n_attend > 128) n_attend = 128;

    for (uint ki = 0; ki < n_attend; ki++) {
        float s = 0.0;
        uint qbase = pos * pc.q_heads * hd + h * hd;
        uint kbase = ki * pc.kv_heads * hd + kv_h * hd;
        for (uint d = lid; d < hd; d += 128) {
            s += q[qbase + d] * k[kbase + d];
        }
        // Reduce within workgroup
        s_scores[lid] = s;
        barrier();
        // Tree reduction
        for (uint stride = 64; stride > 0; stride >>= 1) {
            if (lid < stride) s_scores[lid] += s_scores[lid + stride];
            barrier();
        }
        if (lid == 0) {
            s_scores[0] *= scale;
            s_max[ki] = s_scores[0];
        }
        barrier();
        if (lid == 0 && s_max[ki] > max_score) max_score = s_max[ki];
    }

    barrier();
    // Broadcast max_score to all threads
    if (lid == 0) s_max[0] = max_score;
    barrier();
    max_score = s_max[0];

    // Phase 2: Softmax (s_sum must start at 0: shared memory is uninitialized,
    // and accumulating into garbage made the softmax denominator nondeterministic)
    if (lid == 0) s_sum[0] = 0.0;
    barrier();
    float sum_exp = 0.0;
    for (uint ki = 0; ki < n_attend; ki++) {
        if (lid == 0) {
            s_scores[ki] = exp(s_max[ki] - max_score);
            s_sum[0] += s_scores[ki];
        }
        barrier();
    }
    if (lid == 0) s_sum[0] = 1.0 / s_sum[0];
    barrier();
    float inv_sum = s_sum[0];

    // Phase 3: Weighted sum of values
    uint obase = pos * pc.q_heads * hd + h * hd;
    for (uint d = lid; d < hd; d += 128) {
        float val = 0.0;
        for (uint ki = 0; ki < n_attend; ki++) {
            uint vbase = ki * pc.kv_heads * hd + kv_h * hd;
            val += s_scores[ki] * inv_sum * v[vbase + d];
        }
        oval[obase + d] = val;
    }
}
