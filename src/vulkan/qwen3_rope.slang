// qwen3_rope.slang — RoPE for Qwen3 text encoder
// Applies rotary position embeddings to Q and K buffers
// Each thread processes one (position, head, dim_pair) triple
//
// Q/K layout: [seq, heads, head_dim] flattened
// cos/sin layout: [seq, head_dim] (same for all heads)
//
// Push: [seq_len, heads, half_dim, pad]
// Buffer 0: Q [seq*heads*head_dim] float32 (in/out)
// Buffer 1: K [seq*heads*head_dim] float32 (in/out)
// Buffer 2: cos [seq*half_dim] float32
// Buffer 3: sin [seq*half_dim] float32
//
// Dispatch: (seq*heads*half_dim, 1, 1) with local_size (1, 1, 1)

#version 450

layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

layout(push_constant) uniform PushConstants {
    uint seq_len;
    uint heads;
    uint half_dim;
    uint pad;
} pc;

layout(binding = 0) buffer Q_BUF { float q[]; };
layout(binding = 1) buffer K_BUF { float k[]; };
layout(binding = 2) buffer COS_BUF { float cos_tbl[]; };
layout(binding = 3) buffer SIN_BUF { float sin_tbl[]; };

void main() {
    uint idx = gl_GlobalInvocationID.x;
    uint total = pc.seq_len * pc.heads * pc.half_dim;
    if (idx >= total) return;

    uint per_head = pc.heads * pc.half_dim;
    uint pos = idx / per_head;
    uint remainder = idx % per_head;
    uint h = remainder / pc.half_dim;
    uint d = remainder % pc.half_dim;
    uint hd = pc.half_dim * 2;

    uint q_base = pos * pc.heads * hd + h * hd;
    uint d0 = d;
    uint d1 = d + pc.half_dim;

    float c = cos_tbl[pos * pc.half_dim + d];
    float s = sin_tbl[pos * pc.half_dim + d];

    float q0 = q[q_base + d0];
    float q1 = q[q_base + d1];
    q[q_base + d0] = q0 * c - q1 * s;
    q[q_base + d1] = q0 * s + q1 * c;

    float k0 = k[q_base + d0];
    float k1 = k[q_base + d1];
    k[q_base + d0] = k0 * c - k1 * s;
    k[q_base + d1] = k0 * s + k1 * c;
}
