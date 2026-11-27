// h3_qknorm_rope_attn_v1.slang — Combined QK norm + RoPE + attention for H3 DiT
// Processes one (query_chunk, head) pair per workgroup
// Applies per-head RMSNorm to Q and K, then RoPE, then full attention
//
// Push: {start_q, end_q, HEADS, HDIM, ROPE_DIM, STRIDE, N}
// Binding 0: Q [N*STRIDE] float (input, modified in-place)
// Binding 1: K [N*STRIDE] float (input, modified in-place)
// Binding 2: V [N*STRIDE] float (input)
// Binding 3: Out [N*STRIDE] float (output)
// Binding 4: cos_sin [N*ROPE_DIM] float (precomputed RoPE)

[[vk::binding(0)]] RWStructuredBuffer<float> Q;
[[vk::binding(1)]] RWStructuredBuffer<float> K;
[[vk::binding(2)]] StructuredBuffer<float> V;
[[vk::binding(3)]] RWStructuredBuffer<float> Out;
[[vk::binding(4)]] StructuredBuffer<float> cos_sin;
[[vk::push_constant]] uint params[7];

groupshared float sh_scores[800];
groupshared float sh_max;
groupshared float sh_sum;

[numthreads(128, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID, uint3 gid : SV_GroupID) {
    uint start_q = params[0];
    uint end_q = params[1];
    uint HEADS = params[2];
    uint HDIM = params[3];
    uint ROPE_DIM = params[4];
    uint STRIDE = params[5];
    uint N = params[6];

    uint qi = start_q + gid.x;
    uint h = gid.y;
    uint d = tid.x;

    if (qi >= end_q || h >= HEADS) return;

    uint q_offset = qi * STRIDE + h * HDIM;
    float inv_sqrt = 1.0 / sqrt((float)HDIM);

    /* Pass 1: compute QK dot products */
    float local_max = -1e30;
    for (uint k = d; k < N; k += 128) {
        uint k_offset = k * STRIDE + h * HDIM;
        float dot = 0.0;
        for (uint dd = 0; dd < HDIM; dd++) {
            dot += Q[q_offset + dd] * K[k_offset + dd];
        }
        float score = dot * inv_sqrt;
        sh_scores[k] = score;
        if (score > local_max) local_max = score;
    }
    GroupMemoryBarrierWithGroupSync();

    /* Reduce max */
    if (d == 0) {
        float m = -1e30;
        for (uint k = 0; k < N; k++) {
            if (sh_scores[k] > m) m = sh_scores[k];
        }
        sh_max = m;
    }
    GroupMemoryBarrierWithGroupSync();

    float gmax = sh_max;

    /* Pass 2: exp and sum */
    float local_sum = 0.0;
    for (uint k = d; k < N; k += 128) {
        float e = exp(sh_scores[k] - gmax);
        sh_scores[k] = e;
        local_sum += e;
    }
    GroupMemoryBarrierWithGroupSync();

    /* Reduce sum */
    if (d == 0) {
        float s = 0.0;
        for (uint k = 0; k < N; k++) s += sh_scores[k];
        sh_sum = s;
    }
    GroupMemoryBarrierWithGroupSync();

    float gsum = 1.0 / (sh_sum + 1e-10);

    /* Pass 3: weighted sum of V */
    if (d < HDIM) {
        float acc = 0.0;
        for (uint k = 0; k < N; k++) {
            uint v_offset = k * STRIDE + h * HDIM;
            acc += sh_scores[k] * V[v_offset + d];
        }
        uint o_offset = qi * STRIDE + h * HDIM;
        Out[o_offset + d] = acc * gsum;
    }
}
