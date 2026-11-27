// h3_attention_v5.slang — Simple stable attention for H3
// N=800 tokens, HEADS=56, HDIM=128, STRIDE=7168
//
// Strategy: one workgroup per (query, head) pair
// Each workgroup computes full attention for one query token and one head
// Uses shared memory for scores, simple reduction
//
// Push: {N, HEADS, HDIM, STRIDE}
// Binding 0: Q [N*STRIDE] float
// Binding 1: K [N*STRIDE] float
// Binding 2: V [N*STRIDE] float
// Binding 3: Out [N*STRIDE] float

[[vk::binding(0)]] StructuredBuffer<float> Q;
[[vk::binding(1)]] StructuredBuffer<float> K;
[[vk::binding(2)]] StructuredBuffer<float> V;
[[vk::binding(3)]] RWStructuredBuffer<float> Out;
[[vk::push_constant]] uint params[4];

groupshared float sh_scores[800];
groupshared float sh_max;
groupshared float sh_sum;

[numthreads(128, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID, uint3 gid : SV_GroupID) {
    uint N = params[0];
    uint HEADS = params[1];
    uint HDIM = params[2];
    uint STRIDE = params[3];

    uint qi = gid.x;
    uint h = gid.y;
    uint d = tid.x;

    if (qi >= N || h >= HEADS) return;

    uint q_offset = qi * STRIDE + h * HDIM;
    float inv_sqrt = 1.0 / sqrt((float)HDIM);

    /* Pass 1: compute scores */
    float local_max = -1e30;
    for (uint k = d; k < N; k += 128) {
        uint k_offset = k * STRIDE + h * HDIM;
        float dot = 0.0;
        [unroll]
        for (uint dd = 0; dd < HDIM; dd++) {
            dot += Q[q_offset + dd] * K[k_offset + dd];
        }
        float score = dot * inv_sqrt;
        sh_scores[k] = score;
        if (score > local_max) local_max = score;
    }
    GroupMemoryBarrierWithGroupSync();

    /* Find global max via simple reduction */
    if (d == 0) {
        float m = -1e30;
        for (uint k = 0; k < N; k++) {
            if (sh_scores[k] > m) m = sh_scores[k];
        }
        sh_max = m;
    }
    GroupMemoryBarrierWithGroupSync();

    float gmax = sh_max;

    /* Pass 2: compute exp and sum */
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
