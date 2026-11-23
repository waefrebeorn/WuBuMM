// h3_attention_v6.slang — Chunked attention for H3 with TDR avoidance
// N=800 tokens, HEADS=56, HDIM=128, STRIDE=7168
//
// Push: {start_q, end_q, HEADS, HDIM, STRIDE, N}
// Binding 0: Q [N*STRIDE] float
// Binding 1: K [N*STRIDE] float
// Binding 2: V [N*STRIDE] float
// Binding 3: Out [N*STRIDE] float
//
// Each dispatch processes [start_q, end_q) query tokens × all heads
// Dispatch: (end_q - start_q) × HEADS workgroups, 128 threads each

[[vk::binding(0)]] StructuredBuffer<float> Q;
[[vk::binding(1)]] StructuredBuffer<float> K;
[[vk::binding(2)]] StructuredBuffer<float> V;
[[vk::binding(3)]] RWStructuredBuffer<float> Out;
[[vk::push_constant]] uint params[6];

groupshared float sh_scores[1024];
groupshared float sh_partial[128];
groupshared float sh_max;
groupshared float sh_sum;

[numthreads(128, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID, uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID) {
    uint start_q = params[0];
    uint end_q = params[1];
    uint HEADS = params[2];
    uint HDIM = params[3];
    uint STRIDE = params[4];
    uint N = params[5];

    uint qi = start_q + gid.x;
    uint h = gid.y;
    uint d = ltid.x;

    if (qi >= end_q || h >= HEADS) return;

    uint q_offset = qi * STRIDE + h * HDIM;
    float inv_sqrt = 1.0 / sqrt((float)HDIM);

    /* Pass 1: compute QK dot products */
    float local_max = -1e30;
    for (uint k = d; k < N; k += 128) {
        uint k_offset = k * STRIDE + h * HDIM;
        float dot = 0.0;
        for (uint dd = 0; dd < HDIM; dd++) dot += Q[q_offset + dd] * K[k_offset + dd];
        float score = dot * inv_sqrt;
        sh_scores[k] = score;
        if (score > local_max) local_max = score;
    }
    GroupMemoryBarrierWithGroupSync();

    /* Parallel max reduction over the 128 per-thread maxima. */
    sh_partial[d] = local_max;
    GroupMemoryBarrierWithGroupSync();
    for (uint stride = 64; stride > 0; stride >>= 1) {
        if (d < stride) sh_partial[d] = max(sh_partial[d], sh_partial[d + stride]);
        GroupMemoryBarrierWithGroupSync();
    }
    if (d == 0) sh_max = sh_partial[0];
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

    /* Parallel sum reduction. */
    sh_partial[d] = local_sum;
    GroupMemoryBarrierWithGroupSync();
    for (uint stride = 64; stride > 0; stride >>= 1) {
        if (d < stride) sh_partial[d] += sh_partial[d + stride];
        GroupMemoryBarrierWithGroupSync();
    }
    if (d == 0) sh_sum = sh_partial[0];
    GroupMemoryBarrierWithGroupSync();

    float gsum = 1.0 / (sh_sum + 1e-10);

    /* Pass 3: weighted sum of V, write output */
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
