// h3_attention_v6_float4.slang — experimental 32-thread float4 variant.
// One workgroup = one query token x one head. Each thread handles 4 of the
// 128 feature dimensions, so Q/K/V loads are float4 and the QK reduction is
// one wave (WaveActiveSum) instead of 128 threads.
//
// Push: {start_q, end_q, HEADS, HDIM, STRIDE, N}
// Dispatch: (end_q-start_q) x HEADS workgroups, 32 threads each.

[[vk::binding(0)]] StructuredBuffer<float> Q;
[[vk::binding(1)]] StructuredBuffer<float> K;
[[vk::binding(2)]] StructuredBuffer<float> V;
[[vk::binding(3)]] RWStructuredBuffer<float> Out;
[[vk::push_constant]] uint params[6];

groupshared float sh_scores[1024];
groupshared float sh_partial;
groupshared float sh_max;
groupshared float sh_sum;

[numthreads(32, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID, uint3 gid : SV_GroupID) {
    uint start_q = params[0];
    uint end_q = params[1];
    uint HEADS = params[2];
    uint HDIM = params[3];
    uint STRIDE = params[4];
    uint N = params[5];

    uint qi = start_q + gid.x;
    uint h = gid.y;
    uint lane = tid.x;
    if (qi >= end_q || h >= HEADS) return;

    uint base = qi * STRIDE + h * HDIM + lane * 4;
    float inv_sqrt = 1.0 / sqrt((float)HDIM);

    /* Pass 1: QK with float4 loads and one-wave reduction. */
    for (uint k = 0; k < N && k < 1024; k++) {
        uint kbase = k * STRIDE + h * HDIM + lane * 4;
        float4 q4 = float4(Q[base], Q[base+1], Q[base+2], Q[base+3]);
        float4 k4 = float4(K[kbase], K[kbase+1], K[kbase+2], K[kbase+3]);
        float partial = dot(q4, k4) * inv_sqrt;
        float total = WaveActiveSum(partial);
        if (lane == 0) sh_partial = total;
        GroupMemoryBarrierWithGroupSync();
        float score = sh_partial;
        GroupMemoryBarrierWithGroupSync();
        if (lane == 0) sh_scores[k] = score;
        GroupMemoryBarrierWithGroupSync();
    }

    /* Max and sum: 32 threads split the k range. */
    if (lane == 0) {
        float m = -1e30;
        for (uint k = 0; k < N && k < 1024; k++) if (sh_scores[k] > m) m = sh_scores[k];
        sh_max = m;
    }
    GroupMemoryBarrierWithGroupSync();

    if (lane == 0) {
        float s = 0.0;
        for (uint k = 0; k < N && k < 1024; k++) {
            float e = exp(sh_scores[k] - sh_max);
            sh_scores[k] = e;
            s += e;
        }
        sh_sum = s;
    }
    GroupMemoryBarrierWithGroupSync();

    /* Pass 3: weighted V with float4 loads/stores. */
    float4 acc = float4(0,0,0,0);
    for (uint k = 0; k < N && k < 1024; k++) {
        uint vbase = k * STRIDE + h * HDIM + lane * 4;
        float4 v4 = float4(V[vbase], V[vbase+1], V[vbase+2], V[vbase+3]);
        acc += sh_scores[k] * v4;
    }
    acc /= (sh_sum + 1e-10);
    Out[base] = acc.x; Out[base+1] = acc.y; Out[base+2] = acc.z; Out[base+3] = acc.w;
}
