// h3_attention_v6_4q.slang — 4 query tokens per workgroup, 512 threads.
// K and V rows are loaded once per k and reused by all 4 queries.
// Uses SV_GroupThreadID for the local lane (SV_DispatchThreadID would include
// gid.x*512 and break every group after the first).
//
// Push: {start_q, end_q, HEADS, HDIM, STRIDE, N}
// Dispatch: ((end_q-start_q+3)/4) x HEADS workgroups, 512 threads each.

[[vk::binding(0)]] StructuredBuffer<float> Q;
[[vk::binding(1)]] StructuredBuffer<float> K;
[[vk::binding(2)]] StructuredBuffer<float> V;
[[vk::binding(3)]] RWStructuredBuffer<float> Out;
[[vk::push_constant]] uint params[6];

#define QB 4
#define TD 128
groupshared float sh_scores[QB][1024];
groupshared float sh_k[TD];
groupshared float sh_v[TD];
groupshared float sh_partial[QB][4];
groupshared float sh_max[QB];
groupshared float sh_sum[QB];

[numthreads(QB * TD, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID) {
    uint start_q = params[0];
    uint end_q = params[1];
    uint HEADS = params[2];
    uint HDIM = params[3];
    uint STRIDE = params[4];
    uint N = params[5];

    uint local = ltid.x;
    uint qbase = start_q + gid.x * QB;
    uint h = gid.y;
    uint qsub = local / TD;
    uint d = local % TD;
    uint qi = qbase + qsub;
    bool live = (qi < end_q) && (h < HEADS) && (d < HDIM);
    float inv_sqrt = 1.0 / sqrt((float)HDIM);

    for (uint k = 0; k < N && k < 1024; k++) {
        uint kv_off = k * STRIDE + h * HDIM + d;
        if (d < TD) {
            sh_k[d] = K[kv_off];
            sh_v[d] = V[kv_off];
        }
        GroupMemoryBarrierWithGroupSync();

        float partial = live ? Q[qi * STRIDE + h * HDIM + d] * sh_k[d] : 0.0;
        float wave_sum = WaveActiveSum(partial);
        uint lane = local & 31;
        uint wave_in_q = (local & (TD - 1)) >> 5;
        if (lane == 0) sh_partial[qsub][wave_in_q] = wave_sum;
        GroupMemoryBarrierWithGroupSync();

        if (d == 0 && qi < end_q) {
            float s = 0.0;
            for (uint w = 0; w < 4; w++) s += sh_partial[qsub][w];
            sh_scores[qsub][k] = s * inv_sqrt;
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (d == 0 && qi < end_q) {
        float m = -1e30;
        for (uint k = 0; k < N && k < 1024; k++)
            if (sh_scores[qsub][k] > m) m = sh_scores[qsub][k];
        sh_max[qsub] = m;
    }
    GroupMemoryBarrierWithGroupSync();

    if (d == 0 && qi < end_q) {
        float s = 0.0;
        for (uint k = 0; k < N && k < 1024; k++) {
            float e = exp(sh_scores[qsub][k] - sh_max[qsub]);
            sh_scores[qsub][k] = e;
            s += e;
        }
        sh_sum[qsub] = s;
    }
    GroupMemoryBarrierWithGroupSync();

    float acc = 0.0;
    for (uint k = 0; k < N && k < 1024; k++) {
        uint kv_off = k * STRIDE + h * HDIM + d;
        if (d < TD) sh_v[d] = V[kv_off];
        GroupMemoryBarrierWithGroupSync();
        if (live) acc += sh_scores[qsub][k] * sh_v[d];
        GroupMemoryBarrierWithGroupSync();
    }
    if (live) Out[qi * STRIDE + h * HDIM + d] = acc / (sh_sum[qsub] + 1e-10);
}
