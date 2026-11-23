// h3_attention_v6_tiled.slang — FA2-class tiled online softmax for H3.
// One workgroup = 8 query tokens x one head, 128 threads.
// Q tile 8x128, K/V tiles 32x128, so each K/V row is loaded once and reused
// by 8 queries. Shared memory ~49KB (fits sm75 64KB limit).
//
// Push: {start_q, end_q, HEADS, HDIM, STRIDE, N}
// Dispatch: ((end_q-start_q+7)/8) x HEADS workgroups, 128 threads each.

[[vk::binding(0)]] StructuredBuffer<float> Q;
[[vk::binding(1)]] StructuredBuffer<float> K;
[[vk::binding(2)]] StructuredBuffer<float> V;
[[vk::binding(3)]] RWStructuredBuffer<float> Out;
[[vk::push_constant]] uint params[6];

#define BQ 8
#define BK 32
#define HD 128
groupshared float sh_q[BQ][HD];
groupshared float sh_k[BK][HD];
groupshared float sh_v[BK][HD];
groupshared float sh_scores[BQ][BK];
groupshared float sh_m[BQ], sh_l[BQ], sh_scale[BQ];

[numthreads(128, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID) {
    uint start_q = params[0];
    uint end_q = params[1];
    uint HEADS = params[2];
    uint HDIM = params[3];
    uint STRIDE = params[4];
    uint N = params[5];
    uint local = ltid.x;
    uint qbase = start_q + gid.x * BQ;
    uint h = gid.y;
    uint q = local / 16;
    uint d0 = (local % 16) * 8;

    /* Load Q tile: 1024 floats, 8 per thread. */
    for (uint i = local; i < BQ * HD; i += 128) {
        uint qq = i / HD, dd = i % HD;
        uint qi = qbase + qq;
        sh_q[qq][dd] = (qi < end_q) ? Q[qi * STRIDE + h * HD + dd] : 0.0;
    }

    float m[BQ], l[BQ];
    float acc[8];
    for (uint j = 0; j < BQ; j++) { m[j] = -1e30; l[j] = 0.0; }
    for (uint j = 0; j < 8; j++) acc[j] = 0.0;
    GroupMemoryBarrierWithGroupSync();

    float inv_sqrt = 1.0 / sqrt((float)HDIM);

    for (uint kb = 0; kb < N; kb += BK) {
        /* Load K/V tile: 4096 floats each, 32 per thread. */
        for (uint i = local; i < BK * HD; i += 128) {
            uint kk = i / HD, dd = i % HD;
            uint ki = kb + kk;
            if (ki < N) {
                uint off = ki * STRIDE + h * HD + dd;
                sh_k[kk][dd] = K[off];
                sh_v[kk][dd] = V[off];
            } else {
                sh_k[kk][dd] = 0.0;
                sh_v[kk][dd] = 0.0;
            }
        }
        GroupMemoryBarrierWithGroupSync();

        /* Scores: 256 entries, 2 per thread. */
        for (uint s = local; s < BQ * BK; s += 128) {
            uint qq = s / BK, kk = s % BK;
            float dot = 0.0;
            for (uint dd = 0; dd < HD; dd++) dot += sh_q[qq][dd] * sh_k[kk][dd];
            sh_scores[qq][kk] = (kb + kk < N) ? dot * inv_sqrt : -1e30;
        }
        GroupMemoryBarrierWithGroupSync();

        /* Tile max per query, 8 threads in parallel. */
        if (local < BQ) {
            float mx = -1e30;
            for (uint kk = 0; kk < BK; kk++) mx = max(mx, sh_scores[local][kk]);
            float scale = exp(m[local] - mx);
            sh_scale[local] = scale;
            m[local] = mx;
            sh_m[local] = mx;
            l[local] *= scale;
        }
        GroupMemoryBarrierWithGroupSync();

        /* Exponentials and tile sum per query. */
        if (local < BQ) {
            float sum = 0.0;
            for (uint kk = 0; kk < BK; kk++) {
                float e = exp(sh_scores[local][kk] - sh_m[local]);
                sh_scores[local][kk] = e;
                sum += e;
            }
            l[local] += sum;
            sh_l[local] = l[local];
        }
        GroupMemoryBarrierWithGroupSync();

        /* Rescale previous accumulators, then add P@V for this tile. */
        float sc = sh_scale[q];
        for (uint j = 0; j < 8; j++) acc[j] *= sc;
        for (uint kk = 0; kk < BK; kk++) {
            float p = sh_scores[q][kk];
            for (uint j = 0; j < 8; j++) acc[j] += p * sh_v[kk][d0 + j];
        }
        GroupMemoryBarrierWithGroupSync();
    }

    uint qi = qbase + q;
    if (qi < end_q && h < HEADS) {
        uint off = qi * STRIDE + h * HD + d0;
        float inv = 1.0 / (sh_l[q] + 1e-10);
        for (uint j = 0; j < 8; j++) Out[off + j] = acc[j] * inv;
    }
}
