// h3_vae_softmax_rows.slang -- row-wise softmax for attention-as-GEMM.
//
// scores = Q @ K^T arrives as [N, N] per head. Each row is one query's distribution over all keys, so the
// softmax is per row. One workgroup per row: threads cooperatively find the max (pass 1), the sum of
// exp(x-max) (pass 2), then write the normalised probabilities (pass 3). Numerically the same
// max-subtracted form the existing attention shader uses, so scores stay comparable.
//
// Push: { N }               Binding 0: scores [N*N]      Binding 1: probs [N*N]
#define TG 256
[[vk::binding(0)]] StructuredBuffer<float> S;
[[vk::binding(1)]] RWStructuredBuffer<float> P;
[[vk::push_constant]] uint params[4];   // { stride (cols incl pad), asuint(scale), rows in this chunk, valid cols }

groupshared float sh[TG];

[numthreads(256, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint row = gid.x;
    uint N = params[0];
    float scale = asfloat(params[1]);   /* 1/sqrt(head_dim); without it the scores are sqrt(d)x too large */
    uint t = gtid.x;
    if (row >= params[2]) return;   /* rows in this chunk (chunked attention scratch reuse) */
    const uint base = row * N;

    // pass 1: max
    float m = -1.0e30;
    for (uint i = t; i < params[3]; i += TG) m = max(m, S[base + i] * scale);
    sh[t] = m;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = TG / 2; s > 0; s >>= 1) {
        if (t < s) sh[t] = max(sh[t], sh[t + s]);
        GroupMemoryBarrierWithGroupSync();
    }
    float gmax = sh[0];
    GroupMemoryBarrierWithGroupSync();

    // pass 2: sum of exp(x - max)
    float sum = 0.0;
    for (uint i2 = t; i2 < params[3]; i2 += TG) sum += exp(S[base + i2] * scale - gmax);
    sh[t] = sum;
    GroupMemoryBarrierWithGroupSync();
    for (uint s2 = TG / 2; s2 > 0; s2 >>= 1) {
        if (t < s2) sh[t] += sh[t + s2];
        GroupMemoryBarrierWithGroupSync();
    }
    float inv = 1.0 / sh[0];

    // pass 3: normalise
    for (uint i3 = t; i3 < params[3]; i3 += TG) P[base + i3] = exp(S[base + i3] * scale - gmax) * inv;
}
