// h3_vae_qkv_post.slang -- deinterleave + per-head RMSNorm + split-half rope, all on the GPU.
//
// Replaces the CPU block in h3_vae_gpu_v3.c that currently does:
//     download qkv (44.2 MB) -> deinterleave -> rope -> qk-norm -> 3 uploads (44.2 MB)
// which measured 20 ms of CPU plus 88 MB of PCIe per block, and -- worse -- forced the block to break into
// TWO record batches because the CPU needed the results. One workgroup per (token, head); 64 threads cover the
// 64 head dims. Threads d < ROT/2 rotate the pair (d, d + ROT/2), which is the split-half pairing verified
// against the reference table (cos 1.000000 with it, 0.208 with consecutive pairing).
//
// Bindings: 0 qkv [N * 3*DIM]   1 q [N*DIM]   2 k [N*DIM]   3 v [N*DIM]   4 cos [N*ROT]   5 sin [N*ROT]
// Push: { N, DIM, HEADS, HD, ROT, eps_bits }   (eps passed as float bits to keep uint params)
[[vk::binding(0)]] StructuredBuffer<float> QKV;
[[vk::binding(1)]] RWStructuredBuffer<float> Q;
[[vk::binding(2)]] RWStructuredBuffer<float> K;
[[vk::binding(3)]] RWStructuredBuffer<float> V;
[[vk::binding(4)]] StructuredBuffer<float> COS;
[[vk::binding(5)]] StructuredBuffer<float> SIN;
[[vk::push_constant]] uint params[6];

#define TG 64
groupshared float sh_q[TG];
groupshared float sh_k[TG];

[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint N = params[0], DIM = params[1], HEADS = params[2], HD = params[3], ROT = params[4];
    float eps = asfloat(params[5]);
    uint s = gid.x;          // token
    uint h = gid.y;          // head
    uint d = gtid.x;         // lane within the head
    if (s >= N || h >= HEADS || d >= HD) return;

    const uint row = s * 3u * DIM + h * 3u * HD;
    float qv = QKV[row + d];
    float kv = QKV[row + HD + d];
    float vv = QKV[row + 2u * HD + d];
    V[s * DIM + h * HD + d] = vv;                    // v is copied untouched

    // per-head RMSNorm (elementwise_affine=False, qk_norm_scale = ones)
    sh_q[d] = qv * qv;
    sh_k[d] = kv * kv;
    GroupMemoryBarrierWithGroupSync();
    for (uint stride = TG / 2; stride > 0; stride >>= 1) {
        if (d < stride) { sh_q[d] += sh_q[d + stride]; sh_k[d] += sh_k[d + stride]; }
        GroupMemoryBarrierWithGroupSync();
    }
    float qs = 1.0 / sqrt(sh_q[0] / (float)HD + eps);
    float ks = 1.0 / sqrt(sh_k[0] / (float)HD + eps);
    qv *= qs;
    kv *= ks;

    // split-half rope over the first ROT dims: lane d < ROT/2 owns the pair (d, d + ROT/2)
    if (d < ROT / 2u) {
        uint dp = d + ROT / 2u;
        const uint row2 = s * 3u * DIM + h * 3u * HD;
        float qp = QKV[row2 + dp] * qs;
        float kp = QKV[row2 + HD + dp] * ks;
        float c = COS[s * ROT + d], sn = SIN[s * ROT + d];
        Q[s * DIM + h * HD + d] = qv * c - qp * sn;
        Q[s * DIM + h * HD + dp] = qv * sn + qp * c;
        K[s * DIM + h * HD + d] = kv * c - kp * sn;
        K[s * DIM + h * HD + dp] = kv * sn + kp * c;
    } else if (d >= ROT) {
        // dims beyond the rotated width pass through unrotated
        Q[s * DIM + h * HD + d] = qv;
        K[s * DIM + h * HD + d] = kv;
    }
}
