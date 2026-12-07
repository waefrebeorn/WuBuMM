#version 450
// h3_gnorm3d_stats — per-frame GroupNorm statistics (TemporalIsolatedGroupNorm: stats over
// (channels-in-group x H x W) for each (frame, group); eps=1e-6, biased variance).
// One workgroup per (t, group): strided loop + shared reduction. Deterministic sum order
// within a workgroup (tree reduction) -- not torch-identical order, ~1e-7 rel, fine for the
// cos>=0.999 gate (decoder parity here is cosine, not md5: fp16 weights + f32 sums).

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0) buffer BufX    { float inp[]; };
layout(set = 0, binding = 1) buffer BufMean { float mean[]; };
layout(set = 0, binding = 2) buffer BufRstd { float rstd[]; };

layout(push_constant) uniform Push {
    uint C, T, H, W, groups;
} pc;

shared float s_sum[256];
shared float s_sq[256];

void main() {
    uint tg = gl_GlobalInvocationID.x >> 8u;   // workgroup index (local_size_x = 256 fixed above)
    uint t = tg / pc.groups;
    uint g = tg % pc.groups;
    uint cpg = pc.C / pc.groups;
    uint lid = gl_LocalInvocationID.x;

    float sum = 0.0, sq = 0.0;
    uint total = cpg * pc.H * pc.W;
    for (uint i = lid; i < total; i += 256u) {
        uint c = g * cpg + i / (pc.H * pc.W);
        uint hw = i % (pc.H * pc.W);
        float v = inp[(c * pc.T + t) * pc.H * pc.W + hw];
        sum += v;
        sq += v * v;
    }
    s_sum[lid] = sum;
    s_sq[lid] = sq;
    barrier();
    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (lid < stride) { s_sum[lid] += s_sum[lid + stride]; s_sq[lid] += s_sq[lid + stride]; }
        barrier();
    }
    if (lid == 0u) {
        float m = s_sum[0] / float(total);
        float var = max(s_sq[0] / float(total) - m * m, 0.0);
        mean[tg] = m;
        rstd[tg] = 1.0 / sqrt(var + 1e-6);
    }
}
