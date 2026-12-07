#version 450
// h3_gnorm3d_apply — per-frame GroupNorm apply + optional SiLU (fused: every norm use in the
// FCN encoder is immediately followed by silu in the reference). y = silu((x-mean)*rstd*w+b)
// or without silu when push.silu == 0. One thread per element.

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0) buffer BufX    { float inp[]; };
layout(set = 0, binding = 1) buffer BufMean { float mean[]; };
layout(set = 0, binding = 2) buffer BufRstd { float rstd[]; };
layout(set = 0, binding = 3) buffer BufW    { float gw[]; };
layout(set = 0, binding = 4) buffer BufB    { float gb[]; };
layout(set = 0, binding = 5) buffer BufOut  { float outp[]; };

layout(push_constant) uniform Push {
    uint C, T, H, W, groups, silu, total;
} pc;

float silu_f(float x) { return x / (1.0 + exp(-x)); }

void main() {
    uint idx = gl_GlobalInvocationID.x;
    if (idx >= pc.total) return;
    uint hwTotal = pc.H * pc.W;
    uint c = idx / (pc.T * hwTotal);
    uint rem = idx % (pc.T * hwTotal);
    uint t = rem / hwTotal;
    uint g = c / (pc.C / pc.groups);
    uint tg = t * pc.groups + g;
    float v = (inp[idx] - mean[tg]) * rstd[tg] * gw[c] + gb[c];
    outp[idx] = (pc.silu != 0u) ? silu_f(v) : v;
}
