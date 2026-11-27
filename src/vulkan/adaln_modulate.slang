// adaln_modulate.slang — Apply AdaLN modulation: output = rmsnorm(x) * gamma + beta
// One row per workgroup, arbitrary hidden dimension
//
// Push constants: [offset_x, offset_gamma, offset_beta, n_rows, hidden]
// Buffer 0: x [input/output, rows*hidden]
// Buffer 1: gamma [hidden]
// Buffer 2: beta [hidden]
//
// Dispatch: (n_rows, 1, 1) workgroups

#version 450

layout(local_size_x = 256) in;

layout(push_constant) uniform PushConstants {
    uint offset_x;
    uint offset_gamma;
    uint offset_beta;
    uint n_rows;
    uint hidden;
};

layout(set = 0, binding = 0) buffer Input { float x[]; };
layout(set = 0, binding = 1) buffer GammaBuf { float gamma[]; };
layout(set = 0, binding = 2) buffer BetaBuf { float beta[]; };

shared float s_sum[256];

void main() {
    uint row = gl_WorkGroupID.x;
    uint lid = gl_LocalInvocationID.x;
    
    if (row >= n_rows) return;
    
    uint base = row * hidden + offset_x;
    
    // Compute sum of squares
    float sum = 0.0;
    for (uint i = lid; i < hidden; i += 256) {
        float val = x[base + i];
        sum += val * val;
    }
    s_sum[lid] = sum;
    barrier();
    
    // Tree reduction
    for (uint stride = 128; stride > 0; stride >>= 1) {
        if (lid < stride)
            s_sum[lid] += s_sum[lid + stride];
        barrier();
    }
    
    float rms = sqrt(s_sum[0] / float(hidden) + 1e-5);
    
    // Apply modulation: output = (1 + gamma) * (x / rms) + beta
    for (uint i = lid; i < hidden; i += 256) {
        x[base + i] = (1.0 + gamma[offset_gamma + i]) * (x[base + i] / rms) + beta[offset_beta + i];
    }
}
