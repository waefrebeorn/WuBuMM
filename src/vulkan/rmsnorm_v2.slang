// rmsnorm_v2.slang — RMSNorm for arbitrary hidden dimensions
// Processes one row per workgroup, uses shared memory for reduction
// Each workgroup has 256 threads, processes up to 4096 elements per row
//
// Push constants: [n_rows, hidden, pad]
// Buffer 0: x [input/output, rows*hidden]
// Buffer 1: weight [hidden]
//
// Dispatch: (n_rows, 1, 1) workgroups
// Each workgroup processes one row

#version 450

layout(local_size_x = 256) in;

layout(push_constant) uniform PushConstants {
    uint n_rows;
    uint hidden;
    uint pad;
};

layout(set = 0, binding = 0) buffer Input { float x[]; };
layout(set = 0, binding = 1) buffer Weight { float w[]; };

shared float s_sum[256];

void main() {
    uint row = gl_WorkGroupID.x;
    uint lid = gl_LocalInvocationID.x;
    
    if (row >= n_rows) return;
    
    uint base = row * hidden;
    
    // Compute sum of squares (each thread handles multiple elements)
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
    
    float rms = sqrt(s_sum[0] / float(hidden) + 1e-6);
    
    // Apply normalization and weight
    for (uint i = lid; i < hidden; i += 256) {
        x[base + i] = (x[base + i] / rms) * w[i];
    }
}
