// adaln_fixed.slang — AdaLN (Adaptive Layer Normalization) for H3 DiT
// Applies scale and shift from timestep embedding per-token:
//   output[row, col] = rmsnorm(x[row])[col] * (1 + gamma[row, col]) + beta[row, col]
//
// Push constants: [offset_x, offset_params, n_rows, hidden, mode]
//   mode 0: attention branch (uses shift_msa, scale_msa)
//   mode 1: MLP branch (uses shift_mlp, scale_mlp)
//
// Buffer 0: x [input/output, modified in-place, rows*hidden]
// Buffer 1: params [rows*hidden*2 — gamma and beta interleaved per row]
//
// Dispatch: (hidden/256, n_rows, 1) workgroups
// Each workgroup processes one row, 256 threads per row.

#version 450

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(push_constant) uniform PushConstants {
    uint offset_x;
    uint offset_params;
    uint n_rows;
    uint hidden;
    uint mode;
};

layout(set = 0, binding = 0) buffer Input { float x[]; };
layout(set = 0, binding = 1) buffer Params { float params[]; };

shared float s_sum[256];

void main() {
    uint col = gl_GlobalInvocationID.x;
    uint row = gl_GlobalInvocationID.y;
    
    if (row >= n_rows || col >= hidden) return;
    
    uint idx = row * hidden + col;
    float val = x[offset_x + idx];
    
    // Compute RMSNorm: sum of squares within this row
    s_sum[gl_LocalInvocationID.x] = val * val;
    barrier();
    
    // Tree reduction
    for (uint stride = 128; stride > 0; stride >>= 1) {
        if (gl_LocalInvocationID.x < stride)
            s_sum[gl_LocalInvocationID.x] += s_sum[gl_LocalInvocationID.x + stride];
        barrier();
    }
    
    float rms = sqrt(s_sum[0] / float(hidden) + 1e-6);
    float normalized = val / rms;
    
    // Apply AdaLN: gamma and beta from params
    // params layout: [row0_gamma_hidden, row0_beta_hidden, row1_gamma_hidden, ...]
    uint param_base = (row * hidden + col) * 2;
    float gamma = params[offset_params + param_base];
    float beta = params[offset_params + param_base + 1];
    
    // output = normalized * (1 + gamma) + beta
    x[offset_x + idx] = normalized * (1.0 + gamma) + beta;
}
