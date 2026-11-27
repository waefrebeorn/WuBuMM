// aladn.slang — AdaLN (Adaptive Layer Normalization) for H3 DiT
// Applies scale and shift from timestep embedding:
//   output = rmsnorm(x) * (1 + gamma) + beta
//   where [gamma, beta] come from adaln_proj(SiLU(temb))
//
// Push constants: [offset_x, offset_params, n_elements, mode]
//   mode 0: apply gamma only (attention branch: gamma = scale_msa, beta = shift_msa)
//   mode 1: apply gamma and beta (MLP branch: gamma = scale_mlp, beta = shift_mlp)
//
// Buffer 0: x [input/output, modified in-place]
// Buffer 1: params [gamma, beta pairs — 2*hidden per entry]

#version 450

layout(local_size_x = 256) in;

layout(push_constant) uniform PushConstants {
    uint offset_x;
    uint offset_params;
    uint n_elements;
    uint mode;
};

layout(set = 0, binding = 0) buffer Input { float x[]; };
layout(set = 0, binding = 1) buffer Params { float params[]; };

shared float s_sum[256];

void main() {
    uint gid = gl_GlobalInvocationID.x;
    uint lid = gl_LocalInvocationID.x;
    uint hidden = gl_WorkGroupSize.x;  // 256 (or actual hidden dim)
    
    uint row = gid / hidden;
    uint col = gid % hidden;
    
    if (gid >= n_elements) return;
    
    // Load x value
    float val = x[gid];
    
    // Compute RMSNorm: sum of squares
    s_sum[lid] = val * val;
    barrier();
    
    // Reduce sum within workgroup
    for (uint stride = gl_WorkGroupSize.x / 2; stride > 0; stride >>= 1) {
        if (lid < stride) s_sum[lid] += s_sum[lid + stride];
        barrier();
    }
    
    float rms = sqrt(s_sum[0] / float(hidden) + 1e-5);
    float normalized = val / rms;
    
    // Apply AdaLN: gamma and beta from params
    uint param_idx = row * hidden * 2 + col;  // [gamma_per_hidden, beta_per_hidden]
    float gamma = params[param_idx];
    float beta = params[param_idx + hidden];
    
    // output = normalized * (1 + gamma) + beta
    x[gid] = normalized * (1.0 + gamma) + beta;
}
