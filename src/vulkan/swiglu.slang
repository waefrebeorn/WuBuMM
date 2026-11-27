// swiglu.slang — SwiGLU activation for H3 MLP
// output = ff2(SiLU(gate) * up)
// where gate = ff_wgate @ x, up = ff_w1 @ x
//
// This is a fused kernel that does:
//   1. gate = gate_weight @ input  (GEMV)
//   2. up = up_weight @ input      (GEMV)
//   3. output = down_weight @ (SiLU(gate) * up)  (GEMV)
//
// For efficiency, we do just the elementwise part here:
//   input: [gate_values, up_values] (2 * ffn_dim)
//   output: SiLU(gate) * up (ffn_dim)
//
// Push constants: [n_elements]
// Buffer 0: gate [input]
// Buffer 1: up [input]
// Buffer 2: output [output]

#version 450

layout(local_size_x = 256) in;

layout(push_constant) uniform PushConstants {
    uint n_elements;
};

layout(set = 0, binding = 0) buffer Gate { float gate[]; };
layout(set = 0, binding = 1) buffer Up { float up[]; };
layout(set = 0, binding = 2) buffer Output { float out[]; };

void main() {
    uint gid = gl_GlobalInvocationID.x;
    if (gid >= n_elements) return;
    
    float g = gate[gid];
    float u = up[gid];
    
    // SiLU(x) = x * sigmoid(x)
    float silu_g = g / (1.0 + exp(-g));
    
    out[gid] = silu_g * u;
}
