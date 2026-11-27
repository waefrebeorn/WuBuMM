// adaln_h3.slang — AdaLN for H3 DiT (correct layout)
// Applies: output = rmsnorm(x) * (1 + scale) + beta
// where scale/beta come from the H3 AdaLN param layout
//
// H3 AdaLN params layout (32268 = 6 * 5376):
//   [0, 5376):       shift_msa
//   [5376, 10752):   scale_msa
//   [10752, 16128):  gate_msa (unused for now)
//   [16128, 21504):  shift_mlp
//   [21504, 26880):  scale_mlp
//   [26880, 32268):  gate_mlp (unused for now)
//
// Push constants: [offset_x, offset_params, n_rows, hidden, mode]
//   mode 0: MSA branch — uses shift_msa (offset 0), scale_msa (offset 5376)
//   mode 1: MLP branch — uses shift_mlp (offset 16128), scale_mlp (offset 21504)
//
// Buffer 0: x [input/output, modified in-place, rows*hidden]
// Buffer 1: params [32268 — full AdaLN params for one block]
//
// Dispatch: (hidden/256, n_rows, 1) workgroups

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

    // RMSNorm: sum of squares within this row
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

    // Compute param offsets based on mode
    uint shift_base, scale_base;
    if (mode == 0) {
        // MSA branch
        shift_base = 0;
        scale_base = 5376;
    } else {
        // MLP branch
        shift_base = 16128;
        scale_base = 21504;
    }

    float shift = params[offset_params + shift_base + col];
    float scale = params[offset_params + scale_base + col];

    // output = normalized * (1 + scale) + shift
    x[offset_x + idx] = normalized * (1.0 + scale) + shift;
}
