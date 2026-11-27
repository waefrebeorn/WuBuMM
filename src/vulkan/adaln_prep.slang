// adaln_prep.slang — Prepare AdaLN gamma/beta from raw params
// Extracts shift and scale from H3 AdaLN param layout and computes gamma = 1 + scale
//
// H3 AdaLN params layout (32268 = 6 * 5376):
//   [0, 5376):       shift_msa
//   [5376, 10752):   scale_msa
//   [10752, 16128):  gate_msa
//   [16128, 21504):  shift_mlp
//   [21504, 26880):  scale_mlp
//   [26880, 32268):  gate_mlp
//
// Push constants: [offset_raw, offset_gamma, offset_beta, mode, hidden]
// Buffer 0: raw params [ADALN_SZ]
// Buffer 1: gamma [H] (output)
// Buffer 2: beta [H] (output)
//
// Dispatch: (H/256, 1, 1) workgroups

#version 450

layout(local_size_x = 256) in;

layout(push_constant) uniform PushConstants {
    uint offset_raw;
    uint offset_gamma;
    uint offset_beta;
    uint mode;
    uint hidden;
};

layout(set = 0, binding = 0) buffer RawParams { float raw[]; };
layout(set = 0, binding = 1) buffer GammaOut { float gamma_out[]; };
layout(set = 0, binding = 2) buffer BetaOut { float beta_out[]; };

void main() {
    uint gid = gl_GlobalInvocationID.x;
    if (gid >= hidden) return;

    uint shift_off, scale_off;
    if (mode == 0) {
        shift_off = 0;
        scale_off = 5376;
    } else {
        shift_off = 16128;
        scale_off = 21504;
    }

    gamma_out[gid + offset_gamma] = 1.0 + raw[gid + scale_off];
    beta_out[gid + offset_beta] = raw[gid + shift_off];
}
