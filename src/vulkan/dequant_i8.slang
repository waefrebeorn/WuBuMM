// dequant_i8.slang — row-scaled INT8 -> FP32 weight dequantization.
// Push: [count, cols] (uint)
// Binding 0: i8 packed weights, binding 1: row scales [count/cols],
// Binding 2: FP32 output [count].
#version 450
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
layout(push_constant) uniform PushConstants { uint src_offset; uint dst_offset; uint count; uint cols; };
layout(set = 0, binding = 0) buffer IBuf { uint packed[]; };
layout(set = 0, binding = 1) buffer SBuf { float scales[]; };
layout(set = 0, binding = 2) buffer OBuf { float out[]; };
void main() {
    uint idx = gl_GlobalInvocationID.x;
    if (idx >= count) return;
    uint byte_idx = src_offset + idx;
    uint word = packed[byte_idx / 4];
    int val = int((word >> ((byte_idx % 4) * 8)) & 0xFFu);
    if (val > 127) val -= 256;
    out[dst_offset + idx] = float(val) * scales[byte_idx / cols];
}
