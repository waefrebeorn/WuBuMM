// convrot_i8_f16.slang - fused INT8 dequant + the exact ConvRot inverse, on the GPU.
// The contract is the CPU oracle wubumm_convrot_group256: a 4-point butterfly at strides
// {64,16,4,1} with 0.5 folded into every stage (4 stages => 1/16 = 1/sqrt(256)). A textbook radix-2
// Hadamard is mathematically equal but rounds differently, and this kernel must be one-to-one.
// Push {src_byte_offset, dst_elem_offset, row_stride_bytes, rows}; dispatch (K/256, rows, 1).
#version 450
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
layout(push_constant) uniform PC { uint src_byte_offset, dst_elem_offset, row_stride_bytes, rows; } pc;
layout(set = 0, binding = 0) readonly buffer IBuf { uint packed[]; };
layout(set = 0, binding = 1) readonly buffer SBuf { float scale[]; };
layout(set = 0, binding = 2) writeonly buffer OBuf { uint out16[]; };
shared float g[256];
const int ST[4] = int[4](64, 16, 4, 1);
void main() {
    const uint lane = gl_LocalInvocationID.x;
    const uint grp  = gl_WorkGroupID.x;
    const uint row  = gl_WorkGroupID.y;
    const uint bi = pc.src_byte_offset + row * pc.row_stride_bytes + grp * 256u + lane;
    int iv = int((packed[bi >> 2] >> ((bi & 3u) * 8u)) & 0xFFu);
    if (iv >= 128) iv -= 256;
    g[lane] = float(iv) * scale[row];
    barrier();
    for (int s = 0; s < 4; s++) {
        const int st = ST[s], block = st * 4, ib = int(lane) % block;
        if (ib < st) {
            const int i0 = (int(lane) / block) * block + ib;
            const int i1 = i0 + st, i2 = i0 + 2 * st, i3 = i0 + 3 * st;
            const float t0 = g[i0], t1 = g[i1], t2 = g[i2], t3 = g[i3];
            g[i0] = 0.5 * (t0 + t1 + t2 - t3);
            g[i1] = 0.5 * (t0 + t1 - t2 + t3);
            g[i2] = 0.5 * (t0 - t1 + t2 + t3);
            g[i3] = 0.5 * (-t0 + t1 + t2 + t3);
        }
        barrier();
    }
    /* Store WIDTH: the bound buffer is f16 (2 bytes per element) but the binding is uint[] (4 bytes).
     * Writing packHalf2x16(...) at a per-element index clobbers two halves and skips the odd ones, so
     * only even lanes store, packing their own value with their neighbour's. One 4-byte store per pair,
     * no read-modify-write, no race. */
    if ((lane & 1u) == 0u) {
        const uint elem = pc.dst_elem_offset + grp * 256u + lane;
        out16[elem >> 1] = packHalf2x16(vec2(g[lane], g[lane + 1u]));
    }
}
