// convrot_i8_f16.slang - fused INT8 dequant (+ optional ConvRot inverse) into an F16 destination.
//
// Contract matches the CPU oracle wubumm_convrot_group256: a 4-point butterfly at strides
// {64,16,4,1} with 0.5 folded into every stage (4 stages => 1/16 = 1/sqrt(256)). A textbook radix-2
// Hadamard is mathematically equal but rounds differently, and this kernel must be one-to-one.
//
// Push {src_byte_offset, dst_elem_offset, row_stride_bytes, rows, k, scale_row_offset, rot}
//   (identical to convrot_i8_f32, so both wrappers push the same 7 words)
// dispatch (K/256, rows, 1) - the butterfly needs one 256-element group per workgroup.
//
// THREE FIXES over the previous version, all of which made it unusable rather than merely slow:
//
// 1. STORE HAD NO ROW TERM. It wrote `dst_elem_offset + grp*256 + lane`, so every row wrote the
//    same 256 f16 values and rows 1..n-1 of the destination were never written at all. With k as
//    the destination row stride the address is `dst_elem_offset + row*k + grp*256 + lane`.
// 2. SCALE IGNORED ITS ROW OFFSET. It read `scale[row]`; the f32 kernel and every caller use
//    `scale[scale_row_offset + row]` because a row-sliced tensor (q/k/v out of one qkv matrix)
//    starts part way into the per-row scale table.
// 3. THE ROTATION WAS UNCONDITIONAL. The butterfly ran even for a checkpoint with rot=0, so a
//    plain INT8 tensor came out ConvRot-rotated. It is now gated on pc.rot, exactly like the
//    f32 kernel.
//
// The 4-byte packing is unchanged: the bound buffer is f16 (2 bytes/element) but the binding is
// uint[] (4 bytes), so only even lanes store, each packing its own value with its neighbour's.
// One 4-byte store per pair, no read-modify-write, no race.
#version 450
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
layout(push_constant) uniform PC {
    uint src_byte_offset, dst_elem_offset, row_stride_bytes, rows, k, scale_row_offset, rot;
} pc;
layout(set = 0, binding = 0) readonly buffer IBuf { uint packed[]; };
layout(set = 0, binding = 1) readonly buffer SBuf { float scale[]; };
layout(set = 0, binding = 2) writeonly buffer OBuf { uint out16[]; };
shared float g[256];
const int ST[4] = int[4](64, 16, 4, 1);

void main() {
    const uint lane = gl_LocalInvocationID.x;
    const uint grp  = gl_WorkGroupID.x;
    const uint row  = gl_WorkGroupID.y;
    if (row >= pc.rows) return;

    const uint bi = pc.src_byte_offset + row * pc.row_stride_bytes + grp * 256u + lane;
    int iv = int((packed[bi >> 2] >> ((bi & 3u) * 8u)) & 0xFFu);
    if (iv >= 128) iv -= 256;
    g[lane] = float(iv) * scale[pc.scale_row_offset + row];

    if (pc.rot != 0u) {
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
    } else {
        barrier();   /* keep every lane's g[] visible to the packing lane below */
    }

    if ((lane & 1u) == 0u) {
        const uint elem = pc.dst_elem_offset + row * pc.k + grp * 256u + lane;
        out16[elem >> 1] = packHalf2x16(vec2(g[lane], g[lane + 1u]));
    }
}
