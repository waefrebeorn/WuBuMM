// convrot_i8_f32.slang - fused INT8 dequant (+ optional ConvRot inverse) into an F32 destination.
//
// The f16 variant this replaces wrote packHalf2x16() and addressed its store as
// `dst_elem_offset + grp*256 + lane`, i.e. WITHOUT the row term, so every row wrote the same 256
// floats; it also used `scale[row]` instead of `scale[scale_row_offset + row]`. Both are fixed here,
// and the store width now matches the consumers (bq..bf2 are f32: the f32-upload branch memcpys into
// them, wubumm_vk_widen_f16 writes f32 into them, gemm_tiled binds StructuredBuffer<float>).
//
// Push {src_byte_offset, dst_elem_offset, row_stride_bytes, rows, k, scale_row_offset, rot}
// k must be a multiple of 256 (ConvRot groups) and is also the row stride of the DESTINATION in
// elements.
//
// TWO PATHS, because the rot=0 case is 100% of the throughput problem and rot=1 is 0% of it:
//
//   rot == 0  VECTORISED. One invocation handles 32 consecutive k-elements: eight 4-element words
//             (two 16-byte uint4 transactions) in, eight float4 stores out. The old
//             one-element-per-thread form cost ~327 ms per H3 block for 1.08 GB of stores
//             (3.3 GB/s on a card that sustains ~400 GB/s) because every thread sat on a single
//             1-byte load - it was latency, not bandwidth. Grid: ceil(k / (256*32)) x rows.
//
//   rot != 0  SCALAR BUTTERFLY, unchanged: one 256-element group per workgroup, because the 4-point
//             butterfly at strides {64,16,4,1} needs the whole group in shared memory. This path
//             keeps the original (k/256, rows) grid. Only comfy-quant checkpoints set rot.
//
// The rotation is the CPU oracle wubumm_convrot_group256: a 4-point butterfly at strides {64,16,4,1}
// with 0.5 folded into every stage (4 stages => 1/16 = 1/sqrt(256)). A textbook radix-2 Hadamard is
// mathematically equal but rounds differently.
#version 450
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
layout(push_constant) uniform PC {
    uint src_byte_offset, dst_elem_offset, row_stride_bytes, rows, k, scale_row_offset, rot;
} pc;
layout(set = 0, binding = 0) readonly buffer IBuf { uint packed[]; };
layout(set = 0, binding = 1) readonly buffer SBuf { float scale[]; };
layout(set = 0, binding = 2) writeonly buffer OBuf { float dst[]; };
shared float g[256];
const int ST[4] = int[4](64, 16, 4, 1);
const uint PER_THREAD = 32u;
const uint PER_GROUP  = 256u * PER_THREAD;

void main() {
    const uint lane = gl_LocalInvocationID.x;
    const uint row  = gl_WorkGroupID.y;
    if (row >= pc.rows) return;
    const float s = scale[pc.scale_row_offset + row];
    const uint row_src = pc.src_byte_offset + row * pc.row_stride_bytes;
    const uint row_dst = pc.dst_elem_offset + row * pc.k;

    if (pc.rot == 0u) {
        const uint k0 = gl_WorkGroupID.x * PER_GROUP + lane * PER_THREAD;
        if (k0 >= pc.k) return;
        const uint k1 = min(k0 + PER_THREAD, pc.k);
        uint k = k0;
        for (; k + 4u <= k1; k += 4u) {
            const uint w = packed[(row_src + k) >> 2u];      /* 4 int8, low byte = lowest k */
            const int b0 = int( w        & 0xFFu);
            const int b1 = int((w >>  8u) & 0xFFu);
            const int b2 = int((w >> 16u) & 0xFFu);
            const int b3 = int((w >> 24u) & 0xFFu);
            dst[row_dst + k + 0u] = float(b0 - ((b0 & 0x80) << 1)) * s;
            dst[row_dst + k + 1u] = float(b1 - ((b1 & 0x80) << 1)) * s;
            dst[row_dst + k + 2u] = float(b2 - ((b2 & 0x80) << 1)) * s;
            dst[row_dst + k + 3u] = float(b3 - ((b3 & 0x80) << 1)) * s;
        }
        for (; k < k1; ++k) {                                 /* tail (k%4 != 0) */
            const uint b = (packed[(row_src + k) >> 2u] >> ((k & 3u) * 8u)) & 0xFFu;
            dst[row_dst + k] = float(int(b) - ((int(b) & 0x80) << 1)) * s;
        }
        return;
    }

    const uint grp = gl_WorkGroupID.x;
    const uint bi = row_src + grp * 256u + lane;
    int iv = int((packed[bi >> 2] >> ((bi & 3u) * 8u)) & 0xFFu);
    if (iv >= 128) iv -= 256;
    g[lane] = float(iv) * s;
    barrier();
    for (int st_i = 0; st_i < 4; st_i++) {
        const int st = ST[st_i], block = st * 4, ib = int(lane) % block;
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
    dst[row_dst + grp * 256u + lane] = g[lane];
}
