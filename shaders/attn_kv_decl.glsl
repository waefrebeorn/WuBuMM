// attn_kv_decl.glsl - K/V staging for flash_attn_cm2, at two storage widths, from one definition.
//
// The kernel stages K and V into `shared float16_t ks/vs` regardless of how they sit in global
// memory, so the *maths* is f16 either way and the global width is pure overhead. Measured
// 2026-12-03 on TU104 at T=11984/H=56: flash_attn_cm2 runs at 506 GB/s of a 496 GB/s peak -- it is
// bandwidth-bound, and 100% of that traffic is re-reading fp32 K/V once per 32-row tile. Reading
// packed f16 halves the bytes for bit-identical results (f16 -> f32 -> f16 is exact).
//
// KV_HALF=1 binds K/V as packed halves (2 per uint) and loads them two dwords at a time: 8 B per
// 4-element fetch instead of 16 B. Both branches present the same kv_fetch() to the caller, so the
// only difference between the two binaries is bytes on the wire.
//
// Requires, from the including shader (declared before this point):
//   #define D, PADW, BC ; shared float16_t ks[BC][PADW], vs[BC][PADW] ; push constant `pc`
//   GL_EXT_shader_explicit_arithmetic_types_float16 + GL_EXT_shader_16bit_storage

#ifndef KV_HALF

layout(set = 0, binding = 1) readonly buffer Kb { float k[]; };
layout(set = 0, binding = 2) readonly buffer Vb { float v[]; };

// e = element offset of the first of 4 consecutive dims: gr * rs + hoff + c
void kv_fetch(uint e, uint r, uint c, bool ok) {
    vec4 k4 = ok ? vec4(k[e], k[e + 1u], k[e + 2u], k[e + 3u]) : vec4(0.0);
    vec4 v4 = ok ? vec4(v[e], v[e + 1u], v[e + 2u], v[e + 3u]) : vec4(0.0);
    ks[r][c + 0u] = float16_t(k4.x); ks[r][c + 1u] = float16_t(k4.y);
    ks[r][c + 2u] = float16_t(k4.z); ks[r][c + 3u] = float16_t(k4.w);
    vs[r][c + 0u] = float16_t(v4.x); vs[r][c + 1u] = float16_t(v4.y);
    vs[r][c + 2u] = float16_t(v4.z); vs[r][c + 3u] = float16_t(v4.w);
}

#else

layout(set = 0, binding = 1) readonly buffer Kb { uint k2[]; };
layout(set = 0, binding = 2) readonly buffer Vb { uint v2[]; };

// e is always even: c is a multiple of 4 and the row stride and head offset are multiples of 128,
// so e >> 1 addresses a dword that holds elements e and e+1 exactly.
void kv_fetch(uint e, uint r, uint c, bool ok) {
    uint w = e >> 1u;
    uvec2 kr = ok ? uvec2(k2[w], k2[w + 1u]) : uvec2(0u);
    uvec2 vr = ok ? uvec2(v2[w], v2[w + 1u]) : uvec2(0u);
    vec2 k0 = unpackHalf2x16(kr.x), k1 = unpackHalf2x16(kr.y);
    vec2 v0 = unpackHalf2x16(vr.x), v1 = unpackHalf2x16(vr.y);
    ks[r][c + 0u] = float16_t(k0.x); ks[r][c + 1u] = float16_t(k0.y);
    ks[r][c + 2u] = float16_t(k1.x); ks[r][c + 3u] = float16_t(k1.y);
    vs[r][c + 0u] = float16_t(v0.x); vs[r][c + 1u] = float16_t(v0.y);
    vs[r][c + 2u] = float16_t(v1.x); vs[r][c + 3u] = float16_t(v1.y);
}

#endif
