#version 450
// h3_conv3d — causal 3D convolution for the VAE encoder FCN (ComfyUI CausalConv3d semantics).
// Layouts (torch contiguous, B=1): input [Cin][T][H][W], weight [Cout][Cin][kT][kH][kW],
// bias [Cout], output [Cout][oT][oH][oW].
// Padding model (matches comfy/ldm/minimax/vae.py CausalConv3d + Downsample3D):
//   temporal: front zero-pad `padTF` (2 for kT=3 causal convs, 0 for k=1) -- taps before
//             frame 0 contribute zero (causal). Single-frame inputs take only the kt-off=last tap.
//   spatial mode 0: no pad / symmetric reflect pad `padS` (1 for regular convs) via reflect101.
//   spatial mode 1 (downsample): right/bottom reflect pad of 1 applied by the caller semantics
//             (F.pad reflect (0,1,0,1) before a padding-0 strided conv) -- handled here as:
//             padded index p in [0, n] maps to src[p] for p<n and src[n-2] for p==n.
// One thread per output element (v1 correctness kernel; tiling is a later optimization).

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0) buffer BufIn  { float inp[]; };
layout(set = 0, binding = 1) buffer BufW   { float wgt[]; };
layout(set = 0, binding = 2) buffer BufB   { float bias[]; };
layout(set = 0, binding = 3) buffer BufOut { float outp[]; };

// NOTE: output dims are DERIVED in-shader (push budget: the batch recorder caps push at
// 16 words; an earlier 18-word version failed registration outright).
layout(push_constant) uniform Push {
    uint cin, cout;
    uint inT, inH, inW;
    uint sT, sH, sW;
    uint kT, kH, kW;
    uint padTF;     // temporal front zero pad (frames)
    uint padS;      // spatial reflect pad (mode 0); ignored in mode 1
    uint spatMode;  // 0 = symmetric reflect padS, 1 = right/bottom +1 reflect (downsample)
} pc;

int refl101(int i, int n) {
    if (n <= 1) return 0;
    int m = 2 * n - 2;
    int j = i % m;
    if (j < 0) j = -j;   // triangle-wave fold: |i| mod (2n-2), then mirror the far half
    return (j < n) ? j : (m - j);
}

// Branchy reflect for the pad<=1 taps this kernel actually uses (avoids % entirely).
int reflp1(int i, int n) {
    if (n <= 1) return 0;
    if (i < 0) i = -i;
    if (i >= n) i = 2 * n - 2 - i;
    return i;
}

void main() {
    uint idx = gl_GlobalInvocationID.x;   // dispatch: (ceil(totalOut/256), 1, 1)
    uint oH = (pc.spatMode == 1u) ? (pc.inH + 1u - pc.kH) / pc.sH + 1u
                                  : (pc.inH + 2u * pc.padS - pc.kH) / pc.sH + 1u;
    uint oW = (pc.spatMode == 1u) ? (pc.inW + 1u - pc.kW) / pc.sW + 1u
                                  : (pc.inW + 2u * pc.padS - pc.kW) / pc.sW + 1u;
    uint oT = (pc.inT + pc.padTF - pc.kT) / pc.sT + 1u;
    uint totalOut = pc.cout * oT * oH * oW;
    if (idx >= totalOut) return;

    uint x = idx % oW;
    uint tmp = idx / oW;
    uint y = tmp % oH;
    tmp /= oH;
    uint t = tmp % oT;
    uint co = tmp / oT;

    float acc = bias[co];
    for (uint ci = 0; ci < pc.cin; ci++) {
        uint wbase = ((co * pc.cin + ci) * pc.kT) * pc.kH * pc.kW;
        uint ibase = ci * pc.inT * pc.inH * pc.inW;
        for (uint kt = 0; kt < pc.kT; kt++) {
            int it = int(t * pc.sT) + int(kt) - int(pc.padTF);
            if (it < 0 || it >= int(pc.inT)) continue;
            for (uint ky = 0; ky < pc.kH; ky++) {
                int sy;
                if (pc.spatMode == 2u) {          /* zero padding (TAEH3 Conv2d pad=1) */
                    int p = int(y * pc.sH) + int(ky) - int(pc.padS);
                    if (p < 0 || p >= int(pc.inH)) continue;
                    sy = p;
                } else if (pc.spatMode == 1u) {
                    int p = int(y * pc.sH) + int(ky);
                    sy = (p < int(pc.inH)) ? p : (pc.inH > 1 ? int(pc.inH) - 2 : 0);
                } else {
                    sy = reflp1(int(y * pc.sH) + int(ky) - int(pc.padS), int(pc.inH));
                }
                for (uint kx = 0; kx < pc.kW; kx++) {
                    int sx;
                    if (pc.spatMode == 2u) {
                        int p = int(x * pc.sW) + int(kx) - int(pc.padS);
                        if (p < 0 || p >= int(pc.inW)) continue;
                        sx = p;
                    } else if (pc.spatMode == 1u) {
                        int p = int(x * pc.sW) + int(kx);
                        sx = (p < int(pc.inW)) ? p : (pc.inW > 1 ? int(pc.inW) - 2 : 0);
                    } else {
                        sx = reflp1(int(x * pc.sW) + int(kx) - int(pc.padS), int(pc.inW));
                    }
                    float v = inp[ibase + (uint(it) * pc.inH + uint(sy)) * pc.inW + uint(sx)];
                    acc += v * wgt[wbase + (kt * pc.kH + ky) * pc.kW + kx];
                }
            }
        }
    }
    outp[idx] = acc;
}
