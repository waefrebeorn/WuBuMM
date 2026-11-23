// H3 fused elementwise: mode 0 = res + gate*x, mode 1 = x*(1+scale)+shift,
// mode 2 = silu(gate)*up. All FP32, elementwise, one thread per element.
[[vk::binding(0)]] StructuredBuffer<float> a;
[[vk::binding(1)]] StructuredBuffer<float> b;
[[vk::binding(2)]] StructuredBuffer<float> c;
[[vk::binding(3)]] RWStructuredBuffer<float> out;

struct Params { uint count; uint mode; uint pad0; uint pad1; };
[[vk::push_constant]] Params params;

[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= params.count) return;
    float av = a[i];
    float bv = b[i];
    float cv = c[i];
    if (params.mode == 0) out[i] = av + bv * cv;
    else if (params.mode == 1) out[i] = av * bv + cv;  // b is prebuilt (1+scale)
    else out[i] = (av / (1.0f + exp(-av))) * bv;
}
