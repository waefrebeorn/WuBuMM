// rotary.slang — partial rotary positional embedding on GPU.
// q is [len, heads, head_dim] row-major (RW). Rotates the first rotary_dim dims
// in HALF-SPLIT pairs (j, half+j), matching ref_pytorch._rotary (spec). Adjacent
// pairs (2j, 2j+1) were wrong for every token with pos > 0. Dims >= rotary_dim unchanged.
//   angle(p,j) = p / 10000^(2j / rotary_dim)
//   q[j]      = q[j]*cos - q[half+j]*sin
//   q[half+j] = q[j]*sin + q[half+j]*cos
[[vk::binding(0)]] RWStructuredBuffer<float> Q;
struct Params { uint len; uint heads; uint head_dim; uint rotary_dim; uint pad0; uint pad1; };
[[vk::push_constant]] Params P;

[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint n = P.len * P.heads * (P.rotary_dim / 2);
    if (tid.x >= n) return;
    uint half = P.rotary_dim / 2;
    uint j = tid.x % half;
    uint oh = tid.x / half;             // (p*heads + h)
    uint h = oh % P.heads;
    uint p = oh / P.heads;
    uint base = (p * P.heads + h) * P.head_dim;
    float f = 1.0f / pow(10000.0f, (2.0f * (float)j) / (float)P.rotary_dim);
    float ang = (float)p * f;
    float c = cos(ang), s = sin(ang);
    float x0 = Q[base + j];
    float x1 = Q[base + half + j];
    Q[base + j]         = x0 * c - x1 * s;
    Q[base + half + j] = x0 * s + x1 * c;
}
