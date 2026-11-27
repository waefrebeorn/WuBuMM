import numpy as np

# Load C Q (before QK norm + RoPE)
c_q_pre = np.fromfile("C:/Users/eman5/WuBuMM/build/c_q_output.bin", dtype=np.float32).reshape(784, 56, 128)

# Load C Q post RoPE (after QK norm + RoPE)
c_q_post = np.fromfile("C:/Users/eman5/WuBuMM/build/c_q_post_rope.bin", dtype=np.float32).reshape(784, 56, 128)

# Load C cos_sin
c_cs = np.fromfile("C:/Users/eman5/WuBuMM/build/c_cos_sin.bin", dtype=np.float32).reshape(784, 96)

# Compute QK norm + RoPE on CPU
def qknorm_rope_cpu(Q, cos_sin, ROPE_DIM=48):
    N, HEADS, HDIM = Q.shape
    out = np.zeros_like(Q)
    half = ROPE_DIM // 2
    
    for n in range(N):
        for h in range(HEADS):
            # RMSNorm
            q = Q[n, h]
            q_sum = np.sum(q * q)
            q_scale = 1.0 / np.sqrt(q_sum / HDIM + 1e-5)
            q_normed = q * q_scale
            
            # RoPE
            for d in range(ROPE_DIM):
                cs = cos_sin[n, d]
                ss = cos_sin[n, ROPE_DIM + d]
                if d < half:
                    d2 = d + half
                    q0 = q_normed[d]
                    q1 = q_normed[d2]
                    out[n, h, d]  = q0 * cs - q1 * ss
                    out[n, h, d2] = q1 * cs + q0 * ss
            
            # Copy remaining dims
            for d in range(ROPE_DIM, HDIM):
                out[n, h, d] = q_normed[d]
    
    return out

# Compute for just token 0, head 0 first
q_cpu = qknorm_rope_cpu(c_q_pre, c_cs)

# Compare
diff = np.abs(q_cpu - c_q_post)
print(f"Max abs diff: {diff.max():.6f}")
print(f"Mean abs diff: {diff.mean():.6f}")

# Check specific problematic positions
for n, h, d in [(427, 55, 0), (551, 55, 0), (361, 6, 0), (192, 19, 17)]:
    print(f"  [{n}, head={h}, dim={d}]: CPU={q_cpu[n,h,d]:.6f}, C={c_q_post[n,h,d]:.6f}, pre={c_q_pre[n,h,d]:.6f}")
