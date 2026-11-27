import numpy as np

# Load C Q pre (before QK norm + RoPE)
c_q_pre = np.fromfile("C:/Users/eman5/WuBuMM/build/c_q_output.bin", dtype=np.float32).reshape(784, 56, 128)

# QK norm
def rmsnorm_heads(x):
    ss = np.sum(x**2, axis=-1, keepdims=True) / x.shape[-1]
    return x / np.sqrt(ss + 1e-5)

Q_normed = rmsnorm_heads(c_q_pre)

# Load C cos_sin
c_cs = np.fromfile("C:/Users/eman5/WuBuMM/build/c_cos_sin.bin", dtype=np.float32).reshape(784, 96)

# Check token 427, head 55, dim 0
n = 427
h = 55
d = 0
d2 = 24

q0 = Q_normed[n, h, d]
q1 = Q_normed[n, h, d2]
cs = c_cs[n, d]
ss = c_cs[n, 48 + d]

# RoPE rotation
q0_rot = q0 * cs - q1 * ss
q1_rot = q1 * cs + q0 * ss

# Load C Q post rope
c_q_post = np.fromfile("C:/Users/eman5/WuBuMM/build/c_q_post_rope.bin", dtype=np.float32).reshape(784, 56, 128)
c_q0_rot = c_q_post[n, h, d]
c_q1_rot = c_q_post[n, h, d2]

print(f"Token {n}, head {h}, dim {d}:")
print(f"  q0 = {q0:.6f}, q1 = {q1:.6f}")
print(f"  cs = {cs:.6f}, ss = {ss:.6f}")
print(f"  Python: q0_rot = {q0_rot:.6f}, q1_rot = {q1_rot:.6f}")
print(f"  C:      q0_rot = {c_q0_rot:.6f}, q1_rot = {c_q1_rot:.6f}")
print(f"  Match: q0={np.isclose(q0_rot, c_q0_rot)}, q1={np.isclose(q1_rot, c_q1_rot)}")

# Check the offset calculation
# The shader reads: uint offset = n * STRIDE + h * HDIM + d;
# STRIDE = IH = 7168, HDIM = 128
offset = n * 7168 + h * 128 + d
print(f"\n  offset = {offset}")
print(f"  c_q_pre.flatten()[offset] = {c_q_pre.flatten()[offset]:.6f}")
print(f"  Q_normed[n,h,d] = {Q_normed[n,h,d]:.6f}")

# Check if the issue is that the shader reads Q from the buffer BEFORE normalization
# i.e., the shader reads the raw Q, normalizes it, then applies RoPE
# But the normalization and RoPE are in the SAME shader dispatch
# So the shader reads Q[offset], normalizes it, applies RoPE, and writes back

# The key question: does the shader read from the ORIGINAL Q buffer or from shared memory?
# Looking at the shader:
#   float q_val = Q[offset];  // Read from original buffer
#   ... compute normalization ...
#   sh_q[d] = q_val * q_scale;  // Store to shared memory
#   ... apply RoPE to sh_q ...
#   Q[offset] = sh_q[d];  // Write back

# This is correct. The shader reads from the original buffer, normalizes, applies RoPE, writes back.

# But wait — what if the Q buffer was modified by a previous dispatch?
# The QKV projection computes Q = modulated @ W_q.T and writes to gpu_q
# Then the QK norm + RoPE shader reads from gpu_q and writes back to gpu_q (in-place)

# This should be correct. Let me check if the Q buffer is being modified between the QKV projection and the QK norm + RoPE shader.

# Actually, let me check: the QKV projection writes to gpu_q. Then the QK norm + RoPE shader reads from gpu_q and writes back. This is in-place. But the shader also reads from gpu_k and writes back to gpu_k.

# The issue might be that the QK norm + RoPE shader is reading from gpu_q that was modified by a PREVIOUS block's computation. But with LAYERS=1, there's only one block.

# Wait — the C code has LAYERS=50 now. Let me check if the issue is with block 0 or a later block.

print(f"\n  Checking if this is a block-specific issue...")
print(f"  The 'After block 1' range is [-1738.5, 1597.8]")
print(f"  The 'After block 2' range is [-3288.1, 4639.9]")
print(f"  The range is GROWING, suggesting the explosion compounds across blocks")
