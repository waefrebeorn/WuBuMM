import numpy as np

# Verify RoPE application: Wan2GP vs my C code
# Wan2GP does:
# query_rotary = query[..., :rotary_dim]  # first 48 dims
# query_first, query_second = query_rotary.chunk(2, dim=-1)  # each 24 dims
# query_first_out = query_first * cos[..., :half] - query_second * sin[..., :half]
# query_second_out = query_second * cos[..., half:] + query_first * sin[..., half:]

# My C code does:
# for i in 0..23:
#   q_first = qh[i], q_second = qh[i+24]
#   qh[i] = q_first * cos[i] - q_second * sin[i]
#   qh[i+24] = q_second * cos[i] + q_first * sin[i]

# Test with dummy data
np.random.seed(42)
q = np.random.randn(48).astype(np.float32)

# Wan2GP method
q_first = q[:24].copy()
q_second = q[24:48].copy()
cos_vals = np.random.randn(48).astype(np.float32)  # dummy cos
sin_vals = np.random.randn(48).astype(np.float32)  # dummy sin

half = 24
q_out_wan2gp = np.zeros(48, dtype=np.float32)
q_out_wan2gp[:24] = q_first * cos_vals[:half] - q_second * sin_vals[:half]
q_out_wan2gp[24:48] = q_second * cos_vals[half:] + q_first * sin_vals[half:]

# C code method
q_out_c = q.copy()
for i in range(24):
    qf = q_out_c[i]
    qs = q_out_c[i+24]
    ci = cos_vals[i]
    si = sin_vals[i]
    q_out_c[i] = qf * ci - qs * si
    q_out_c[i+24] = qs * ci + qf * si

# Compare
diff = np.max(np.abs(q_out_wan2gp - q_out_c))
print(f"Max diff between Wan2GP and C RoPE application: {diff:.10f}")
if diff < 1e-6:
    print("RoPE application MATCHES! ✓")
else:
    print("RoPE application DOES NOT MATCH! ✗")
    for i in range(48):
        if abs(q_out_wan2gp[i] - q_out_c[i]) > 1e-6:
            print(f"  dim {i}: Wan2GP={q_out_wan2gp[i]:.8f}, C={q_out_c[i]:.8f}")

# Since cos is tiled: cos[:24] == cos[24:48], let me check with tiled cos/sin
cos_tiled = np.tile(np.random.randn(24).astype(np.float32), 2)
sin_tiled = np.tile(np.random.randn(24).astype(np.float32), 2)

# Wan2GP with tiled cos/sin
q2 = np.random.randn(48).astype(np.float32)
qf2 = q2[:24].copy()
qs2 = q2[24:48].copy()
out_w2 = np.zeros(48, dtype=np.float32)
out_w2[:24] = qf2 * cos_tiled[:24] - qs2 * sin_tiled[:24]
out_w2[24:48] = qs2 * cos_tiled[24:] + qf2 * sin_tiled[24:]

# C with tiled cos/sin (uses cos[i] for both halves since they're the same)
out_c2 = q2.copy()
for i in range(24):
    qf = out_c2[i]
    qs = out_c2[i+24]
    ci = cos_tiled[i]  # == cos_tiled[i+24] since tiled
    si = sin_tiled[i]  # == sin_tiled[i+24] since tiled
    out_c2[i] = qf * ci - qs * si
    out_c2[i+24] = qs * ci + qf * si

diff2 = np.max(np.abs(out_w2 - out_c2))
print(f"\nWith tiled cos/sin - Max diff: {diff2:.10f}")
if diff2 < 1e-6:
    print("RoPE application with tiled cos/sin MATCHES! ✓")
else:
    print("MISMATCH with tiled cos/sin! ✗")
