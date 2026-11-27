import numpy as np

# Load C cos_sin
c_cs = np.fromfile("C:/Users/eman5/WuBuMM/build/c_cos_sin.bin", dtype=np.float32).reshape(784, 96)

# Check token 427, dimension 0
n = 427
t = n // (8 * 14)
rem = n % (8 * 14)
hp = rem // 14
wp = rem % 14
print(f"Token {n}: t={t}, h={hp}, w={wp}")
print(f"  cos_sin[0] (dim 0): C={c_cs[n, 0]:.6f}")
print(f"  cos_sin[48] (dim 0 sin): C={c_cs[n, 48]:.6f}")

# Compute expected
inv_freq = 1.0 / (10000.0 ** (np.arange(0, 32, 2, dtype=np.float32) / 32))
angle_t = t * inv_freq[0]  # dim 0 uses axis 0 (t), freq 0
angle_h = hp * inv_freq[0]  # dim 16 uses axis 1 (h), freq 0
angle_w = wp * inv_freq[0]  # dim 32 uses axis 2 (w), freq 0

# angles[0] = t * inv_freq[0]
angles = np.zeros(48, dtype=np.float32)
for ax in range(3):
    for f in range(16):
        angles[ax * 16 + f] = [t, hp, wp][ax] * inv_freq[f]

print(f"\nExpected angles[0] = t * inv_freq[0] = {t} * {inv_freq[0]:.6f} = {angles[0]:.6f}")
print(f"Expected cos(angles[0]) = {np.cos(angles[0]):.6f}")
print(f"Expected sin(angles[0]) = {np.sin(angles[0]):.6f}")
print(f"C cos_sin[{n}, 0] = {c_cs[n, 0]:.6f}")
print(f"C cos_sin[{n}, 48] = {c_cs[n, 48]:.6f}")

# Check if they match
print(f"\nMatch: cos={np.isclose(np.cos(angles[0]), c_cs[n, 0])}, sin={np.isclose(np.sin(angles[0]), c_cs[n, 48])}")

# Check token 427's position in the C code
# The C code computes positions as:
# for t in range(7):
#   for hp in range(8):
#     for wp in range(14):
#       positions.append([t, hp, wp])
# So token 427 = t*(8*14) + hp*14 + wp
t_c = 427 // (8 * 14)
rem_c = 427 % (8 * 14)
hp_c = rem_c // 14
wp_c = rem_c % 14
print(f"\nC code position for token 427: t={t_c}, hp={hp_c}, wp={wp_c}")
