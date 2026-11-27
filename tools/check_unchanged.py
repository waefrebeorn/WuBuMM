import numpy as np

# Load C Q (before QK norm + RoPE)
c_q_pre = np.fromfile("C:/Users/eman5/WuBuMM/build/c_q_output.bin", dtype=np.float32).reshape(784, 7168)

# Load C Q post RoPE (after QK norm + RoPE)
c_q_post = np.fromfile("C:/Users/eman5/WuBuMM/build/c_q_post_rope.bin", dtype=np.float32).reshape(784, 7168)

# Check which elements changed
diff = np.abs(c_q_pre - c_q_post)
unchanged = (diff < 1e-7)
print(f"Total elements: {c_q_pre.size}")
print(f"Unchanged elements: {unchanged.sum()} ({100.0*unchanged.sum()/c_q_pre.size:.2f}%)")
print(f"Changed elements: {(~unchanged).sum()} ({100.0*(~unchanged).sum()/c_q_pre.size:.2f}%)")

# Check if unchanged elements are concentrated in certain heads
for h in range(56):
    head_unchanged = unchanged[:, h*128:(h+1)*128].all(axis=-1).sum()
    if head_unchanged > 0:
        print(f"  Head {h}: {head_unchanged} tokens with ALL dims unchanged")

# Check specific tokens
for n in range(784):
    token_unchanged = unchanged[n].sum()
    if token_unchanged > 0:
        pct = 100.0 * token_unchanged / 7168
        print(f"  Token {n}: {token_unchanged} dims unchanged ({pct:.1f}%)")
        if token_unchanged < 7168:
            # Which heads are affected?
            for h in range(56):
                head_unchanged = unchanged[n, h*128:(h+1)*128].sum()
                if head_unchanged > 0 and head_unchanged < 128:
                    print(f"    Head {h}: {head_unchanged}/128 dims unchanged")
        break  # Just check first affected token
