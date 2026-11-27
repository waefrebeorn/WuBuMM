import numpy as np

c_q_pre = np.fromfile("C:/Users/eman5/WuBuMM/build/c_q_output.bin", dtype=np.float32).reshape(784, 7168)
c_q_post = np.fromfile("C:/Users/eman5/WuBuMM/build/c_q_post_rope.bin", dtype=np.float32).reshape(784, 7168)

diff = np.abs(c_q_pre - c_q_post)
changed = diff > 1e-7

# Check per-token
for n in range(784):
    token_changed = changed[n].sum()
    if token_changed > 0:
        print(f"Token {n}: {token_changed} dims changed")
        # Which heads?
        for h in range(56):
            head_changed = changed[n, h*128:(h+1)*128].sum()
            if head_changed > 0:
                print(f"  Head {h}: {head_changed} dims changed")
