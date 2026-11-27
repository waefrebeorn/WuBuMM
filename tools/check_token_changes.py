import numpy as np

c_q_pre = np.fromfile("C:/Users/eman5/WuBuMM/build/c_q_output.bin", dtype=np.float32).reshape(784, 7168)
c_q_post = np.fromfile("C:/Users/eman5/WuBuMM/build/c_q_post_rope.bin", dtype=np.float32).reshape(784, 7168)

# Check token 1 specifically
print("Token 0, head 0, first 10 dims:")
print(f"  pre:  {c_q_pre[0, :10]}")
print(f"  post: {c_q_post[0, :10]}")
print()

print("Token 1, head 0, first 10 dims:")
print(f"  pre:  {c_q_pre[1, :10]}")
print(f"  post: {c_q_post[1, :10]}")
print()

# Check if ANY element in token 1 changed
diff_t1 = np.abs(c_q_pre[1] - c_q_post[1])
print(f"Token 1: max diff = {diff_t1.max():.8f}, changed elements = {(diff_t1 > 1e-7).sum()}")

# Check token 2
diff_t2 = np.abs(c_q_pre[2] - c_q_post[2])
print(f"Token 2: max diff = {diff_t2.max():.8f}, changed elements = {(diff_t2 > 1e-7).sum()}")

# Check last token
diff_last = np.abs(c_q_pre[783] - c_q_post[783])
print(f"Token 783: max diff = {diff_last.max():.8f}, changed elements = {(diff_last > 1e-7).sum()}")

# Check how many tokens have ANY change
changed_tokens = 0
for n in range(784):
    if np.abs(c_q_pre[n] - c_q_post[n]).max() > 1e-7:
        changed_tokens += 1
print(f"\nTokens with any change: {changed_tokens} / 784")
