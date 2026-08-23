"""debug_l1_pos0.py - Investigate L1 pos0 divergence from real-attention reference.
"""
import numpy as np

C = "C:/Users/eman5/WuBuMM/build"
HF = "E:/WuBuMM/build/reference_outputs/ref_stages_mt"
REF = "E:/WuBuMM/build/reference_outputs/ref_realattn"

def cosi(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

print("=== L1 pos0: C vs HF ref_stages_mt (stub) ===\n")
for name, n in [("ln1", 4096), ("attn", 4096), ("postattn", 4096),
                ("ln2", 4096), ("gate", 12288), ("out", 4096)]:
    a = np.fromfile(f"{C}/dbg_L1_pos0_{name}.bin", dtype=np.float32)
    b = np.fromfile(f"{HF}/ref_L1_pos0_{name}.bin", dtype=np.float32)
    print(f"  {name:10s} cos={cosi(a, b):.8f} maxdiff={np.max(np.abs(a-b)):.2e}")

print("\n=== C attn vs REAL attention reference ===\n")
c_attn = np.fromfile(f"{C}/dbg_L1_pos0_attn.bin", dtype=np.float32)
ref_attn = np.fromfile(f"{REF}/ref_L1_pos0_attn_real.bin", dtype=np.float32)
hf_attn = np.fromfile(f"{HF}/ref_L1_pos0_attn.bin", dtype=np.float32)
print(f"C attn vs Real:  cos={cosi(c_attn, ref_attn):.8f}")
print(f"C attn vs HF:    cos={cosi(c_attn, hf_attn):.8f}")
print(f"Real attn[0:5] = {ref_attn[:5]}")
print(f"C attn[0:5]    = {c_attn[:5]}")
print(f"HF attn[0:5]   = {hf_attn[:5]}")

print("\n=== REAL ref: Q, K, V for L1 pos0 ===\n")
try:
    c_q = np.fromfile(f"{REF}/ref_L1_pos0_q_post_qknorm_rope.bin", dtype=np.float32)
    print(f"C Q[0:5] vs Real Q: cos={cosi(np.fromfile(f'{C}/dbg_L1_pos0_attn.bin', dtype=np.float32), c_q[:128*32]):.8f}")
except:
    pass

print("\n=== L0 OUT divergence ===\n")
# The real-attn ref for L1 needs L0 OUT as input
# C L0 out came from the probe
c_l0_out = np.fromfile(f"{C}/dbg_L0_out_pos0.bin", dtype=np.float32)
hf_l0_out = np.fromfile(f"{HF}/ref_L0_out_pos0.bin", dtype=np.float32)
print(f"C L0 out vs HF L0 out: cos={cosi(c_l0_out, hf_l0_out):.8f}")
print(f"C L0 out[0:5] = {c_l0_out[:5]}")
print(f"HF L0 out[0:5] = {hf_l0_out[:5]}")
