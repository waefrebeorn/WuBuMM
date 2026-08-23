"""compare_pos0.py - C pos0 + pos1 dumps vs HF ref_stages_mt.
Position 0: C matches HF stub = real attention (1 KV pair, softmax=1.0).
Position 1: C matches REAL attention (2 KV pairs, softmax over both). HF stub is WRONG for pos1.
Run: .venv_wubumm/Scripts/python.exe tools/compare/compare_pos0.py
"""
import numpy as np

C = "C:/Users/eman5/WuBuMM/build"
REF_MT = "E:/WuBuMM/build/reference_outputs/ref_stages_mt"
REF_NONMT = "E:/WuBuMM/build/reference_outputs/ref_stages"

# Qwen3-8B: H=4096, q_heads=32, kv_heads=8, head_dim=128, ffn=12288
STAGES = [
  ("ln1",       4096),
  ("attn",      4096),  # q_heads * head_dim = 32 * 128
  ("postattn",  4096),
  ("ln2",       4096),
  ("gate",     12288),  # ffn
  ("out",       4096),
]

def cossim(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return float("nan")
    return float(np.dot(a, b) / (na * nb))

def compare(pos_label, ref_dir, ref_name):
    print(f"\n=== C {pos_label} vs HF {ref_name} ===")
    print(f"{'layer':>5} {'stage':>10} {'cosine':>10} {'maxdiff':>10}")
    print("-" * 50)
    for L in range(36):
        for name, n in STAGES:
            a = np.fromfile(f"{C}/dbg_L{L}_{pos_label}_{name}.bin", dtype=np.float32)
            b = np.fromfile(f"{ref_dir}/ref_L{L}_{pos_label}_{name}.bin", dtype=np.float32)
            if len(a) != n:
                print(f"L{L:4d} {name:10s} C_SIZE_MISMATCH (got {len(a)}, expected {n})")
                continue
            if len(b) != n:
                print(f"L{L:4d} {name:10s} HF_SIZE_MISMATCH (got {len(b)}, expected {n})")
                continue
            c = cossim(a, b)
            md = float(np.max(np.abs(a - b)))
            flag = "  <-- DIVERGE" if (np.isnan(c) or c < 0.99) else ""
            print(f"L{L:4d} {name:10s} {c:10.6f} {md:10.5e}{flag}")

print("=" * 60)
print("POSITION 0: C vs HF ref_stages_mt (pos0)")
print("HF pos0 = real attention (1 KV pair, softmax=1.0)")
print("=" * 60)
compare("pos0", REF_MT, "ref_stages_mt pos0")

print("\n" + "=" * 60)
print("POSITION 0: C vs HF ref_stages (non-mt, pos0 only)")
print("=" * 60)
compare("pos0", REF_NONMT, "ref_stages (non-mt) pos0")

print("\n" + "=" * 60)
print("POSITION 1: C vs HF ref_stages_mt (pos1)")
print("WARNING: HF pos1 = STUB attention (copies V, no softmax)")
print("Real attention ref: see ref_real_attention.py output")
print("=" * 60)
compare("pos1", REF_MT, "ref_stages_mt pos1 (STUB)")
