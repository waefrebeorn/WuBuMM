"""hf_stage_compare.py — compare C multi-token stage dumps vs HF ref_stages_mt.
Usage: .venv_wubumm/Scripts/python.exe tools/compare/hf_stage_compare.py [layer] [pos]
"""
import sys, numpy as np

C = r"C:/Users/eman5/WuBuMM/build"
HF = r"D:/WuBuMM_build/reference_outputs/ref_stages_mt"
STAGES = [("ln1", 4096), ("attn", 4096), ("postattn", 4096),
          ("ln2", 4096), ("gate", 12288), ("out", 4096)]

layer = int(sys.argv[1]) if len(sys.argv) > 1 else 0
pos = int(sys.argv[2]) if len(sys.argv) > 2 else 0

print(f"Comparing C pos{pos} L{layer} vs HF ref_stages_mt pos{pos}")
print(f"{'stage':10s} {'cos':>9s}  {'maxabs':>10s}  {'rel':>8s}  {'C_rms':>9s}  {'HF_rms':>9s}  first3 C / HF")
print("-" * 100)

for name, n in STAGES:
    a = np.fromfile(f"{C}/dbg_L{layer}_pos{pos}_{name}.bin", dtype=np.float32)
    b = np.fromfile(f"{HF}/ref_L{layer}_pos{pos}_{name}.bin", dtype=np.float32)
    if a.size != b.size:
        print(f"{name:10s} SIZE MISMATCH C={a.size} HF={b.size}")
        continue
    cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    ma = float(np.max(np.abs(a - b)))
    rel = ma / (np.linalg.norm(b) + 1e-12)
    c_rms = float(np.sqrt(np.mean(a**2)))
    hf_rms = float(np.sqrt(np.mean(b**2)))
    flag = "  <<< DIVERGED" if (cos < 0.99 or rel > 0.1) else ""
    print(f"{name:10s} {cos:9.5f}  {ma:10.4f}  {rel:8.4f}  {c_rms:9.5f}  {hf_rms:9.5f}  "
          f"{a[:3].tolist()} / {b[:3].tolist()}{flag}")
