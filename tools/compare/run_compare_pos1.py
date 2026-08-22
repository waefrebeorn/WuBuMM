"""run_compare_pos1.py — compare C pos1 dumps against HF ref_stages_mt pos1.
Run: .venv_wubumm/Scripts/python.exe tools/compare/run_compare_pos1.py
"""
import numpy as np

C = r"C:/Users/eman5/WuBuMM/build"
HF = r"D:/WuBuMM_build/reference_outputs/ref_stages_mt"
STAGES = [("ln1", 4096), ("attn", 4096), ("postattn", 4096),
          ("ln2", 4096), ("gate", 12288), ("out", 4096)]

print(f"{'layer':>5s}  {'ln1':>8s}  {'attn':>8s}  {'postattn':>9s}  {'ln2':>8s}  {'gate':>8s}  {'out':>8s}  first_div")
print("-" * 85)

divergent_layers = []
for L in range(36):
    cells = []
    first_div = None
    for name, n in STAGES:
        c_path = f"{C}/dbg_L{L}_pos1_{name}.bin"
        hf_path = f"{HF}/ref_L{L}_pos1_{name}.bin"
        try:
            a = np.fromfile(c_path, dtype=np.float32)
            b = np.fromfile(hf_path, dtype=np.float32)
        except FileNotFoundError:
            cells.append("MISSING")
            if first_div is None:
                first_div = name
            continue
        if a.size != b.size:
            cells.append(f"SIZE")
            if first_div is None:
                first_div = name
            continue
        cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
        cells.append(f"{cos:.5f}")
        if cos < 0.99 and first_div is None:
            first_div = name
    print(f"{L:>5d}  " + "  ".join(f"{c:>8s}" for c in cells) + f"  {first_div or 'OK'}")
    if first_div and first_div != 'OK':
        divergent_layers.append((L, first_div, cells))

print(f"\n=== Divergent layers (cos < 0.99): {len(divergent_layers)} ===")
for L, stage, cells in divergent_layers[:20]:
    print(f"  L{L}: first div at {stage} — {cells}")
