"""cmp_all_layers.py — cosine-compare C vs HF stage dumps for ALL 36 layers.
Usage: .venv_wubumm/Scripts/python.exe tools/compare/cmp_all_layers.py
Produces a per-layer × per-stage cosine table; flags first divergent stage per layer.
"""
import numpy as np

C = r"C:/Users/eman5/WuBuMM/build"
REF_STAGES = r"E:/WuBuMM/build/reference_outputs/ref_stages_mt"
STAGES = [("ln1", 4096), ("attn", 4096), ("postattn", 4096),
          ("ln2", 4096), ("gate", 12288), ("out", 4096)]

rows = []
for L in range(36):
    row = {"layer": L}
    first_div = None
    for name, n in STAGES:
        a = np.fromfile(f"{C}/dbg_L{L}_pos0_{name}.bin", dtype=np.float32)
        b = np.fromfile(f"{REF_STAGES}/ref_L{L}_pos0_{name}.bin", dtype=np.float32)
        if a.size != b.size:
            row[name] = f"SIZE {a.size}/{b.size}"
            first_div = first_div or name
            continue
        if np.linalg.norm(a) < 1e-9 or np.linalg.norm(b) < 1e-9:
            row[name] = "zeros"
            continue
        cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
        row[name] = cos
        if cos < 0.99 and first_div is None:
            first_div = name
    row["first_div"] = first_div or "NONE"
    rows.append(row)

# print table
header = f"{'layer':>5s}  " + "  ".join(f"{n:>9s}" for n, _ in STAGES) + "  first_div"
print(header)
print("-" * len(header))
for r in rows:
    cells = []
    for name, n in STAGES:
        v = r[name]
        if isinstance(v, str):
            cells.append(f"{v:>9s}")
        else:
            flag = " <<" if (v < 0.99 and r["first_div"] == name) else ""
            cells.append(f"{v:9.5f}{flag}")
    print(f"{r['layer']:>5d}  " + "  ".join(cells) + f"  {r['first_div']}")

# summary: layers where first_divergence is gate or earlier
gate_first = [r["layer"] for r in rows if r["first_div"] == "gate"]
attn_first = [r["layer"] for r in rows if r["first_div"] == "attn"]
postattn_first = [r["layer"] for r in rows if r["first_div"] == "postattn"]
ln2_first = [r["layer"] for r in rows if r["first_div"] == "ln2"]
ln1_first = [r["layer"] for r in rows if r["first_div"] == "ln1"]
print()
print(f"First divergence at ln1 : {ln1_first}")
print(f"First divergence at attn : {attn_first}")
print(f"First divergence at postattn: {postattn_first}")
print(f"First divergence at ln2 : {ln2_first}")
print(f"First divergence at gate: {gate_first}")
print(f"Layers fully matching    : {[r['layer'] for r in rows if r['first_div'] == 'NONE']}")
