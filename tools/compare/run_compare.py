"""Comparison suite: cosine-similarity across 3 independent implementations of the
MiniMax Music3 flow transformer, all fed the SAME input tensors (written once by
Python, read by both C binaries) so the comparison is valid.

  1. PyTorch reference  (ref_pytorch.Ref)      -> authoritative ground truth (F32)
  2. C F32 reference     (build/c_ref_f32.exe)  -> independent C check of math
  3. C11/GPU engine       (build/c_dump_gpu.exe) -> the port we are validating

No audio is generated; we compare the [len,D] block output tensors via cosine sim.
Run: .venv_wubumm/Scripts/python.exe tools/compare/run_compare.py
"""
import os, sys, subprocess
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(__file__))
from ref_pytorch import Ref, D, IC, COND, LAYERS, HEADS, HD, FF, ROT, FOURIER

WD = "E:/WuBuMM/build/transformer_weights"
L = 12
BUILD = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "build"))

def cosine(a, b):
    a = np.asarray(a, dtype=np.float64).ravel(); b = np.asarray(b, dtype=np.float64).ravel()
    return float(np.dot(a,b) / (np.linalg.norm(a)*np.linalg.norm(b) + 1e-12))

def build_input(ref, latent, cond):
    concat = 2*IC+COND
    inp = np.zeros((concat, L), dtype=np.float32)
    inp[0:IC] = latent.T
    inp[2*IC:2*IC+COND] = cond.T
    pre = ref.pre_conv.numpy().reshape(concat, concat)
    tmpc = (pre @ inp).T + inp.T
    proj = ref.proj_in.numpy().reshape(D, concat)
    x = tmpc @ proj.T
    temb = ref.time_embed(0.5).numpy().astype(np.float32)
    return np.concatenate([temb[None,:], x], axis=0)

def main():
    ref = Ref(WD)
    rng = np.random.RandomState(7)
    latent = (rng.randint(-1000,1000,size=(L,IC)).astype(np.float32))/1000.0
    cond   = (rng.randint(-1000,1000,size=(L,COND)).astype(np.float32))/1000.0
    latent.tofile(os.path.join(BUILD,"input_latent.bin"))
    cond.tofile(os.path.join(BUILD,"input_cond.bin"))
    x0 = build_input(ref, latent, cond)
    len_ = x0.shape[0]
    print(f"Input generated: latent[{L},{IC}] cond[{L},{COND}], block input [{len_},{D}]")

    # 1) PyTorch reference (1 + 36 layers) + intermediates for block 0
    dbg_dir = BUILD
    with torch.no_grad():
        out1 = ref.forward_blocks_debug(torch.tensor(x0.copy()), 0.5, 1, dbg_dir)
        out1_np = out1.numpy().astype(np.float32)
        out1_np.tofile(os.path.join(BUILD, "pt_1.bin"))
        pt = {1: out1_np}
        out36 = ref.forward_blocks(torch.tensor(x0.copy()), 0.5, 36)
        pt[36] = out36.numpy().astype(np.float32)
        pt[36].tofile(os.path.join(BUILD, "pt_36.bin"))
    print(f"  PyTorch layers=1: done  mean={pt[1].mean():.4f} std={pt[1].std():.4f}")
    print(f"  PyTorch layers=36: done  mean={pt[36].mean():.4f} std={pt[36].std():.4f}")

    # 2) C F32 reference (1 layer, fast). Run both 1 and 36 but 36 is slow; do 1.
    print("  Running C F32 reference (1 layer)...")
    subprocess.run([os.path.join(BUILD,"c_ref_f32.exe"), WD, "1",
                    os.path.join(BUILD,"cref_1.bin"),
                    os.path.join(BUILD,"input_latent.bin"),
                    os.path.join(BUILD,"input_cond.bin")], check=True)
    cf = np.fromfile(os.path.join(BUILD,"cref_1.bin"), dtype=np.float32).reshape(len_, D)

    # 3) C11/GPU engine (36 layers)
    print("  Running C11/GPU engine (36 layers)...")
    subprocess.run([os.path.join(BUILD,"c_dump_gpu.exe"), WD, "36",
                    os.path.join(BUILD,"gpu_36.bin"),
                    os.path.join(BUILD,"input_latent.bin"),
                    os.path.join(BUILD,"input_cond.bin")], check=True)
    gpu = np.fromfile(os.path.join(BUILD,"gpu_36.bin"), dtype=np.float32).reshape(len_, D)

    # 3b) C11/GPU engine (1 layer) — localizes bug to block 0
    print("  Running C11/GPU engine (1 layer, debug dumps)...")
    env = os.environ.copy(); env["WUBU_DEBUG_DUMP"] = "1"; env["WUBU_DEBUG_DIR"] = BUILD
    subprocess.run([os.path.join(BUILD,"c_dump_gpu.exe"), WD, "1",
                    os.path.join(BUILD,"gpu_1.bin"),
                    os.path.join(BUILD,"input_latent.bin"),
                    os.path.join(BUILD,"input_cond.bin")], check=True, env=env)
    gpu1 = np.fromfile(os.path.join(BUILD,"gpu_1.bin"), dtype=np.float32).reshape(len_, D)

    print("\n=== COSINE SIMILARITY (1.0 = identical, <0.99 = mismatch) ===")
    print(f"  PyTorch-1   vs C-F32-ref-1 : cos={cosine(pt[1], cf):.6f}")
    print(f"  PyTorch-1   vs GPU-C11-1    : cos={cosine(pt[1], gpu1):.6f}")
    print(f"  PyTorch-36  vs GPU-C11-36   : cos={cosine(pt[36], gpu):.6f}")
    # Intermediate localization (block 0)
    def loadp(name): 
        p=os.path.join(BUILD,name); return np.fromfile(p,dtype=np.float32).reshape(len_,D) if os.path.exists(p) else None
    pt_ln1 = loadp("pt_ln1_0.bin"); gpu_ln1 = loadp("dbg_ln1_0.bin")
    pt_attn = loadp("pt_attn_0.bin"); gpu_attn = loadp("dbg_attn_0.bin")
    if pt_ln1 is not None and gpu_ln1 is not None:
        print(f"  [block0] PyTorch-ln1  vs GPU-ln1   : cos={cosine(pt_ln1, gpu_ln1):.6f}")
    if pt_attn is not None and gpu_attn is not None:
        print(f"  [block0] PyTorch-attn vs GPU-attn  : cos={cosine(pt_attn, gpu_attn):.6f}")
    print("  PyTorch-36 vs GPU-C11-36 per-row cos (worst 6):")
    rows = [(cosine(pt[36][r], gpu[r]), r) for r in range(len_)]
    rows.sort()
    for c, r in rows[:6]:
        print(f"    row {r:2d}: cos={c:.6f}  pt[0]={pt[36][r,0]:.4f} gpu[0]={gpu[r,0]:.4f}")

if __name__ == "__main__":
    main()
