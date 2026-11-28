"""h3_enc_mlp_isolate.py — does the GeGLU MLP amplify an inherited error, or is it wrong?

Stage diff put everything up to `res` at cos 1.000000000 (max|d| 7.6e-4) and put the whole-block
error in `y = res + mlp(norm2(res))`. Feed the C's own `res` through the REFERENCE mlp: if the
reference then also lands at the C's y, the MLP is merely amplifying the inherited 7.6e-4 through
a LayerNorm and two GELU gates. If it lands exactly on ref_pre_y, the C MLP is the defect.
"""
import struct
import sys

import numpy as np
import torch

D = r"C:/Users/eman5/WuBuMM/build/enc"


def load(p):
    with open(p, "rb") as f:
        c, t = struct.unpack("ii", f.read(8))
        return np.frombuffer(f.read(), np.float32).reshape(c, t)


def cos(a, b):
    a = a.astype(np.float64).ravel()
    b = b.astype(np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def main():
    sys.path.insert(0, r"D:/code/Wan2GP")
    from safetensors.torch import load_file
    from models.minimax_h3.audio_vae import MiniMaxH3AudioVAE

    m = MiniMaxH3AudioVAE()
    sd = load_file(r"D:/code/Wan2GP/ckpts/MiniMax-H3-audio_vae_fp32.safetensors")
    m.load_state_dict({k: v for k, v in sd.items() if k not in ("latents_mean", "latents_std")},
                      strict=False)
    m.eval()
    pb = m.pre_block

    ref_y = load(f"{D}/ref_pre_y.bin")
    c_y = load(f"{D}/c_pre_y.bin")
    c_res = load(f"{D}/c_pre_res.bin")
    ref_res = load(f"{D}/ref_pre_res.bin")

    print(f"res  : cos(C,ref) = {cos(c_res, ref_res):.9f}   max|d| {np.abs(c_res - ref_res).max():.3e}")
    print(f"y    : cos(C,ref) = {cos(c_y, ref_y):.9f}   max|d| {np.abs(c_y - ref_y).max():.3e}")

    for label, arr in (("ref mlp on the C's res", c_res),
                       ("ref mlp on its own res", ref_res)):
        x = torch.from_numpy(arr).unsqueeze(0).transpose(1, 2)
        with torch.no_grad():
            y = (x + pb.mlp(pb.norm2(x))).transpose(1, 2)[0].numpy()
        print(f"  {label:26s} vs ref y: cos {cos(y, ref_y):.9f}  max|d| {np.abs(y - ref_y).max():.3e}")

    # and the C's own mlp delta vs the reference's, to see whether the shapes agree
    print(f"\nmlp delta rms: ref {np.sqrt(((ref_y - ref_res) ** 2).mean()):.6f}"
          f"   C {np.sqrt(((c_y - c_res) ** 2).mean()):.6f}")


if __name__ == "__main__":
    main()
