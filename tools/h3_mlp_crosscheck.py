"""h3_mlp_crosscheck.py — numpy formula vs the torch module on the SAME input.

Two earlier measurements disagreed: the pointwise candle-check said the reference MLP on the C's
`res` reproduced ref_pre_y to 7.6e-4, while a numpy transcription of the same formula landed at
cos 0.9917 against the reference delta. Both cannot be right, so stop reasoning across scripts and
compute both, side by side, on one array.
"""
import struct

import numpy as np
import torch

D = r"C:/Users/eman5/WuBuMM/build/enc"
CKPT = r"D:/code/Wan2GP/ckpts/MiniMax-H3-audio_vae_fp32.safetensors"


def load(p):
    with open(p, "rb") as f:
        c, t = struct.unpack("ii", f.read(8))
        return np.frombuffer(f.read(), np.float32).reshape(c, t)


def cos(a, b):
    a = a.astype(np.float64).ravel()
    b = b.astype(np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def main():
    import sys
    sys.path.insert(0, r"D:/code/Wan2GP")
    from safetensors.torch import load_file
    from models.minimax_h3.audio_vae import MiniMaxH3AudioVAE

    sd = load_file(CKPT)
    m = MiniMaxH3AudioVAE()
    m.load_state_dict({k: v for k, v in sd.items() if k not in ("latents_mean", "latents_std")},
                      strict=False)
    m.eval()
    pb = m.pre_block

    c_res = load(f"{D}/c_pre_res.bin").T.copy()          # [T, 32] token-major
    ref_res = load(f"{D}/ref_pre_res.bin").T.copy()
    ref_y = load(f"{D}/ref_pre_y.bin").T.copy()
    ref_delta_true = ref_y - ref_res

    x = torch.from_numpy(c_res).unsqueeze(0)              # [1, T, 32]
    with torch.no_grad():
        torch_delta = pb.mlp(x)[0].numpy()

    nw = sd["pre_block.mlp.norm.weight"].numpy().astype(np.float64)
    nb = sd["pre_block.mlp.norm.bias"].numpy().astype(np.float64)
    w0 = sd["pre_block.mlp.w0.weight"].numpy().astype(np.float64)
    b0 = sd["pre_block.mlp.w0.bias"].numpy().astype(np.float64)
    w1 = sd["pre_block.mlp.w1.weight"].numpy().astype(np.float64)
    b1 = sd["pre_block.mlp.w1.bias"].numpy().astype(np.float64)
    w2 = sd["pre_block.mlp.w2.weight"].numpy().astype(np.float64)
    b2 = sd["pre_block.mlp.w2.bias"].numpy().astype(np.float64)

    h = ((c_res - c_res.mean(-1, keepdims=True))
         / np.sqrt(c_res.var(-1, keepdims=True) + 1e-5)) * nw + nb
    g = 0.5 * (h @ w0.T + b0) * (1 + np.tanh(np.sqrt(2 / np.pi)
                                             * ((h @ w0.T + b0) + 0.044715 * (h @ w0.T + b0) ** 3)))
    np_delta = (g * (h @ w1.T + b1)) @ w2.T + b2

    print(f"torch vs numpy (same input)      : {cos(torch_delta, np_delta):.9f}"
          f"  max|d| {np.abs(torch_delta - np_delta).max():.3e}")
    print(f"torch delta vs ref_delta_true    : {cos(torch_delta, ref_delta_true):.9f}")
    print(f"numpy delta vs ref_delta_true    : {cos(np_delta, ref_delta_true):.9f}")
    print(f"delta rms: torch {np.sqrt((torch_delta**2).mean()):.6f}"
          f"  numpy {np.sqrt((np_delta**2).mean()):.6f}"
          f"  ref {np.sqrt((ref_delta_true**2).mean()):.6f}")


if __name__ == "__main__":
    main()
