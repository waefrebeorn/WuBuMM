"""mlp_probe.py -- isolate block-0's MLP against the engine's own tensors.

The staged comparison localised the defect: attention side tracks the reference (cos 0.947) but the MLP output
is uncorrelated (cos 0.018). This probe takes the ENGINE's x1 (before the MLP) and asks one question: which
SwiGLU split, and which fc1 orientation, reproduces the ENGINE's own MLP output?

Reference semantics (comfy/ldm/minimax/model.py, MLP.forward -> comfy.ops swiglu):
    ff = fc1(h2)            [tokens, 2*ffn]
    gate, up = ff.chunk(2, -1)          gate = FIRST ffn columns, up = SECOND
    sw = silu(gate) * up
    x2 = x1 + gate_mlp * fc2(sw)

The engine may split the other way, or store fc1 as [hidden, 2*ffn] rather than [2*ffn, hidden]. Those produce a
result with essentially no correlation to the reference, which is the signature already measured.
"""
import os

import numpy as np

BUILD = "build"
H, FFN = 5376, 14336
EPS = 1e-5


def load(name, shape=None, dt=np.float32):
    a = np.fromfile(os.path.join(BUILD, name), dtype=dt)
    if shape is not None:
        assert a.size == int(np.prod(shape)), f"{name}: {a.size} != {int(np.prod(shape))}"
        a = a.reshape(shape)
    return a.astype(np.float32)


def main():
    x1 = load("s_x1.bin").reshape(-1, H)          # engine residual after attention branch
    x2e = load("c_block0_output.bin").reshape(-1, H)   # engine residual after MLP
    params = load("c_block_params.bin")
    w_fc1 = load("w_fc1.f16", (2 * FFN, H), np.float16)    # engine-dequantised
    w_fc2 = load("w_fc2.f16", (H, FFN), np.float16)
    norm2 = load("norm2.f32") if os.path.exists(os.path.join(BUILD, "norm2.f32")) else None

    tokens = x1.shape[0]
    P = params[: 6 * H].reshape(6, H)
    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = P

    mlp_engine = x2e - x1
    print(f"tokens={tokens}  engine mlp out rms={float(np.sqrt((mlp_engine*mlp_engine).mean())):.4f}")

    def cos(a, b):
        a = a.reshape(-1).astype(np.float64); b = b.reshape(-1).astype(np.float64)
        return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))

    # The norm2 weight is not dumped; test with it as ones (the reference uses the learned weight, but the SPLIT
    # question is independent of it, and a wrong split shows up as ~0 correlation regardless).
    h2 = x1 / np.sqrt((x1 * x1).mean(axis=-1, keepdims=True) + EPS)
    if norm2 is not None:
        h2 = h2 * norm2
    h2 = h2 * (1.0 + scale_mlp) + shift_mlp

    for orient, w1 in (("fc1 as [2ffn,H]", w_fc1), ("fc1 as H,2ffn (transposed)", np.ascontiguousarray(w_fc1.T))):
        if orient.startswith("fc1 as [2ffn"):
            ff = h2 @ w1.T
        else:
            ff = h2 @ w1
        if ff.shape[1] != 2 * FFN:
            continue
        for split, (g, u) in (
            ("gate=FIRST half (reference)", (ff[:, :FFN], ff[:, FFN:])),
            ("gate=SECOND half (swapped)", (ff[:, FFN:], ff[:, :FFN])),
        ):
            sw = (g / (1.0 + np.exp(-g))) * u
            mlp = (sw @ w_fc2.T) if w_fc2.shape[1] == FFN else (sw @ w_fc2)
            c = cos(mlp, mlp_engine)
            r = float(np.sqrt((mlp * mlp).mean()))
            print(f"  {orient:<28} {split:<30} rms {r:>9.3f}  cos {c:>9.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
