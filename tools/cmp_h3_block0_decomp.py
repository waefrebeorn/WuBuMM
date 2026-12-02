"""Decompose the block-0 gap: how much is the input (the refiner's 1.3e-4 text error) and how much is
the block itself?

runs the same fp32 reference block twice on the same rope/slots/temb:
    A) the oracle's own block-0 input   -> must match the oracle trace, else the harness is wrong
    B) the engine's packed embedding    -> the input we actually produce
then compares each against the engine's block-0 state.
"""
import sys

import numpy as np
import torch

sys.path.insert(0, r"C:\Users\eman5\WuBuMM\reference\ComfyUI-RH-MiniMax-H3")
sys.path.insert(0, "tools")
from minimax_h3_nodes.runtime.dit._impl import MiniMaxH3DiTBlock, MiniMaxH3DiTConfig  # noqa: E402
from ref_h3_oracle import Ckpt  # noqa: E402

H, SEQ = 5376, 47
WD = "D:/models/h3_q8_weights"
torch.set_grad_enabled(False)

cos = np.fromfile("build/_engrope_cos.f32", dtype=np.float32).reshape(SEQ, 96)
sin = np.fromfile("build/_engrope_sin.f32", dtype=np.float32).reshape(SEQ, 96)
cache = np.concatenate([cos[:, :48], sin[:, :48]], axis=-1)
rc = (torch.from_numpy(cache), None)
temb = np.fromfile(f"{WD}/adaln_t_table.f32", dtype=np.float32).reshape(1025, 8)[1024]
tags = np.array([1] * 8 + [2] * 26 + [0] * 13, dtype=np.int64)

cfg = MiniMaxH3DiTConfig(adaln_curve_grid=1025, time_embed_dim=8)
blk = MiniMaxH3DiTBlock(cfg, dtype=torch.float32, device="cpu", attention_backend="sdpa",
                        attention_function=None)
ck = Ckpt("D:/models/h3/minimax_h3_pi4step_f16.safetensors")
sd = {k: ck.get("blocks.0." + k) for k in blk.state_dict().keys()}
blk.load_state_dict(sd, assign=True)
blk.eval()
del sd


def run(hidden):
    out = blk(torch.from_numpy(hidden), timestep_embedding=torch.from_numpy(temb).unsqueeze(0),
              combined_indices=torch.from_numpy(tags), rope_cache=rc, cu_seqlens=torch.tensor([0, SEQ]),
              max_seqlen=SEQ)
    return out.reshape(SEQ, H).numpy().astype(np.float32)


def cos_sim(a, b):
    return float(a.ravel() @ b.ravel() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


engine_h = np.fromfile("build/_cmp_embed.f32", dtype=np.float32).reshape(SEQ, H)
oracle_h = np.fromfile("build/_refin_hidden.f32", dtype=np.float32).reshape(64, H)[:SEQ]
engine_out = np.fromfile("build/_blk2/blk0.f32", dtype=np.float32).reshape(SEQ, H)
oracle_out = np.fromfile("build/_ref_trace.f32", dtype=np.float32).reshape(50, 64, H)[0][:SEQ] \
    if False else np.fromfile("build/_ref_trace_partial.f32", dtype=np.float32).reshape(44, 64, H)[0][:SEQ]

a = run(oracle_h)
b = run(engine_h)
print(f"A  fp32 block(oracle input) vs oracle trace : cos {cos_sim(a, oracle_out):.9f}  "
      f"rms {np.sqrt((a**2).mean()):.4f} vs {np.sqrt((oracle_out**2).mean()):.4f}")
print(f"B  fp32 block(engine input) vs A             : cos {cos_sim(b, a):.9f}  "
      f"rms {np.sqrt((b**2).mean()):.4f} vs {np.sqrt((a**2).mean()):.4f}")
print(f"C  engine block-0 vs A (oracle input)        : cos {cos_sim(engine_out, a):.9f}")
print(f"D  engine block-0 vs B (engine input)        : cos {cos_sim(engine_out, b):.9f}  "
      f"rms {np.sqrt((engine_out**2).mean()):.4f} vs {np.sqrt((b**2).mean()):.4f}")
print()
print("A ~ 1.0      -> harness and rope are right")
print("B < 1.0      -> how much of the gap is the engine's input (text rows at 0.9998651)")
print("D < 0.999    -> what is left is inside the block (weights/attention/numerics)")
