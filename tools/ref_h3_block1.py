"""One H3 DiT block, fp32, on the engine's exact 47-row input -- the test that decides why block 0 reads
0.99276 against the oracle while the isolated 8-token gate read 0.99998.

If this also reads ~0.9928, the block matches the reference and the gap is int8 amplification at this
activation scale. If it reads ~0.9999, the engine's model path around the block (attention batching,
slot handling) is wrong, because the block itself is fine.

Inputs are the engine's, not fresh random ones:
    hidden     build/_cmp_embed.f32   (47 x 5376, verified cos 1.000000000 vs the reference)
    rope       build/_engrope_{cos,sin}.f32 (47 x 96, verified max|d| 2.5e-6)
    temb       adaln_t_table row 1024 == t 1.0 == the engine's sigma 1.0 step
    slots      inverse_indices(0) * 3 + tag  ->  text 1, audio 2, video 0
Output is compared against build/_blk2/blk0.f32 (the engine's state after block 0).
"""
import json
import sys

import numpy as np
import torch

sys.path.insert(0, r"C:\Users\eman5\WuBuMM\reference\ComfyUI-RH-MiniMax-H3")
sys.path.insert(0, "tools")
from minimax_h3_nodes.runtime.dit._impl import MiniMaxH3DiTBlock, MiniMaxH3DiTConfig  # noqa: E402
from ref_h3_oracle import Ckpt  # noqa: E402

H = 5376
SEQ = 47
WD = "D:/models/h3_q8_weights"

torch.set_grad_enabled(False)

meta = json.load(open("build/_ref_h3_meta.json"))
tags = np.array(meta["token_tags"])[:SEQ]
print("tags", tags.tolist())

hidden = np.fromfile("build/_cmp_embed.f32", dtype=np.float32).reshape(SEQ, H)
cos = np.fromfile("build/_engrope_cos.f32", dtype=np.float32).reshape(SEQ, 96)
sin = np.fromfile("build/_engrope_sin.f32", dtype=np.float32).reshape(SEQ, 96)
table = np.fromfile(f"{WD}/adaln_t_table.f32", dtype=np.float32).reshape(1025, 8)
temb = table[1024]  # t = 1.0 -> pos 1024, weight 1.0, i.e. the last row
print("temb", np.round(temb, 5).tolist())

cfg = MiniMaxH3DiTConfig(adaln_curve_grid=1025, time_embed_dim=8)
blk = MiniMaxH3DiTBlock(cfg, dtype=torch.float32, device="cpu", attention_backend="sdpa", attention_function=None)
ck = Ckpt("D:/models/h3/minimax_h3_pi4step_f16.safetensors")
sd = {k: ck.get("blocks.0." + k) for k in blk.state_dict().keys()}
blk.load_state_dict(sd, assign=True)
blk.eval()
del sd

x = torch.from_numpy(hidden)                       # packed: [seq, H] (no batch dim)
ci = torch.from_numpy(tags.astype(np.int64))       # slots for t_idx 0
# The block takes ONE combined cache [S, 96] = cat(cos[:48], sin[:48]) and splits it itself
# (_apply_rope_qk, attention.py:262). Passing separate cos and sin makes it read sin from cos[:, 48:]
# -- which silently produced a 5% error here and looked like an engine bug.
cache = np.concatenate([cos[:, :48], sin[:, :48]], axis=-1)
rc = (torch.from_numpy(cache), None)
cu = torch.tensor([0, SEQ], dtype=torch.int32)

try:
    out = blk(x, timestep_embedding=torch.from_numpy(temb).unsqueeze(0), combined_indices=ci,
              rope_cache=rc, cu_seqlens=cu, max_seqlen=SEQ)
except Exception as exc:  # shape contract, reported verbatim rather than guessed at
    print("block call failed:", type(exc).__name__, exc)
    raise

got = out.reshape(SEQ, H).numpy().astype(np.float32)
eng = np.fromfile("build/_blk2/blk0.f32", dtype=np.float32).reshape(SEQ, H)
cos_sim = float(eng.ravel() @ got.ravel() / (np.linalg.norm(eng) * np.linalg.norm(got) + 1e-30))
print(f"\nblock 0: engine vs fp32 reference block")
print(f"  cos {cos_sim:.9f}  max|diff| {np.abs(eng - got).max():.4g}  "
      f"rms {np.sqrt((eng ** 2).mean()):.4f} vs {np.sqrt((got ** 2).mean()):.4f}")
print("  VERDICT:", "block matches; gap is quantisation" if cos_sim >= 0.999
      else "block itself diverges -- the model path around it is suspect")
