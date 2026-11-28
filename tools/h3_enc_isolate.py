"""h3_enc_isolate.py — is the pre_block error mine, or inherited from the trunk?

Feed the C trunk's own blk7 output into the *reference* pre_block. If the result still differs
from ref_enc_preblock by the same margin, the error arrived with the input (float32 drift through
five downsampling blocks) and pre_block is clean. If the reference reproduces its own preblock
exactly from the C input, then my pre_block has a defect.

This is the same isolate-then-compare move that localised the decoder bugs: never blame the stage
you are looking at until you have swapped one side out.
"""
import os
import struct
import sys

import numpy as np
import torch

ROOT = r"C:/Users/eman5/WuBuMM"
REF = os.path.join(ROOT, "build", "enc")


def load(path):
    with open(path, "rb") as fh:
        c, t = struct.unpack("ii", fh.read(8))
        d = np.frombuffer(fh.read(), np.float32).reshape(c, t)
    return d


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
    sd = {k: v for k, v in sd.items() if k not in ("latents_mean", "latents_std")}
    m.load_state_dict(sd, strict=False)
    m.eval()

    ref_pb = load(os.path.join(REF, "ref_enc_preblock.bin"))   # [32, 40]
    c_pb = load(os.path.join(REF, "c_enc_preblock.bin"))       # [32, 40]
    ref_blk7 = load(os.path.join(REF, "ref_enc_blk7.bin"))     # [2048, 40]
    c_blk7 = load(os.path.join(REF, "c_enc_blk7.bin"))         # [2048, 40]

    print(f"blk7   : cos(C, ref) = {cos(c_blk7, ref_blk7):.9f}")
    print(f"preblock given the C's own blk7 vs reference preblock: {cos(c_pb, ref_pb):.9f}")

    for label, arr in (("reference pre_block on C's blk7", c_blk7),
                       ("reference pre_block on its OWN blk7", ref_blk7)):
        x = torch.from_numpy(arr).unsqueeze(0).transpose(1, 2)     # [1, T, 2048]
        with torch.no_grad():
            out = m.pre_block(x).transpose(1, 2)[0].numpy()        # [32, T]
        print(f"  {label:38s} vs ref preblock: {cos(out, ref_pb):.9f}"
              f"   max|d| {np.abs(out - ref_pb).max():.3e}")


if __name__ == "__main__":
    main()
