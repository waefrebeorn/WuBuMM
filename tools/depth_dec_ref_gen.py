"""Generate deterministic reference inputs/outputs for the RVQ depth decoder C harness.

Creates:
  rvq_depth_ref_inputs.bin   [seq_len x 4096] F32 — synthetic deterministic input
  rvq_depth_ref_inputs.shape
  rvq_depth_ref_logits0.bin  [seq_len x 1024] F32 — audio_heads[0] logits from C-side comparison
  rvq_depth_ref_hidden.bin   [seq_len x 4096] F32 — last-layer hidden output of rvq forward

Deterministic: torch.Generator(cpu).manual_seed(42) for inputs.
"""
import json
import os
import sys

import numpy as np
import torch

MODEL_DIR = "D:/1aivoice/WuBuMM/models/MiniMax-Music3"
OUT_DIR = "E:/WuBuMM/build/reference_outputs"
SEQ_LEN = 16

from diffusers import MiniMaxMusic3RVQDepthDecoder  # noqa: E402  (custom class in wubu venv)


def save(arr, name):
    base = os.path.join(OUT_DIR, name)
    arr.astype(np.float32).tofile(base + ".bin")
    with open(base + ".shape", "w") as f:
        f.write(",".join(str(d) for d in arr.shape))


def main():
    cfg = json.load(open(os.path.join(OUT_DIR, "rvq_config.json")))
    hidden = cfg["hidden_size"]
    print(f"config: {cfg}")

    rvq = MiniMaxMusic3RVQDepthDecoder.from_pretrained(f"{MODEL_DIR}/rvq_depth_decoder")
    rvq.eval()

    g = torch.Generator("cpu").manual_seed(42)
    inputs = torch.randn(1, SEQ_LEN, hidden, generator=g)

    with torch.no_grad():
        out = rvq(inputs)          # [1, seq, hidden]
        h_last = out[0]            # [seq, hidden]
        logits0 = rvq.audio_heads[0](h_last).float()  # [seq, audio_vocab]

    save(h_last.numpy(), "rvq_depth_ref_hidden")
    save(logits0.numpy(), "rvq_depth_ref_logits0")
    save(inputs[0].numpy(), "rvq_depth_ref_inputs")
    print(f"saved seq={SEQ_LEN} hidden={hidden} vocab={logits0.shape[-1]}")


if __name__ == "__main__":
    main()
