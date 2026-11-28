"""h3_audio_block_steps.py — per-step intermediates of resblocks[0], to locate the C divergence.

Prints the rms after each stage of one AMPBlock1 so the C block's probes can be compared
stage by stage instead of only end-to-end.
"""
import struct
import sys

import numpy as np

sys.path.insert(0, "D:/code/Wan2GP")
CKPT = "D:/code/Wan2GP/ckpts/MiniMax-H3-audio_vae_fp32.safetensors"


def rms(t, tag):
    a = t.detach().cpu().numpy()
    print(f"  {tag:<22} rms {np.sqrt((a**2).mean()):.6e}  range [{a.min():.3e}, {a.max():.3e}]")


def main():
    import torch
    from safetensors.torch import load_file
    from models.minimax_h3.audio_vae import MiniMaxH3AudioVAE

    with open("build/blk0.in", "rb") as f:
        C, T = struct.unpack("ii", f.read(8))
        x = np.frombuffer(f.read(), dtype=np.float32).reshape(1, C, T).copy()

    model = MiniMaxH3AudioVAE()
    sd = load_file(CKPT)
    sd = {k: v for k, v in sd.items() if k not in ("latents_mean", "latents_std")}
    model.load_state_dict(sd, strict=False)
    model.eval()
    blk = model.decoder.resblocks[0]

    xt = torch.from_numpy(x)
    rms(xt, "input")
    with torch.no_grad():
        y = xt
        for i in range(3):
            a0 = blk.activations[i * 2 + 0](y)
            c1 = blk.convs1[i](a0)
            a1 = blk.activations[i * 2 + 1](c1)
            c2 = blk.convs2[i](a1)
            rms(a0, f"path{i} act0")
            rms(c1, f"path{i} conv1 (dil={blk.convs1[i].dilation[0]})")
            rms(a1, f"path{i} act1")
            rms(c2, f"path{i} conv2")
        out = blk(xt)
    rms(out, "block output")

    # Dump path-0 intermediates so the C side can be diffed by CONTENT, not just rms.
    with torch.no_grad():
        for tag, t in (("act0", blk.activations[0](xt)),
                       ("conv1", blk.convs1[0](blk.activations[0](xt))),
                       ("act1", blk.activations[1](blk.convs1[0](blk.activations[0](xt))))):
            a = t[0].detach().cpu().numpy().astype(np.float32)
            with open(f"build/ref_{tag}.bin", "wb") as fh:
                fh.write(struct.pack("ii", a.shape[0], a.shape[1])); fh.write(a.tobytes())
            print(f"  wrote build/ref_{tag}.bin {a.shape}")

    # What does the activation alone do to the input?
    with torch.no_grad():
        rms(blk.activations[0](xt), "act[0] alone")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
