#!/usr/bin/env python3
"""Oracle AMP-block sub-steps for resblocks[0] (stage0 block0, k=0): act0, conv1, act1, conv2, +res."""
import json
import os
import sys

import numpy as np
import torch
from safetensors import safe_open

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "reference", "ComfyUI-RH-MiniMax-H3",
                                 "minimax_h3_nodes", "vendor"))
from minimax_h3_audio_vae import DacAudioVAE  # noqa: E402

OUT = "C:/HOT/cache/audstages"


def save(name, t):
    a = t.detach().float().cpu().numpy()
    a.astype(np.float32).tofile(os.path.join(OUT, "orc_amp_" + name + ".f32"))
    print("%s %s rms=%.6f" % (name, a.shape, float(np.sqrt((a.astype(np.float64) ** 2).mean()))))


def main():
    vae_path = sys.argv[1]
    device = torch.device("cpu")
    f = safe_open(vae_path, framework="pt")
    kw = {"vae_latent_channels": 32, "decoder_dim": 1024, "latent_dim": 2048, "sample_rate": 32000}
    model = DacAudioVAE(**kw).to(device, torch.float32).eval()
    sd = {}
    for k in f.keys():
        if k in ("latents_mean", "latents_std") or k.startswith("encoder."):
            continue
        t = f.get_tensor(k)
        if t.dtype != torch.float32:
            t = t.float()
        if k.endswith(".weight_g"):
            k = k[:-len("weight_g")] + "parametrizations.weight.original0"
        elif k.endswith(".weight_v"):
            k = k[:-len("weight_v")] + "parametrizations.weight.original1"
        sd[k] = t.to(device, torch.float32)
    model.load_state_dict(sd, strict=False)

    x = torch.from_numpy(np.fromfile(os.path.join(OUT, "orc_up0.f32"), dtype=np.float32).reshape(1, 512, 890)).clone()
    blk = model.decoder.resblocks[0]
    print("block0 channels=%d convs1[0] kernel=%s dilation=%s" % (
        blk.convs1[0].in_channels, blk.convs1[0].kernel_size, blk.convs1[0].dilation))
    print("act0 alpha[:4]=%s beta[:4]=%s logscale=%s" % (
        blk.activations[0].act.alpha.detach().numpy()[:4],
        blk.activations[0].act.beta.detach().numpy()[:4],
        blk.activations[0].act.alpha_logscale))
    with torch.no_grad():
        xt = blk.activations[0](x)
        save("act0", xt)
        xt = blk.convs1[0](xt)
        save("conv1", xt)
        xt = blk.activations[1](xt)
        save("act1", xt)
        xt = blk.convs2[0](xt)
        save("conv2res", xt + x)


if __name__ == "__main__":
    main()
