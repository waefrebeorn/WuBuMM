"""kokoro_enc_probe.py — dump the encode block's internals to localise the C mismatch.

C's decoder encode output measured cos 0.486 against ref_dec_encode while its input (asr) is exact,
so the fault is inside AdainResBlk1d(514 -> 1024). This dumps the same three boundaries the C side
traces: after norm1+actv, after conv1, and the shortcut.
"""
import os
import sys

import torch

ROOT = r"C:/Users/eman5/WuBuMM"
KOK = os.path.join(ROOT, "models", "kokoro")
OUT = os.path.join(ROOT, "build", "kokoro")


def load(tag):
    with open(os.path.join(OUT, f"ref_{tag}.bin"), "rb") as f:
        a = int.from_bytes(f.read(4), "little")
        b = int.from_bytes(f.read(4), "little")
        return torch.frombuffer(bytearray(f.read()), dtype=torch.float32).reshape(a, b).clone()


def dump(tag, t):
    t = t.detach().float().cpu().contiguous()
    with open(os.path.join(OUT, f"ref_{tag}.bin"), "wb") as f:
        f.write(int(t.shape[0]).to_bytes(4, "little"))
        f.write(int(t.shape[1]).to_bytes(4, "little"))
        f.write(t.numpy().tobytes())
    print(f"  ref_{tag:11s} {tuple(t.shape)}  rms {t.pow(2).mean().sqrt().item():.6f}")


def main():
    from kokoro import KModel

    m = KModel(config=os.path.join(KOK, "config.json"),
               model=os.path.join(KOK, "kokoro-v1_0.pth"))
    m.eval()

    asr = load("asr").unsqueeze(0)        # [1,512,103]
    f0 = load("f0").view(1, 1, -1)
    n = load("n").view(1, 1, -1)
    s = load("style")                     # [1,128]

    dec = m.decoder
    with torch.no_grad():
        Fc = dec.F0_conv(f0)
        Nc = dec.N_conv(n)
        x = torch.cat([asr, Fc, Nc], axis=1)
        blk = dec.encode
        dump("enc_input", x[0])
        h = blk.norm1(x, s)
        dump("blk_adain1_pre", h[0])
        h = blk.actv(h)
        dump("blk_adain1", h[0])
        h = blk.pool(h)
        h = blk.conv1(h)
        dump("blk_conv1", h[0])
        h2 = blk.norm2(h, s)
        h2 = blk.actv(h2)
        h2 = blk.conv2(h2)
        sc = blk._shortcut(x)
        dump("blk_res", h2[0])
        dump("blk_short", sc[0])
        print("  shortcut rms", sc.pow(2).mean().sqrt().item())
        out = (h2 + sc) * torch.rsqrt(torch.tensor(2))
        dump("enc_out", out[0])
        # also dump the conv1 kernel actually in use after weight_norm
        w = blk.conv1.weight
        dump("enc_conv1_w", w.reshape(w.shape[0], -1))
        dump("enc_conv1x1_w", blk.conv1x1.weight.reshape(blk.conv1x1.weight.shape[0], -1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
