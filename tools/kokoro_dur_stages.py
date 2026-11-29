"""kokoro_dur_stages.py — per-block dumps of Kokoro's DurationEncoder.

pred_tenc measured cos 0.0009 in C, i.e. structurally wrong rather than drifted, so the whole block
cannot be trusted. This dumps what each of the three (BiLSTM, AdaLayerNorm) blocks actually produces
so the C side can be diffed block by block instead of at the end.

Writes ref_dur_<b>.bin  [T, 640] after block b (post re-concat, which is what feeds the next block).
"""
import os
import sys

import torch

ROOT = r"C:/Users/eman5/WuBuMM"
KOK = os.path.join(ROOT, "models", "kokoro")


def dump(tag, t):
    t = t.detach().float().cpu().contiguous()
    with open(os.path.join(ROOT, "build", "kokoro", f"ref_{tag}.bin"), "wb") as f:
        shape = tuple(t.shape)
        f.write(int(shape[0]).to_bytes(4, "little"))
        f.write(int(shape[1]).to_bytes(4, "little"))
        f.write(t.numpy().tobytes())
    print(f"  ref_{tag:12s} {shape}  rms {t.pow(2).mean().sqrt().item():.6f}")


def main():
    from kokoro import KModel

    m = KModel(config=os.path.join(KOK, "config.json"),
               model=os.path.join(KOK, "kokoro-v1_0.pth"))
    m.eval()

    # replay the exact call the reference script makes, using its own dumps as input
    def load(tag, as_int=False):
        p = os.path.join(ROOT, "build", "kokoro", f"ref_{tag}.bin")
        with open(p, "rb") as f:
            a = int.from_bytes(f.read(4), "little")
            b = int.from_bytes(f.read(4), "little")
            buf = f.read()
        dt = torch.int32 if as_int else torch.float32
        t = torch.frombuffer(bytearray(buf), dtype=dt).reshape(a, b)
        return t

    bert = load("bert")                      # [768, T]
    style = load("style")                    # [1,128]
    d_en = m.bert_encoder(bert.T.unsqueeze(0)).transpose(-1, -2)   # [1,512,T]
    T = d_en.shape[-1]
    print(f"T={T}")

    # AdaLayerNorm wants [B, style_dim] = [1,128]; expanding to [1,1,128] silently breaks fc
    s = style.view(1, -1) if style.dim() == 2 else style
    mask = torch.zeros(1, T, dtype=torch.bool)
    lengths = torch.LongTensor([T])

    de = m.predictor.text_encoder
    x = d_en.permute(2, 0, 1)                 # [T,1,C]
    sc = s.expand(x.shape[0], x.shape[1], -1)
    x = torch.cat([x, sc], axis=-1)
    x = x.transpose(0, 1).transpose(-1, -2)    # [1,640,T]

    for i, block in enumerate(de.lstms):
        if type(block).__name__ == "AdaLayerNorm":
            x = block(x.transpose(-1, -2), s).transpose(-1, -2)
            x = torch.cat([x, sc.permute(1, 2, 0)], axis=1)
        else:
            y = x.transpose(-1, -2)
            y, _ = block(y)
            x = y.transpose(-1, -2)
        print(f"  block {i} ({type(block).__name__}) -> {tuple(x.shape)}")
        if i % 2 == 1:
            dump(f"dur_b{i}", x[0].T)          # [T,640] post re-concat

    return 0


if __name__ == "__main__":
    sys.exit(main())
