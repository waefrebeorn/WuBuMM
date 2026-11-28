"""kokoro_export.py — turn the Kokoro .pth into a single safetensors the C11 engine can mmap.

The checkpoint is a dict of state dicts keyed bert / bert_encoder / predictor / text_encoder /
decoder, saved by torch. The engine reads safetensors (src/wubumm_safetensors.c), so flatten it to
one file with dotted keys and dump the exact tensor shapes — the port must be written against those
shapes, not against assumptions about ALBERT defaults (embedding_size is the classic trap: ALBERT's
default is 128 with a 128->hidden projection, and Kokoro may or may not override it).

Also writes the vocab as JSON so the C side can build the phoneme table without parsing Python.
"""
import json
import os
import sys

import torch

ROOT = r"C:/Users/eman5/WuBuMM"
KOK = os.path.join(ROOT, "models", "kokoro")


def main():
    pth = os.path.join(KOK, "kokoro-v1_0.pth")
    sd = torch.load(pth, map_location="cpu", weights_only=True)

    flat = {}
    for module, sub in sd.items():
        for k, v in sub.items():
            flat[f"{module}.{k}"] = v.detach().to(torch.float32).contiguous()

    total = sum(t.numel() for t in flat.values())
    print(f"modules: {list(sd.keys())}")
    print(f"tensors: {len(flat)}   params: {total/1e6:.2f} M")

    # structure summary: the shapes that decide the port
    print("\n--- bert (ALBERT) ---")
    for k, v in flat.items():
        if k.startswith("bert."):
            print(f"  {k:62s} {tuple(v.shape)}")
    print("\n--- top-level heads ---")
    for k, v in flat.items():
        if k.startswith(("bert_encoder.", "text_encoder.")):
            print(f"  {k:62s} {tuple(v.shape)}")
    print("\n--- predictor ---")
    for k, v in flat.items():
        if k.startswith("predictor.") and ("lstm" in k or "duration" in k or "shared" in k):
            print(f"  {k:62s} {tuple(v.shape)}")
    print("\n--- decoder (first 12) ---")
    n = 0
    for k, v in flat.items():
        if k.startswith("decoder."):
            print(f"  {k:62s} {tuple(v.shape)}")
            n += 1
            if n >= 12:
                print("  ...")
                break

    out = os.path.join(KOK, "kokoro-v1_0.safetensors")
    from safetensors.torch import save_file
    save_file(flat, out)
    print(f"\nwrote {out}  {os.path.getsize(out)/2**30:.2f} GiB  ({len(flat)} tensors)")

    cfg = json.load(open(os.path.join(KOK, "config.json"), encoding="utf-8"))
    with open(os.path.join(KOK, "vocab.json"), "w", encoding="utf-8") as f:
        json.dump({"n_token": cfg["n_token"], "vocab": cfg["vocab"]}, f, ensure_ascii=False, indent=0)
    print(f"wrote vocab.json  ({len(cfg['vocab'])} entries, n_token={cfg['n_token']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
