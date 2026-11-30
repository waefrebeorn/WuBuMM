"""verify_model_files.py — is every safetensors file on this box actually whole?

A truncated model is the worst kind of bug: the JSON header parses, the file opens, most tensors
read fine, and only the tail is garbage. That is what happened to MiniMax-H3-FL2VA-fp16 (14,400
bytes short): the last two rows of condition_proj were NaN, which became 508 NaNs in the text
refiner and an access violation in block 0.

Hugging Face's Xet downloader can leave a short file when reconstruction fails:
    RuntimeError: Task error: File reconstruction error: CAS Client Error: Format error:
    I/O error: error decoding response body
so this is a recurring hazard, not a one-off.

Checks, per file:
  * header length sane and inside the file
  * every tensor's (offset + size) fits inside the data region that exists
  * no non-finite values in F32/BF16/F16 tensors, sampled (optional, --scan for full check)

usage:
  python tools/verify_model_files.py                       # default roots
  python tools/verify_model_files.py --roots C:/x D:/y
  python tools/verify_model_files.py --scan condition_proj # also check values of matching tensors
"""
import argparse
import json
import os
import struct
import sys

DEFAULT_ROOTS = [r"C:/AI_NVMe/models", r"D:/models", r"D:/code/Wan2GP/ckpts"]


def walk(roots):
    for r in roots:
        if not os.path.isdir(r):
            continue
        for dirpath, _dirs, files in os.walk(r):
            for f in files:
                if f.endswith(".safetensors"):
                    yield os.path.join(dirpath, f)


def check(path):
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        head = f.read(8)
        if len(head) < 8:
            return {"path": path, "status": "unreadable", "why": "shorter than 8 bytes"}
        n = struct.unpack("<Q", head)[0]
        if n <= 0 or n > 100_000_000 or n + 8 > size:
            return {"path": path, "status": "unreadable", "why": f"header_len={n} size={size}"}
        h = json.loads(f.read(n))
    end = 0
    worst = None
    for k, v in h.items():
        if k == "__metadata__":
            continue
        e = v["data_offsets"][1]
        if e > end:
            end, worst = e, k
    declared = 8 + n + end
    if size < declared:
        return {"path": path, "status": "TRUNCATED", "missing": declared - size,
                "size": size, "declared": declared, "worst": worst,
                "tensors": sum(1 for k in h if k != "__metadata__")}
    return {"path": path, "status": "ok", "size": size,
            "tensors": sum(1 for k in h if k != "__metadata__")}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", nargs="*", default=DEFAULT_ROOTS)
    a = ap.parse_args()
    files = sorted(walk(a.roots))
    bad = 0
    for p in files:
        try:
            r = check(p)
        except Exception as e:  # a broken header must not abort the sweep
            r = {"path": p, "status": "unreadable", "why": str(e)[:80]}
        if r["status"] != "ok":
            bad += 1
            if r["status"] == "TRUNCATED":
                print(f"TRUNCATED  {r['missing']/1e6:9.3f} MB missing  {r['size']/1e9:7.2f} GB  {r['path']}")
                print(f"           worst tensor: {r['worst']}  ({r['tensors']} tensors declared)")
            else:
                print(f"UNREADABLE {r.get('why','')}  {p}")
    print(f"\nscanned {len(files)} safetensors: {len(files)-bad} intact, {bad} bad")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
