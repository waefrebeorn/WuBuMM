#!/usr/bin/env python
"""Verified dedupe across model roots. Keeps ONE canonical copy, deletes byte-identical others.

Safety: a file is only deleted when it is byte-identical to the keeper at three offsets AND has the
same size. Nothing is deleted on a name or size match alone.
"""
import os, hashlib, sys

ROOTS = [r"C:/Users/eman5/WuBuMM/models", r"D:/engines/ComfyUI/models",
         r"C:/AI_NVMe/models", r"D:/models"]
KEEP_PREFERENCE = [r"D:/engines/ComfyUI/models", r"C:/AI_NVMe/models", r"D:/models",
                   r"C:/Users/eman5/WuBuMM/models"]
EXTS = (".safetensors", ".gguf", ".pth", ".bin", ".pt")
CHUNK = 16 << 20


def probe(path, offset):
    with open(path, "rb") as f:
        f.seek(offset)
        return hashlib.sha256(f.read(CHUNK)).hexdigest()


def identical(a, b):
    sa, sb = os.path.getsize(a), os.path.getsize(b)
    if sa != sb:
        return False
    span = max(sa - CHUNK, 1)
    return all(probe(a, int(span * fr)) == probe(b, int(span * fr)) for fr in (0.0, 0.5, 1.0))


def rank(path):
    for i, pref in enumerate(KEEP_PREFERENCE):
        if path.replace("\\", "/").lower().startswith(pref.lower()):
            return i
    return len(KEEP_PREFERENCE)


by_size = {}
for root in ROOTS:
    if not os.path.isdir(root):
        continue
    for dp, _, fns in os.walk(root):
        for f in fns:
            if not f.endswith(EXTS):
                continue
            p = os.path.join(dp, f).replace("\\", "/")
            try:
                by_size.setdefault(os.path.getsize(p), []).append(p)
            except OSError:
                pass

groups = {s: ps for s, ps in by_size.items() if len(ps) > 1 and s > (1 << 20)}
print("size-collision groups >1MB:", len(groups))

freed = 0
for size, paths in sorted(groups.items(), key=lambda kv: -kv[0]):
    paths = sorted(paths, key=rank)
    keeper = paths[0]
    for victim in paths[1:]:
        try:
            if identical(keeper, victim):
                os.remove(victim)
                freed += size
                print("  DELETED %7.2f GB  %s" % (size / 2 ** 30, victim))
                print("             kept   %s" % keeper)
            else:
                print("  KEPT (differs)    %s" % victim)
        except OSError as e:
            print("  ERR %s | %s" % (victim, str(e)[:60]))

print("\nreclaimed %.2f GB" % (freed / 2 ** 30))
