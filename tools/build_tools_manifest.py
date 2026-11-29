#!/usr/bin/env python
"""Production-tools manifest: identity, depth, face restore, interpolation, segmentation, alignment.

Same discipline as the others: every filename is checked against the live Hub listing; anything that
does not match prints NO MATCH and is excluded rather than guessed.
"""
import os, json, urllib.request

ROOT = r"C:/Users/eman5/WuBuMM"
OUT = os.path.join(ROOT, "docs", "slerm", "data", "tools_manifest.json")
ENV = os.path.expanduser("~/AppData/Local/hermes/profiles/wubudesk/.env")

tok = None
for line in open(ENV, encoding="utf-8", errors="replace"):
    if line.startswith("HF_TOKEN="):
        tok = line.split("=", 1)[1].strip().strip('"').strip("'")
H = {"Authorization": "Bearer " + tok} if tok else {}
_cache = {}


def listing(rid):
    if rid in _cache:
        return _cache[rid]
    try:
        u = "https://huggingface.co/api/models/%s?blobs=true" % rid
        d = json.loads(urllib.request.urlopen(urllib.request.Request(u, headers=H), timeout=60).read().decode())
        _cache[rid] = {f["rfilename"]: (f.get("size") or 0) / 2 ** 30 for f in d.get("siblings", [])}
    except Exception as e:
        print("LIST FAIL %-46s %s" % (rid[:46], str(e)[:40]))
        _cache[rid] = {}
    return _cache[rid]


# (repo, [substrings], dest, kind, max_gb, note)  -- first match under max_gb wins
TARGETS = [
    ("janpase97/codeformer-pretrained", ["codeformer"], "upscale", "face_restore",
     2.0, "CodeFormer face restore (HF mirror; TencentARC/sczhou ids 404)"),
    ("openai/whisper-large-v3-turbo", ["model.safetensors"], "audio", "asr",
     3.5, "lyric timing / forced alignment"),
    ("depth-anything/Depth-Anything-V2-Small-hf", ["model.safetensors"], "controlnet_aux", "depth",
     0.5, "Depth-Anything V2 small"),
    ("depth-anything/Depth-Anything-V2-Base-hf", ["model.safetensors"], "controlnet_aux", "depth",
     1.5, "Depth-Anything V2 base (sharper)"),
    ("facebook/sam2.1-hiera-base-plus", [".safetensors", ".pt"], "segmentation", "mask",
     1.5, "SAM 2.1 masks for inpainting/rotoscoping"),
    ("Comfy-Org/SeedVR2", [".safetensors"], "upscale", "video_upscale",
     6.0, "SeedVR2 video restoration/upscale - 892k downloads, our missing top-tier upscaler"),
    ("Comfy-Org/RIFE", [".safetensors", ".pth"], "interpolation", "interp", 0.5, "RIFE frame interpolation"),
    ("ApacheOne/insightface", [".onnx", ".safetensors", ".bin"], "insightface", "identity",
     1.0, "ArcFace identity scoring (buffalo_l is GitHub-hosted; this is the HF mirror)"),
]

items, seen = [], set()
for repo, filters, dest, kind, cap, note in TARGETS:
    fs = listing(repo)
    if not fs:
        continue
    hits = [(n, s) for n, s in fs.items()
            if n.endswith((".safetensors", ".pth", ".onnx", ".bin"))
            and any(f.lower() in n.lower() for f in filters)
            and 0 < s <= cap]
    if not hits:
        print("NO MATCH  %-46s filters=%s cap=%.1fGB" % (repo[:46], filters, cap))
        continue
    n, s = max(hits, key=lambda x: x[1])
    if (repo, n) in seen:
        continue
    seen.add((repo, n))
    items.append({"repo_id": repo, "filename": n, "size_gb": round(s, 3), "dest": dest,
                  "tier": 1, "kind": kind, "status": "VERIFIED", "note": note})
    print("  %7.3f GB  %-44s %s" % (s, os.path.basename(n)[:44], dest))

print("\n%d files, %.2f GB total" % (len(items), sum(i["size_gb"] for i in items)))
json.dump({"note": "production toolset; sizes measured from the Hub at build time",
           "items": items}, open(OUT, "w", encoding="utf-8"), indent=1)
print("wrote", OUT)
