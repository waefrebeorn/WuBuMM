"""workflow_gap.py — what the official workflows actually load, versus what this box actually has.

The workflow templates are the spec: each one names the exact checkpoint/LoRA/VAE/encoder files its
nodes load. Downloading by model family is guesswork; downloading by filename is not. This walks
every template in docs/slerm/data/slerm_templates.json, pulls the template JSON from
Comfy-Org/workflow_templates, extracts the literal weight filenames, and diffs them against the
files present on disk.

Output: build/workflow_gap.json + a ranked report. Ranked by how many templates need a file, because
a file that unlocks 4 workflows is worth more than one that unlocks 1.

Usage: python tools/workflow_gap.py [--limit N]
"""
import argparse
import json
import os
import re
import sys
import urllib.request

ROOT = r"C:/Users/eman5/WuBuMM"
TPL_JSON = os.path.join(ROOT, "docs", "slerm", "data", "slerm_templates.json")
CACHE = os.path.join(ROOT, "build", "tpl")
RAW = "https://raw.githubusercontent.com/Comfy-Org/workflow_templates/main/templates/{}.json"

# where weights can legitimately live on this machine
SCAN_ROOTS = [
    r"D:/engines/ComfyUI/models",
    os.path.join(ROOT, "models"),
    r"D:/code/Wan2GP/ckpts",
]

WEIGHT_RE = re.compile(
    r"([A-Za-z0-9][\w\-.() +/]*\.(?:safetensors|ckpt|pth|pt|gguf|onnx|bin))", re.IGNORECASE)

# node class -> what kind of asset it loads (kept coarse: we only need "is this file present")
KIND_HINTS = [
    ("CheckpointLoader", "checkpoint"),
    ("UNETLoader", "diffusion_model"),
    ("UnetLoaderGGUF", "diffusion_model"),
    ("CLIPLoader", "text_encoder"),
    ("DualCLIPLoader", "text_encoder"),
    ("VAELoader", "vae"),
    ("LoraLoader", "lora"),
    ("ControlNetLoader", "controlnet"),
    ("UpscaleModelLoader", "upscale"),
    ("AudioEncoderLoader", "audio_encoder"),
]


def fetch(tid):
    os.makedirs(CACHE, exist_ok=True)
    p = os.path.join(CACHE, tid + ".json")
    if os.path.exists(p) and os.path.getsize(p) > 100:
        return open(p, encoding="utf-8", errors="replace").read()
    try:
        with urllib.request.urlopen(RAW.format(tid), timeout=45) as r:
            txt = r.read().decode("utf-8", "replace")
        open(p, "w", encoding="utf-8").write(txt)
        return txt
    except Exception as e:
        return None


def local_index():
    """basename -> full path, for every weight file on disk."""
    idx = {}
    for root in SCAN_ROOTS:
        if not os.path.isdir(root):
            continue
        for dirpath, _dirs, files in os.walk(root):
            if ".cache" in dirpath.replace("\\", "/").split("/"):
                continue
            for f in files:
                if f.lower().endswith((".safetensors", ".ckpt", ".pth", ".pt", ".gguf", ".onnx", ".bin")):
                    idx.setdefault(f.lower(), os.path.join(dirpath, f))
    return idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    spec = json.load(open(TPL_JSON, encoding="utf-8"))
    templates = spec["templates"]
    if a.limit:
        templates = templates[:a.limit]
    have = local_index()
    print(f"local weight files: {len(have)}")

    rows, missing = [], {}
    fetched = failed = 0
    for t in templates:
        tid = t["id"]
        txt = fetch(tid)
        if txt is None:
            failed += 1
            continue
        fetched += 1
        raws = sorted({m.group(1).strip() for m in WEIGHT_RE.finditer(txt)})
        # templates often carry full URLs; keep the basename as the identity and the URL as its hint
        names, url_of = [], {}
        for r in raws:
            if len(r) >= 140:
                base = r.rsplit("/", 1)[-1]
            else:
                base = r.replace("\\", "/").rsplit("/", 1)[-1]
            if not base or base in names:
                continue
            names.append(base)
            if "/" in r and not r.startswith("hf.co") and base != r:
                url_of[base] = r
        # drop obvious non-weights
        names = [n for n in names if len(n) < 140 and not n.lower().endswith((".json", ".py"))]
        need, got = [], []
        url_of = url_of if "url_of" in dir() else {}
        for n in names:
            base = os.path.basename(n.replace("\\", "/")).lower()
            if base in have:
                got.append(n)
            else:
                need.append(n)
                missing.setdefault(base.lower(), {"file": n, "templates": [], "count": 0,
                                                  "url": url_of.get(n, ""),
                                                  "kind": next((k for key, k in KIND_HINTS
                                                                if key.lower() in txt.lower()), "")})
                missing[base.lower()]["templates"].append(tid)
                missing[base.lower()]["count"] += 1
        rows.append({"id": tid, "title": t.get("title"), "models": t.get("models"),
                     "required": names, "present": got, "missing": need})

    print(f"templates fetched: {fetched} (failed {failed})")

    gaps = sorted(missing.values(), key=lambda r: -r["count"])
    print(f"\n{len(gaps)} distinct weight files are referenced by templates but absent\n")
    byid = {r["id"]: r for r in rows}
    video_ids = {tid for tid in byid if tid.startswith("video_")}
    print(f"{'#tpl':>5s} {'#vid':>5s}  {'file':62s}")
    for g in gaps[:28]:
        nvid = sum(1 for t in g["templates"] if t in video_ids)
        print(f"{g['count']:5d} {nvid:5d}  {g['file'][:62]:62s}")
    print("\n--- video-only gaps (these are the 'show' pipeline) ---")
    for g in gaps:
        vt = [t for t in g["templates"] if t in video_ids]
        if vt:
            print(f"{len(vt):3d} video tpl  {g['file'][:60]:60s}  <- {vt[0]}")

    out = os.path.join(ROOT, "build", "workflow_gap.json")
    json.dump({"templates": rows, "gaps": gaps, "present_count": len(have)}, open(out, "w", encoding="utf-8"), indent=1)
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
