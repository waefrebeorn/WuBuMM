"""show_workflows.py — find the workflows that produce an actual show (video, talking head, lipsync).

Our 80-template snapshot only carries one local video template (FastH3 OmniRef r2v); the rest of the
video surface in that snapshot is API-only (Kling, PixVerse, VEED, HeyGen), which is a different
product and cannot be ported. The repo's live index is larger, so this pulls it, filters to
locally-runnable video/talking/lipsync templates, downloads each one, and extracts the exact weight
files it loads. Those filenames are the download list for the show pipeline.

Usage: python tools/show_workflows.py [--all]
"""
import json
import os
import re
import sys
import urllib.request

ROOT = r"C:/Users/eman5/WuBuMM"
OUT = os.path.join(ROOT, "build", "show_workflows.json")
CACHE = os.path.join(ROOT, "build", "tpl")
INDEX = "https://raw.githubusercontent.com/Comfy-Org/workflow_templates/main/templates/index.json"
RAW = "https://raw.githubusercontent.com/Comfy-Org/workflow_templates/main/templates/{}.json"

WEIGHT_RE = re.compile(r"([A-Za-z0-9][\w\-. ()+/]*\.(?:safetensors|ckpt|pth|pt|gguf|onnx))",
                       re.IGNORECASE)
# a template is "show" material if it moves time forward: video, talking, lipsync, audio-driven
SHOW_KEYS = ("video", "i2v", "t2v", "s2v", "talk", "lipsync", "lip_sync", "animate", "motion",
             "audio", "sfx", "voice", "avat", "portrait")
# names that mean "hosted API, not portable"
API_KEYS = ("kling", "pixverse", "veed", "heygen", "veo", "sora", "runway", "luma", "pika",
            "hailuo", "seedance", "dreamina", "grok", "gemini", "ideogram", "bria", "meshy",
            "mirelo", "clarity", "higgsfield", "grok", "qwen_api", "wan_api")


def get(url, timeout=45):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read().decode("utf-8", "replace")


def main():
    try:
        idx = json.loads(get(INDEX))
    except Exception as e:
        print("index fetch failed:", type(e).__name__, e)
        return 1
    # index.json is a list of 12 CATEGORIES, each with its own "templates" array
    entries = []
    for cat in (idx if isinstance(idx, list) else [idx]):
        if not isinstance(cat, dict):
            continue
        for t in cat.get("templates", []):
            entries.append(t)
    print(f"live catalog entries: {len(entries)} across {len(idx)} categories")

    picked = []
    for e in entries:
        name = (e.get("name") or e.get("id") or "") if isinstance(e, dict) else str(e)
        low = (name + " " + str((e.get("title") if isinstance(e, dict) else ""))).lower()
        if not any(k in low for k in SHOW_KEYS):
            continue
        hosted = name.lower().startswith("api_") or any(k in low for k in API_KEYS)
        picked.append((name, hosted))
    local = [n for n, h in picked if not h]
    print(f"show-related: {len(picked)}  (locally runnable: {len(local)}, hosted-only: {len(picked)-len(local)})")

    os.makedirs(CACHE, exist_ok=True)
    rows = []
    for name in sorted(local):
        p = os.path.join(CACHE, name + ".json")
        txt = None
        if os.path.exists(p) and os.path.getsize(p) > 100:
            txt = open(p, encoding="utf-8", errors="replace").read()
        else:
            try:
                txt = get(RAW.format(name))
                open(p, "w", encoding="utf-8").write(txt)
            except Exception:
                txt = None
        if not txt:
            rows.append({"id": name, "error": "fetch failed"})
            continue
        names = sorted({m.group(1).rsplit("/", 1)[-1].strip() for m in WEIGHT_RE.finditer(txt)})
        rows.append({"id": name, "weights": names})

    haveall = set()
    for root in [r"D:/engines/ComfyUI/models", os.path.join(ROOT, "models"), r"D:/code/Wan2GP/ckpts"]:
        for dp, _d, fs in os.walk(root):
            if ".cache" in dp.replace("\\", "/").split("/"):
                continue
            for f in fs:
                haveall.add("".join(ch for ch in f.lower() if ch.isalnum()))

    print(f"\n{'workflow':44s} {'files':>5s} {'have':>5s}  missing")
    gapcount = {}
    for r in rows:
        if "weights" not in r:
            print(f"{r['id'][:44]:44s}   FAILED")
            continue
        w = r["weights"]
        miss = [x for x in w if "".join(c for c in x.lower() if c.isalnum()) not in haveall]
        for m in miss:
            gapcount[m] = gapcount.get(m, 0) + 1
        if not w:
            continue
        print(f"{r['id'][:44]:44s} {len(w):5d} {len(w)-len(miss):5d}  {', '.join(miss[:2])[:40]}")

    print("\n--- most-needed missing files across show workflows ---")
    for f, c in sorted(gapcount.items(), key=lambda x: -x[1])[:14]:
        print(f"  {c:2d}x  {f[:82]}")

    json.dump({"workflows": rows, "gaps": gapcount}, open(OUT, "w", encoding="utf-8"), indent=1)
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
