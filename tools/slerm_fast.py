"""slerm_fast.py — find the "fast" weights (turbo / lightning / distill / few-step LoRAs) per base model.

Rationale: a 4-step or 8-step distillation LoRA costs 1-2 GB and turns a 25-40 step model into
4-8 steps, which is the single biggest speed lever on an 8 GB card. These are also the weights the
X/Twitter feeds actually discuss, so they are what a current workflow expects.

Search is sorted by downloads (real popularity, not our guess), restricted to repos that mention a
distillation keyword, and filtered to bases we either own or have registered in the slerm manifest.
Prints repo, downloads, likes, size where cheap to obtain, and the matching base model family.

Usage: python tools/slerm_fast.py [--readme N]
"""
import argparse
import json
import os
import sys

ROOT = r"C:/Users/eman5/WuBuMM"
ENV = os.path.expanduser(r"~/AppData/Local/hermes/profiles/wubudesk/.env")

# base families we care about; the value is the substring matched against repo_id
BASES = {
    "minimax-h3": ["minimax", "h3"],
    "wan2.2": ["wan2", "wan-2", "wan_2"],
    "ltx-2.5": ["ltx"],
    "qwen-image": ["qwen"],
    "flux3-klein": ["flux"],
    "krea2": ["krea"],
    "moss-image": ["moss"],
    "kandinsky": ["kandinsky"],
    "kokoro": ["kokoro"],
    "stable-audio": ["stable-audio", "stable_audio"],
}

QUERIES = [
    "wan2.2 lightning lora", "wan2.2 turbo lora", "wan 2.2 4step lora",
    "minimax h3 turbo lora", "minimax h3 4step", "h3 lightx2v",
    "ltx 2.5 distilled lora", "ltx video distilled",
    "qwen image turbo lora", "qwen image lightning",
    "flux klein distilled", "flux 3 klein turbo",
    "krea 2 turbo", "moss image lora", "kandinsky 5 distilled",
    "causvid lora", "self forcing lora",
]


def load_token():
    if not os.path.exists(ENV):
        return None
    with open(ENV, encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("HF_TOKEN="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--readme", type=int, default=0, help="print the model card of the top N")
    a = ap.parse_args()

    token = load_token()
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    seen = {}
    for q in QUERIES:
        try:
            hits = list(api.list_models(search=q, sort="downloads", direction=-1, limit=8,
                                        cardData=True))
        except Exception as e:
            print(f"[{q}] search failed: {type(e).__name__}")
            continue
        for m in hits:
            rid = m.modelId
            low = rid.lower()
            fam = next((k for k, keys in BASES.items() if any(x in low for x in keys)), None)
            if fam is None:
                continue
            if not any(k in low for k in ("turbo", "lightning", "distill", "step", "lora",
                                          "causvid", "fast", "accelerat")):
                continue
            if rid in seen:
                seen[rid]["queries"].append(q)
                continue
            seen[rid] = {
                "repo_id": rid, "family": fam, "downloads": m.downloads, "likes": m.likes,
                "gated": bool(getattr(m, "gated", False)),
                "licence": ((m.cardData or {}).get("license") if m.cardData else None),
                "queries": [q],
            }

    rows = sorted(seen.values(), key=lambda r: -(r["downloads"] or 0))
    print(f"{len(rows)} candidate fast/LoRA repos across {len(BASES)} families\n")
    print(f"{'repo':62s} {'family':12s} {'dl':>10s} {'likes':>6s} licence")
    for r in rows[:40]:
        print(f"{r['repo_id'][:62]:62s} {r['family'][:12]:12s} {r['downloads'] or 0:10d} "
              f"{r['likes'] or 0:6d} {r['licence']}")

    out = os.path.join(ROOT, "build", "slerm_fast.json")
    json.dump(rows, open(out, "w", encoding="utf-8"), indent=1)
    print(f"\nwrote {out}")

    if a.readme:
        for r in rows[:a.readme]:
            try:
                info = api.model_info(r["repo_id"], files_metadata=True)
                total = sum((f.size or 0) for f in (info.siblings or []))
                r["total_gb"] = round(total / 2**30, 3)
                card = api.hf_hub_download(r["repo_id"], "README.md", token=token,
                                           cache_dir=os.path.join(ROOT, "build", "cardcache"))
                txt = open(card, encoding="utf-8", errors="replace").read()
                r["readme_excerpt"] = txt[:1500]
                print(f"\n=== {r['repo_id']}  ({r['total_gb']} GB) ===")
                print(txt[:900].replace("\n\n", "\n"))
            except Exception as e:
                print(f"\n=== {r['repo_id']}: card failed {type(e).__name__} ===")
        json.dump(rows, open(out, "w", encoding="utf-8"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
