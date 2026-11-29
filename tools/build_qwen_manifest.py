#!/usr/bin/env python
"""Qwen-Image-Edit acquisition manifest, built from LIVE listings.

Base-first principle: the diffusion model, its text encoder and its VAE go together, plus the
step-distill LoRA (the 1.58 GB adapter, NOT the 19 GB pre-merged models).
"""
import os, json, urllib.request

ROOT = r"C:/Users/eman5/WuBuMM"
OUT = os.path.join(ROOT, "docs", "slerm", "data", "qwen_edit_manifest.json")
ENV = os.path.expanduser("~/AppData/Local/hermes/profiles/wubudesk/.env")

tok = None
for line in open(ENV, encoding="utf-8", errors="replace"):
    if line.startswith("HF_TOKEN="):
        tok = line.split("=", 1)[1].strip().strip('"').strip("'")
H = {"Authorization": "Bearer " + tok} if tok else {}


def listing(rid):
    u = "https://huggingface.co/api/models/%s?blobs=true" % rid
    d = json.loads(urllib.request.urlopen(urllib.request.Request(u, headers=H), timeout=60).read().decode())
    return {f["rfilename"]: (f.get("size") or 0) / 2 ** 30 for f in d.get("siblings", [])}


# (repo, exact filename, dest, kind, note)  -- exact names, verified against the live listing
WANT = [
    ("Comfy-Org/Qwen-Image-Edit",
     "split_files/diffusion_models/qwen_image_edit_2511_int8_convrot.safetensors",
     "diffusion_models", "base", "Qwen-Image-Edit 2511, int8_convrot (our verified kernel path)"),
    ("Comfy-Org/Qwen-Image_ComfyUI",
     "split_files/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors",
     "text_encoders", "text_encoder", "Qwen2.5-VL 7B text encoder, fp8 scaled"),
    ("Comfy-Org/Qwen-Image_ComfyUI",
     "split_files/vae/qwen_image_vae.safetensors",
     "vae", "vae", "Qwen-Image VAE"),
    ("lightx2v/Qwen-Image-Edit-2511-Lightning",
     "Qwen-Image-Edit-2511-Lightning-4steps-V1.0-fp32.safetensors",
     "loras", "lora", "4-step distill LoRA (adapter only, not the 19 GB merged model)"),
]

items, missing = [], []
cache = {}
for repo, fname, dest, kind, note in WANT:
    if repo not in cache:
        try:
            cache[repo] = listing(repo)
        except Exception as e:
            cache[repo] = {}
            print("LIST FAIL %s %s" % (repo, str(e)[:50]))
    size = cache[repo].get(fname)
    if size is None:
        missing.append((repo, fname))
        continue
    items.append({"repo_id": repo, "filename": fname, "size_gb": round(size, 3), "dest": dest,
                  "tier": 1, "kind": kind, "status": "VERIFIED", "note": note})
    print("  %8.3f GB  %s" % (size, fname))

if missing:
    print("\nMISSING (not written to manifest):")
    for r, f in missing:
        print("   %s :: %s" % (r, f))

total = sum(i["size_gb"] for i in items)
print("\n%d files, %.2f GB total" % (len(items), total))
json.dump({"note": "Qwen-Image-Edit complete set; sizes measured from the Hub at build time",
           "items": items}, open(OUT, "w", encoding="utf-8"), indent=1)
print("wrote", OUT)
