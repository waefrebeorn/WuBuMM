"""model_audit.py — rank the weights we depend on by AGE and COST, with modern replacements.

The first version was useless: it reported "smallest file" (always a VAE or an OpenVINO stub) and an
empty createdAt. This one:
  * reads createdAt from the REST API (/api/models/<id>?blobs=true), which actually returns it;
  * restricts to MAIN weights - diffusion_models/transformer/unet - and excludes vae, text encoders,
    clip, lora and OpenVINO, so "size" means the thing that eats VRAM;
  * lists every quantisation variant of the main weights, cheapest first, so the replacement for an
    old bf16 model is a number rather than a guess.
"""
import json
import os
import sys
import urllib.request

ROOT = r"C:/Users/eman5/WuBuMM"
ENV = os.path.expanduser(r"~/AppData/Local/hermes/profiles/wubudesk/.env")

FAMILIES = {
    "sd1.5 (2022)":       ["stable-diffusion-v1-5/stable-diffusion-v1-5", "Comfy-Org/stable-diffusion-v1-5-archive"],
    "sdxl (2023)":        ["stabilityai/stable-diffusion-xl-base-1.0"],
    "animatediff (2023)": ["guoyww/animatediff-motion-adapter-v1-5-2"],
    "svd (2023)":         ["stabilityai/stable-video-diffusion-img2vid-xt"],
    "esrgan (2021)":      ["ai-forever/Real-ESRGAN"],
    "wan2.1":             ["Comfy-Org/Wan_2.1_ComfyUI_repackaged"],
    "wan2.2":             ["Comfy-Org/Wan_2.2_ComfyUI_repackaged"],
    "ltx-2.5":            ["Lightricks/LTX-2.5"],
    "ace-step v1":        ["ACE-Step/ACE-Step-v1-3.5B"],
    "hunyuan (2024)":     ["tencent/HunyuanVideo"],
    "h3":                 ["Comfy-Org/MiniMax-H3"],
    "qwen-image 2.1":     ["Comfy-Org/Qwen-Image-2.1"],
    "flux3 klein":        ["black-forest-labs/flux-3-image-klein-comfy"],
    "moss":               ["Comfy-Org/MOSS-Image"],
    "fibo 2.0":           ["Comfy-Org/Fibo-2.0"],
    "krea 2":             ["krea/Krea-2-Turbo"],
}

MAIN_HINTS = ("diffusion_models/", "transformer", "unet", "model.safetensors")
AUX_HINTS = ("vae", "text_encoder", "clip", "lora", "vocoder", "audio_encoder", "openvino",
             "tokenizer", "scheduler", "embedding")
QUANT_ORDER = ["int8_convrot", "w4a8", "nvfp4", "fp4", "fp8", "q4", "q5", "q6", "q8", "gguf",
               "bf16", "fp16", "fp32"]


def token():
    if not os.path.exists(ENV):
        return None
    for line in open(ENV, encoding="utf-8", errors="replace"):
        if line.startswith("HF_TOKEN="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    return None


def api_json(rid, tok):
    url = f"https://huggingface.co/api/models/{rid}?blobs=true"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {tok}"} if tok else {})
    with urllib.request.urlopen(req, timeout=45) as r:
        return json.loads(r.read().decode())


def quant_of(name):
    low = name.lower()
    for q in QUANT_ORDER:
        if q in low:
            return q
    return "unknown"


def main():
    tok = token()
    rows = []
    for fam, repos in FAMILIES.items():
        for rid in repos:
            try:
                d = api_json(rid, tok)
            except Exception as e:
                rows.append({"family": fam, "repo": rid, "error": type(e).__name__})
                continue
            sibs = d.get("siblings", []) or []
            mains = []
            for f in sibs:
                name = f.get("rfilename", "")
                sz = (f.get("size") or 0) / 2**30
                if sz < 0.25:
                    continue
                low = name.lower()
                if any(a in low for a in AUX_HINTS):
                    continue
                if not any(m in low for m in MAIN_HINTS):
                    continue
                mains.append({"name": name.rsplit("/", 1)[-1], "path": name,
                              "gb": round(sz, 3), "quant": quant_of(name)})
            mains.sort(key=lambda x: x["gb"])
            rows.append({
                "family": fam, "repo": rid,
                "created": str(d.get("createdAt", ""))[:10],
                "downloads": d.get("downloads", 0),
                "gated": d.get("gated", False),
                "mains": mains[:6],
                "n_mains": len(mains),
            })
            break                      # first repo per family that resolves

    ok = [r for r in rows if r.get("mains")]
    print(f"{len(ok)}/{len(rows)} families resolved\n")
    print(f"{'family':20s} {'created':11s} {'dl':>9s}  cheapest main weights")
    for r in sorted(ok, key=lambda x: x["created"]):
        m = r["mains"][0]
        print(f"{r['family']:20s} {r['created']:11s} {r['downloads']:9d}  "
              f"{m['gb']:6.2f} GB [{m['quant']:12s}] {m['name'][:44]}")

    print("\n--- variants available per family (cheapest 3) ---")
    for r in sorted(ok, key=lambda x: x["created"]):
        vs = " | ".join(f"{v['gb']:.2f}G {v['quant']}" for v in r["mains"][:3])
        print(f"  {r['family']:20s} {vs}")

    json.dump(rows, open(os.path.join(ROOT, "build", "model_audit.json"), "w", encoding="utf-8"),
              indent=1)
    print("\nwrote build/model_audit.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
