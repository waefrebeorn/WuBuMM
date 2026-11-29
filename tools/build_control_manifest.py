#!/usr/bin/env python
"""Build docs/slerm/data/control_manifest.json from LIVE Hub listings.

Every entry's size_gb is measured from the Hub at build time, so a wrong filename or a moved file
fails here rather than after a 12 GB download. Nothing is guessed: a filter that matches nothing
prints NO MATCH and contributes no entry.
"""
import os, json, urllib.request

ROOT = r"C:/Users/eman5/WuBuMM"
OUT = os.path.join(ROOT, "docs", "slerm", "data", "control_manifest.json")
ENV = os.path.expanduser("~/AppData/Local/hermes/profiles/wubudesk/.env")

tok = None
for line in open(ENV, encoding="utf-8", errors="replace"):
    if line.startswith("HF_TOKEN="):
        tok = line.split("=", 1)[1].strip().strip('"').strip("'")
H = {"Authorization": "Bearer " + tok} if tok else {}


def listing(rid):
    u = "https://huggingface.co/api/models/%s?blobs=true" % rid
    r = urllib.request.Request(u, headers=H)
    d = json.loads(urllib.request.urlopen(r, timeout=60).read().decode())
    return [(f["rfilename"], (f.get("size") or 0) / 2 ** 30) for f in d.get("siblings", [])]


# (repo_id, dest, kind, [substring filters over the filename], note)
TARGETS = [
    ("alibaba-pai/MiniMax-H3-Fun-Controlnet-Union-2.0", "controlnet", "controlnet",
     ["Union-2.0.safetensors"], "H3 union control v2: 10 blocks, 8 conditions"),
    ("berryber09/MiniMax-H3-Fun-Controlnet-Union-2.0-pruned-w4a8", "controlnet", "controlnet",
     ["pruned_w4a8"], "same branch, w4a8 pruned - 8GB-card path"),
    ("Comfy-Org/SDPose", "controlnet_aux", "preprocessor",
     ["sdpose_wholebody_fp16"], "DWPose/SDPose wholebody pose estimator"),
    ("lllyasviel/Annotators", "controlnet_aux", "preprocessor",
     ["ControlNetHED.pth", "body_pose_model.pth", "RealESRGAN_x4plus.pth", "ZoeD_M12_N.pt"],
     "HED edges, openpose body, Real-ESRGAN x4, ZoeD depth"),
    ("lllyasviel/Annotators", "controlnet_aux", "preprocessor",
     ["mlsd"], "MLSD straight-line detector (if published here)"),
    ("madebyollin/taef2", "vae_tae", "tae", ["taef2.safetensors"], "FLUX.2 tiny AE: 8.7x decode, SSIM 0.96"),
    ("madebyollin/taef1", "vae_tae", "tae", ["diffusion_pytorch_model.safetensors"], "FLUX.1 tiny AE ~10x decode"),
    ("madebyollin/taesd", "vae_tae", "tae", ["taesd_decoder.safetensors", "taesd_encoder.safetensors"],
     "SD1.x tiny AE"),
    ("h94/IP-Adapter-FaceID", "ipadapter", "identity",
     ["ip-adapter-faceid-plusv2_sdxl.bin", "ip-adapter-faceid-plusv2_sdxl_lora.safetensors"],
     "ArcFace identity injection for SDXL"),
    ("InstantX/InstantID", "instantid", "identity",
     ["ip-adapter.bin"],
     "identity projection only - the keypoint ControlNet is ALREADY on disk (2.33 GB)"),
    ("lightx2v/Wan2.2-Distill-Loras", "loras", "lora",
     ["rank64_lightx2v_4step"], "Wan2.2 4-step distill, complete set (i2v+t2v, high+low noise)"),
    ("QuantStack/Wan2.1_14B_VACE-GGUF", "diffusion_models", "vace",
     ["Q6_K"], "VACE V2V/transfer/inpaint, Q6_K (13.5 GB)"),
    ("Comfy-Org/MiniMax-H3", "diffusion_models", "base",
     ["minimax_h3_ref2va_pruned_int8_convrot"],
     "BASE GAP: we hold fl2va + pi variants but NO ref2va; int8_convrot matches our verified path"),
    ("Comfy-Org/MiniMax-H3", "diffusion_models", "base",
     ["minimax_h3_fl2va_pruned_int8_convrot"],
     "fl2va pruned int8_convrot (complements the fp8 Q4_0 gguf we already run)"),
]

items, seen = [], set()
for rid, dest, kind, filters, note in TARGETS:
    try:
        files = listing(rid)
    except Exception as e:
        print("LIST FAIL %-58s %s" % (rid[:58], str(e)[:50]))
        continue
    hits = [(n, s) for n, s in files
            if n.endswith((".safetensors", ".pth", ".bin", ".pt", ".gguf"))
            and any(f.lower() in n.lower() for f in filters)]
    if not hits:
        print("NO MATCH  %-58s filters=%s" % (rid[:58], filters))
        continue
    for n, s in hits:
        key = (rid, n)
        if key in seen:
            continue
        seen.add(key)
        items.append({"repo_id": rid, "filename": n, "size_gb": round(s, 3), "dest": dest,
                      "tier": 1, "kind": kind, "status": "VERIFIED", "note": note})
        print("  %8.3f GB  %-46s %s" % (s, os.path.basename(n)[:46], dest))

total = sum(i["size_gb"] for i in items)
print("\n%d files, %.2f GB total" % (len(items), total))
json.dump({"note": "control/reference/identity/preprocessor stack; sizes measured from the Hub at build time",
           "items": items}, open(OUT, "w", encoding="utf-8"), indent=1)
print("wrote", OUT)
