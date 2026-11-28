"""slerm_probe.py — verify the slerm candidate repos actually exist and find the real filenames.

The research streams produced repo_ids and filenames from docs and cards. That is evidence, not
proof of reachability, and this engine only ships what it can actually download. For each candidate
list the repo's files, flag the ones matching the role we want, and report total size. Anything that
404s gets marked UNAVAILABLE so the slerm list cannot claim it.

Run with the Wan2GP venv (has huggingface_hub):
  D:/code/Wan2GP/.venv_win/Scripts/python.exe tools/slerm_probe.py
"""
import json
import os

from huggingface_hub import HfApi

CANDIDATES = [
    # audio — the format's load-bearing layer
    ("hexgrad/Kokoro-82M", ["kokoro", ".pth", ".onnx"]),
    ("onnx-community/Kokoro-82M-v1.0-ONNX-timestamped", [".onnx", ".json"]),
    ("stabilityai/stable-audio-3-small-sfx", ["model.safetensors", "t5gemma"]),
    ("hkchengrex/MMAudio", ["mmaudio", ".pth"]),
    # video — 8 GB-friendly first
    ("Comfy-Org/Wan-2.2", ["wan2.2_ti2v_5B", "wan2.2_vae", "umt5"]),
    ("kandinskylab/Kandinsky-5.0-T2V-Lite-sft-5s", ["safetensors"]),
    ("Comfy-Org/MiniMax-H3", ["minimax_h3"]),
    ("Lightricks/LTX-2.5", ["ltx-2.5"]),
    ("unsloth/LTX-2.5-GGUF", [".gguf"]),
    # image — text rendering matters for meme frames
    ("OpenMOSS-Team/MOSS-Image-SFT", ["safetensors"]),
    ("Comfy-Org/MOSS-Image", ["moss_image"]),
    ("Comfy-Org/Qwen-Image-2.1", ["qwen_image_2.1"]),
    # post
    ("ai-forever/Real-ESRGAN", [".pth"]),
    ("Comfy-Org/RelayVSR", ["relayvsr"]),
    ("ZhengPeng7/BiRefNet", ["safetensors", ".pth"]),
]


def main():
    api = HfApi()
    out = []
    for repo, pats in CANDIDATES:
        rec = {"repo_id": repo, "status": None, "n_files": 0, "total_gb": None, "matches": []}
        try:
            info = api.repo_info(repo, files_metadata=True)
            files = info.siblings or []
            rec["status"] = "OK"
            rec["n_files"] = len(files)
            total = sum((f.size or 0) for f in files)
            rec["total_gb"] = round(total / 2**30, 2)
            rec["gated"] = bool(getattr(info, "gated", False))
            rec["licence"] = None
            if getattr(info, "card_data", None):
                rec["licence"] = (info.card_data or {}).get("license")
            for f in files:
                n = getattr(f, "rfilename", None) or getattr(f, "filename", "")
                if any(p.lower() in n.lower() for p in pats):
                    rec["matches"].append({"path": n, "gb": round((f.size or 0) / 2**30, 3)})
            rec["matches"].sort(key=lambda m: -m["gb"])
            rec["matches"] = rec["matches"][:6]
        except Exception as e:
            rec["status"] = "UNAVAILABLE"
            rec["error"] = f"{type(e).__name__}: {str(e)[:120]}"
        out.append(rec)
        flag = "OK " if rec["status"] == "OK" else "GONE"
        print(f"[{flag}] {repo:52s} files={rec['n_files']:4d} total={rec['total_gb']}GB "
              f"lic={rec.get('licence')} gated={rec.get('gated')}")
        for m in rec["matches"][:4]:
            print(f"        {m['gb']:7.3f} GB  {m['path'][:96]}")
        if rec["status"] != "OK":
            print("        ", rec["error"])

    p = os.path.join(r"C:/Users/eman5/WuBuMM", "build", "slerm_probe.json")
    json.dump(out, open(p, "w", encoding="utf-8"), indent=1)
    ok = sum(1 for r in out if r["status"] == "OK")
    print(f"\n{ok}/{len(out)} reachable -> {p}")


if __name__ == "__main__":
    main()
